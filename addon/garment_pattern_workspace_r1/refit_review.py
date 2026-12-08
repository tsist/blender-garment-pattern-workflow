"""Portable material-space source for re-equilibrating or grabbing a published static review.

Supports both Pure-Warp NeDO static reviews (arbitrary edits via per-piece 2D barycentric
projection + tangent extrapolation in paper mm space) and legacy PPF static reviews.
"""
from __future__ import annotations

import base64
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from . import api, gpu_scene, joint_arrangement_ui as joint, live_cloth
from .backends import refit
from .backends.static_window import StaticWindow

CREASE_END_FIELD = "refit_source_crease_end"


SNAPSHOT = "gpw_refit_source_v1"


def _is_nedo_receipt(receipt) -> bool:
    return isinstance(receipt, dict) and receipt.get("engine") == "nedo_pure_warp"


def can_capture(receipt):
    if not isinstance(receipt, dict) or receipt.get("mode") != "static" or receipt.get("requested_action"):
        return False
    if _is_nedo_receipt(receipt):
        return int(receipt.get("frames", 0)) >= 2
    return (not receipt.get("refit")
            and receipt.get("static_window", {}).get("outcome") == "numeric_window")


def _hash(raw):
    return hashlib.sha256(raw).hexdigest()


def _clean_pose(value):
    if isinstance(value, dict):
        return {str(k): _clean_pose(v) for k, v in value.items() if k != "cylinder"}
    if isinstance(value, (list, tuple)):
        return [_clean_pose(v) for v in value]
    if isinstance(value, (int, float, bool, str)) or value is None:
        return value
    return str(value)


def placement(scene):
    """A change to placement or avatar invalidates the worn cloth source."""
    ref_obj = scene.gpw_place.reference
    if ref_obj is None:
        raise ValueError("缺少参考人台。")
    raw_placements = api.view(scene)["placements"]
    # Try legacy strict validation when no wrapped pieces exist; otherwise store full portable digest.
    has_wrap = any(isinstance(p, dict) and p.get("wrap") for p in raw_placements.values())
    data = dict(
        placements=_clean_pose(raw_placements),
        reference=ref_obj.name_full,
        use_wrists=bool(scene.gpw_joint_use_wrists),
        forearm_L=str(scene.gpw_joint_forearm_L),
        forearm_R=str(scene.gpw_joint_forearm_R),
        clearance_mm=float(scene.gpw_place.avatar_clearance_mm),
        joint=_hash(str(scene.get(joint._AUTHORITY, "")).encode("utf-8")),
    )
    if not has_wrap and raw_placements and all(
        isinstance(p, dict) and p.get("placed") and p.get("status") == "OK"
        for p in raw_placements.values()
    ):
        try:
            return refit._placement_request(data)
        except ValueError:
            pass
    return data


def publication_inputs(scene, review, authored, contact):
    """Fields in the user's current editing session that authorize replacing the previous review."""
    avatar = scene.gpw_place.reference
    if not avatar or not scene.gpw_place.avatar_collision_enabled or review is None or SNAPSHOT not in review:
        raise ValueError("原静立审样或碰撞人台已更改。")
    return dict(
        paper=api._signature(api.read_source(scene)),
        frame=scene.frame_current,
        subframe=scene.frame_subframe,
        fps=scene.render.fps / scene.render.fps_base,
        avatar=avatar.session_uid,
        contact=contact,
        pose=placement(scene),
        live=live_cloth.state(scene),
        review=review.session_uid,
        receipt=_hash(review["gpw_precise_receipt"].encode("utf-8")),
        snapshot=_hash(review[SNAPSHOT].encode("ascii")),
        authored=_hash(Path(authored).read_bytes()),
    )


def capture(review, receipt, geometry, positions, pose, *, authored=None):
    """Embed the original signed geometry and final settled cloth, without an external cache."""
    raw = Path(geometry).read_bytes()
    if _hash(raw) != receipt["geometry_sha256"]:
        raise ValueError("当前布料输入与静立回执的签名不一致。")
    final = len(positions) - 1
    if final < 1 or receipt.get("mode") != "static" or receipt.get("requested_action"):
        raise ValueError("重穿来源需要一次已完成的静立试穿。")
    if not np.isfinite(positions[-1]).all():
        raise ValueError("静立末态包含无效布面坐标。")

    extra = {}
    if receipt.get("refit"):
        if authored is None:
            raise ValueError("改版重稳缺少原纸样输入。")
        paper = Path(authored).read_bytes()
        if _hash(paper) != receipt["refit"]["authored_sha256"]:
            raise ValueError("改版纸样原输入与提交时的签名不一致。")
        extra["authored"] = np.frombuffer(paper, dtype=np.uint8)

    if not _is_nedo_receipt(receipt):
        window = receipt.get("static_window", {})
        if (window.get("outcome") != "numeric_window" or window.get("window") != [final - 11, final]
                or final < 12 or receipt["frames"] != final + 1):
            raise ValueError("重穿来源需要一次已完成的连续静稳试穿。")
        with np.load(BytesIO(raw), allow_pickle=False) as old:
            detector = StaticWindow(old)
            if window["first_eligible_interval"] > final - 11:
                raise ValueError("旧静稳窗内临时针或收缝尚未释放。")
            for state in positions:
                detector.push(state)
            if detector.streak < 12:
                raise ValueError("旧末态未通过连续十二间隔的位移与净缝复量。")

    stream = BytesIO()
    np.savez_compressed(
        stream,
        geometry=np.frombuffer(raw, dtype=np.uint8),
        settled=np.asarray(positions[-1], dtype=np.float32),
        placement=np.asarray(json.dumps(pose, sort_keys=True, ensure_ascii=False)),
        trajectory=np.asarray(receipt["trajectory_sha256"]),
        frame=np.asarray(final, dtype=np.int64),
        **extra,
    )
    packed = stream.getvalue()
    receipt["refit_snapshot_sha256"] = _hash(packed)
    review[SNAPSHOT] = base64.b64encode(packed).decode("ascii")


def capture_existing(scene, review, folder):
    """Upgrade an older portable review when its inputs and shape keys still match."""
    receipt = json.loads(review["gpw_precise_receipt"])
    if not can_capture(receipt):
        raise ValueError("请先从原摆位完成一次静立试穿，再建立重穿来源。")
    if (receipt["revision"] != api.view(scene)["revision"] or receipt["first"] != scene.frame_current
            or receipt["source_subframe"] != scene.frame_subframe or scene.get(joint._STALE)):
        raise ValueError("请在改版前，用原姿态和原修订建立重穿来源。")
    is_nedo = _is_nedo_receipt(receipt)
    info = gpu_scene.export_scene(
        scene,
        folder,
        backend="nedo" if is_nedo else "neutral",
        prepared_only=not is_nedo,
        include_seam_observations=True,
    )
    candidates = [
        obj for obj in review.objects
        if obj.type == "MESH" and obj.data.shape_keys
        and len(obj.data.shape_keys.key_blocks) == receipt["frames"]
    ]
    for obj in candidates:
        blocks = obj.data.shape_keys.key_blocks
        states = np.empty((len(blocks), len(blocks[0].data), 3), dtype=np.float32)
        for block, state in zip(blocks, states, strict=True):
            block.data.foreach_get("co", state.ravel())
        if is_nedo:
            with np.load(info["geometry"], allow_pickle=False) as g:
                if states.shape[1:] != g["x0_m"].shape:
                    continue
            receipt["geometry_sha256"] = _hash(Path(info["geometry"]).read_bytes())
            capture(review, receipt, info["geometry"], states, placement(scene))
            review["gpw_precise_receipt"] = json.dumps(receipt, ensure_ascii=False)
            return
        stream = BytesIO()
        np.savez(stream, positions=states, frame_times_s=np.arange(len(states)) / 24.0)
        if _hash(stream.getvalue()) == receipt["trajectory_sha256"]:
            capture(review, receipt, info["geometry"], states, placement(scene))
            review["gpw_precise_receipt"] = json.dumps(receipt, ensure_ascii=False)
            return
    raise ValueError("现有审样的形态键与静立轨迹或顶点数量不一致。")


def _snapshot(scene, review, receipt, *, check_placement: bool = True):
    if SNAPSHOT not in review:
        raise ValueError("此静立审样缺少重穿来源。可在改版前建立来源，或重新静立试穿。")
    try:
        raw = base64.b64decode(review[SNAPSHOT], validate=True)
        if _hash(raw) != receipt["refit_snapshot_sha256"]:
            raise ValueError("静立来源与保存的签名不一致。")
        with np.load(BytesIO(raw), allow_pickle=False) as source:
            geometry = source["geometry"].tobytes()
            trajectory = str(source["trajectory"].item())
            frame = int(source["frame"].item())
            if (trajectory != receipt["trajectory_sha256"]
                    or frame != receipt["frames"] - 1
                    or _hash(geometry) != receipt["geometry_sha256"]):
                raise ValueError("原穿着或轨迹身份已改变。")
            if check_placement and not _is_nedo_receipt(receipt):
                if source["placement"].item() != json.dumps(placement(scene), sort_keys=True, ensure_ascii=False):
                    raise ValueError("原穿着、人台或摆位身份已改变。")
            authored = geometry
            if receipt.get("refit"):
                authored = source["authored"].tobytes()
                if _hash(authored) != receipt["refit"]["authored_sha256"]:
                    raise ValueError("上次重稳时的纸样输入已变化。")
            parent = dict(
                source_revision=receipt["revision"],
                source_frame=frame,
                source_trajectory_sha256=trajectory,
                source_geometry_sha256=receipt["geometry_sha256"],
                source_snapshot_sha256=receipt["refit_snapshot_sha256"],
            )
            return geometry, authored, np.asarray(source["settled"], dtype=np.float32), parent
    except (KeyError, ValueError, TypeError, IndexError, BadZipFile) as exc:
        raise ValueError(f"无法读取已穿布面。{exc}") from exc


def _project_piece_rest_xy(old_uv: np.ndarray, old_tri: np.ndarray, old_xyz: np.ndarray, new_uv: np.ndarray) -> np.ndarray:
    """Transfer worn 3D positions from an old piece mesh to a revised piece mesh via 2D paper UV.

    For every vertex inside an old triangle, interpolates exact 3D barycentric coordinates.
    For boundary vertices extended outside the old outline (e.g. lengthened hem or widened seam),
    projects onto the closest old triangle and smoothly extrapolates along its local tangent plane.
    """
    n_new = len(new_uv)
    n_old_tri = len(old_tri)
    if n_new == 0 or n_old_tri == 0:
        return np.zeros((n_new, 3), dtype=np.float64)

    a = old_uv[old_tri[:, 0]]  # (T, 2)
    b = old_uv[old_tri[:, 1]]
    c = old_uv[old_tri[:, 2]]
    v0 = b - a
    v1 = c - a
    det = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]
    valid = np.abs(det) > 1e-14
    safe_det = np.where(valid, det, 1.0)

    pa = old_xyz[old_tri[:, 0]]  # (T, 3)
    pb = old_xyz[old_tri[:, 1]]
    pc = old_xyz[old_tri[:, 2]]
    centroids = (a + b + c) / 3.0

    out = np.empty((n_new, 3), dtype=np.float64)
    # Process in vectorized chunks to stay fast and memory-light even on 10 mm fine meshes
    chunk = 512
    for start in range(0, n_new, chunk):
        pts = new_uv[start : start + chunk]  # (C, 2)
        d = pts[:, None, :] - a[None, :, :]  # (C, T, 2)
        u = (d[:, :, 0] * v1[None, :, 1] - d[:, :, 1] * v1[None, :, 0]) / safe_det[None, :]
        v = (v0[None, :, 0] * d[:, :, 1] - v0[None, :, 1] * d[:, :, 0]) / safe_det[None, :]
        w = 1.0 - u - v

        min_bary = np.minimum(np.minimum(u, v), w)
        min_bary[:, ~valid] = -1e9
        best_inside = np.argmax(min_bary, axis=1)
        best_val = min_bary[np.arange(len(pts)), best_inside]

        # For outside vertices, pick nearest valid triangle centroid and extrapolate tangentially (clamped)
        dist2 = np.sum((pts[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
        dist2[:, ~valid] = 1e18
        nearest = np.argmin(dist2, axis=1)

        chosen = np.where(best_val >= -1e-4, best_inside, nearest)
        row_i = np.arange(len(pts))
        uu = u[row_i, chosen]
        vv = v[row_i, chosen]
        # Clamp extreme extrapolation (> 80 mm beyond nearest triangle) to avoid blow-ups
        outside = best_val < -1e-4
        if np.any(outside):
            uu = np.where(outside, np.clip(uu, -4.0, 5.0), uu)
            vv = np.where(outside, np.clip(vv, -4.0, 5.0), vv)
        ww = 1.0 - uu - vv
        out[start : start + chunk] = (
            ww[:, None] * pa[chosen] + uu[:, None] * pb[chosen] + vv[:, None] * pc[chosen]
        )
    return out


def map_settled_nedo(old: dict, revised: dict, settled: np.ndarray) -> dict:
    """Transfer a settled NeDO garment surface onto an edited pattern (supports topology & outline edits)."""
    from .solver_backend import validate_geometry

    old_names = list(old["piece_names"].tolist())
    new_names = list(revised["piece_names"].tolist())
    old_map = {name: i for i, name in enumerate(old_names)}

    result = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in revised.items()}
    new_x0 = np.asarray(result["x0_m"], dtype=np.float64).copy()
    old_uv_all = np.asarray(old["rest_xy_m"], dtype=np.float64)
    new_uv_all = np.asarray(result["rest_xy_m"], dtype=np.float64)
    settled64 = np.asarray(settled, dtype=np.float64)

    transferred_pieces = 0
    for new_idx, name in enumerate(new_names):
        new_nodes = np.flatnonzero(result["piece_id"] == new_idx)
        if name not in old_map:
            # Brand-new added piece keeps its arranged initial pose
            continue
        old_idx = old_map[name]
        old_nodes = np.flatnonzero(old["piece_id"] == old_idx)
        old_tri_mask = old["piece_id"][old["tri"][:, 0]] == old_idx
        old_tri_global = old["tri"][old_tri_mask]
        old_tri_local = np.searchsorted(old_nodes, old_tri_global)

        new_tri_mask = result["piece_id"][result["tri"][:, 0]] == new_idx
        new_tri_global = result["tri"][new_tri_mask]
        new_tri_local = np.searchsorted(new_nodes, new_tri_global)

        if (len(old_nodes) == len(new_nodes)
                and np.array_equal(old_uv_all[old_nodes], new_uv_all[new_nodes])
                and np.array_equal(old_tri_local, new_tri_local)):
            new_x0[new_nodes] = settled64[old_nodes]
        else:
            new_x0[new_nodes] = _project_piece_rest_xy(
                old_uv_all[old_nodes],
                old_tri_local,
                settled64[old_nodes],
                new_uv_all[new_nodes],
            )
        transferred_pieces += 1

    if transferred_pieces == 0:
        raise ValueError("新纸样与已穿静立审样没有同名裁片，无法沿用已穿布面。")

    result["x0_m"] = new_x0.astype(np.float32)
    # Release all temporary pins since garment is already draped on the avatar
    for key in ("pin_names", "pin_idx", "pin_w", "pin_target_m"):
        if key in result:
            result[key] = result[key][:0].copy()
    validate_geometry(result)
    return result


def prepare_motion(scene, review, authored_path, output, contact):
    """Restart the signed cloth at rest on the first authored pose of its motion clip."""
    return prepare_worn(scene, review, authored_path, output, contact)


def prepare_worn(scene, review, authored_path, output, contact):
    """Rebuild a signed, released static surface for an owned NeDO or legacy PPF restart."""
    from .solver_backend import validate_geometry

    try:
        receipt = json.loads(review["gpw_precise_receipt"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"无法验证静立审样的来源回执。{exc}") from exc

    is_nedo = _is_nedo_receipt(receipt)
    if not is_nedo:
        try:
            window = receipt["static_window"]
            final = receipt["frames"] - 1
            if (window["outcome"] != "numeric_window" or final < 12
                    or window["window"] != [final - 11, final]
                    or window["first_eligible_interval"] > window["window"][0]):
                raise ValueError("连续静稳或释针记录不完整。")
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"无法验证静立审样的来源回执。{exc}") from exc

    if (review.get("gpw_precise_motion_source") != scene or receipt.get("mode") != "static"
            or receipt.get("revision") != api.view(scene)["revision"]
            or receipt.get("first") != scene.frame_current
            or receipt.get("source_subframe") != scene.frame_subframe):
        raise ValueError("当前姿态或修订与静立审样不一致。请在动作首帧重新静立试穿。")
    if not is_nedo and (receipt.get("contact") != contact or scene.render.fps / scene.render.fps_base != 24.0):
        raise ValueError("当前接触或帧率设置与静稳审样不一致。")

    geometry, old_authored, settled, parent = _snapshot(scene, review, receipt, check_placement=not is_nedo)
    if not is_nedo and Path(authored_path).read_bytes() != old_authored:
        raise ValueError("人台、纸样或裁片物理输入与静稳审样不同。")

    with np.load(authored_path if is_nedo else BytesIO(geometry), allow_pickle=False) as archive:
        data = {k: archive[k] for k in archive.files if not k.startswith("refit_source_")}
    pins = ("pin_names", "pin_idx", "pin_w", "pin_target_m")
    if settled.shape != data["x0_m"].shape or not np.isfinite(settled).all():
        # Fallback to UV transfer if mesh was regenerated at same revision
        with np.load(BytesIO(geometry), allow_pickle=False) as old_arch:
            data = map_settled_nedo(dict(old_arch), data, settled)
    else:
        for name in pins:
            if name in data:
                data[name] = data[name][:0]
        data["x0_m"] = settled.astype(np.float32 if is_nedo else float)

    data["refit_source_trajectory_sha256"] = np.asarray(parent["source_trajectory_sha256"])
    data["refit_source_geometry_sha256"] = np.asarray(parent["source_geometry_sha256"])
    data["refit_source_frame"] = np.asarray(parent["source_frame"], dtype=np.int64)
    if not is_nedo and "crease" in data.get("required_features", ()):
        data[CREASE_END_FIELD] = np.asarray(True)
    validate_geometry(data)
    np.savez(output, **data)
    parent["source_kind"] = "refit" if receipt.get("refit") else "first_fit"
    if receipt.get("worn_grab"):
        parent["source_kind"] = "worn_grab"
    return parent


def prepare(scene, review, revised_path, output, contact):
    """Map an edited pattern onto a settled static review for fast warm re-equilibration."""
    receipt = json.loads(review["gpw_precise_receipt"])
    is_nedo = _is_nedo_receipt(receipt)
    cur_rev = api.view(scene)["revision"]
    if (review.get("gpw_precise_motion_source") != scene
            or (receipt["revision"] >= cur_rev if not is_nedo else receipt["revision"] > cur_rev)
            or receipt["first"] != scene.frame_current
            or receipt["source_subframe"] != scene.frame_subframe):
        raise ValueError("请在同一制版场景与人台姿态下提交纸样修订。")
    if not is_nedo and receipt.get("contact") != contact:
        raise ValueError("请在同一接触设置下提交后续纸样修订。")

    old_geom_bytes, authored, settled, parent = _snapshot(scene, review, receipt, check_placement=not is_nedo)
    with np.load(revised_path, allow_pickle=False) as archive:
        revised = dict(archive)
    if is_nedo:
        with np.load(BytesIO(old_geom_bytes), allow_pickle=False) as old_archive:
            old = dict(old_archive)
        mapped = map_settled_nedo(old, revised, settled)
        mapped["refit_source_trajectory_sha256"] = np.asarray(parent["source_trajectory_sha256"])
        mapped["refit_source_geometry_sha256"] = np.asarray(parent["source_geometry_sha256"])
        mapped["refit_source_frame"] = np.asarray(parent["source_frame"], dtype=np.int64)
        np.savez(output, **mapped)
        return parent

    try:
        with np.load(BytesIO(authored), allow_pickle=False) as old_archive:
            old = dict(old_archive)
        revised = refit.map_settled_revision(
            old, revised, settled, parent["source_frame"], parent["source_trajectory_sha256"],
        ).geometry
        revised["refit_source_geometry_sha256"] = np.asarray(parent["source_geometry_sha256"])
    except (KeyError, ValueError, TypeError, IndexError, np.linalg.LinAlgError) as exc:
        recovery = (
            f"请先点「{joint.CLEAR_STALE_LABEL}」，再点「自动摆位试穿」。"
            if joint.has_stale_placement(scene) else "请重新摆位试穿。"
        )
        raise ValueError(f"无法沿用已穿布面。{exc} {recovery}") from exc
    from .arrangement_wrap import _validate
    check = _validate(revised, [])
    if not check["verified"] or check["reasons"]:
        raise ValueError("改版布面无法沿用：" + " ".join(check["reasons"]))
    np.savez(output, **revised)
    return parent
