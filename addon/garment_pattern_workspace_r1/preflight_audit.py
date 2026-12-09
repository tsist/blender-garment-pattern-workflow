"""Pre-simulation 3-in-1 Garment Preflight Audit Gate (P0-4).

Fast (< 0.5 s) automated quality check before launching NeDO GPU simulation:
  1. 2D Seam Length Balance check (with smart exemptions for notch plans, edge elastic/shirring, sleeve-cap/cuff ease)
  2. 3D Initial Seam Endpoint Twist (figure-8 bowtie flip) & Far-Gap (>300 mm) detector + one-click reverse fix
  3. Lining vs Shell Effective Dimension / Sleeve-Cap Height nesting check (catches poking sleeves before simulation)
  4. Workflow craft hygiene warnings (dangling Strengthen, lingering temporary basting, open-front inner stages)
"""
from __future__ import annotations

import re
from time import perf_counter

import numpy as np

from . import api, craft_state, geometry, piece_mesh, placement, seam_solver, seams as paper_seams

_LINING_PREFIX_RE = re.compile(r"^(liner|lining)[._\-](.+)$", re.IGNORECASE)
_LINING_SUFFIX_RE = re.compile(r"^(.+?)[._\-](liner|lining)$", re.IGNORECASE)


def _piece_mesh_cache(scene, doc: dict) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Build fast lookup of (rest_xy_mm, world_co_mm) for all managed meshes currently in scene."""
    cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for pid in doc.get("pieces") or ():
        obj = piece_mesh.object_for(scene, pid)
        if obj is None or obj.data is None:
            continue
        mesh = obj.data
        nv = len(mesh.vertices)
        if nv == 0 or piece_mesh.REST_ATTRIBUTE not in mesh.attributes:
            continue
        rest = np.empty(nv * 3, dtype=np.float32)
        mesh.attributes[piece_mesh.REST_ATTRIBUTE].data.foreach_get("vector", rest)
        rest_xy = rest.reshape(nv, 3)[:, :2].astype(np.float64)
        co = np.empty(nv * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", co)
        co3 = co.reshape(nv, 3).astype(np.float64)
        mw = np.asarray(obj.matrix_world, dtype=np.float64)
        world_mm = (co3 @ mw[:3, :3].T + mw[:3, 3]) * 1000.0
        cache[pid] = (rest_xy, world_mm)
    return cache


def _paper_to_world_mm(doc: dict, pid: str, xy_mm: tuple[float, float], mesh_cache: dict) -> np.ndarray | None:
    if pid in mesh_cache:
        rest_xy, world_mm = mesh_cache[pid]
        d2 = np.sum((rest_xy - np.asarray(xy_mm, dtype=np.float64)) ** 2, axis=1)
        return world_mm[int(np.argmin(d2))]
    pose = (doc.get("placements") or {}).get(pid)
    if pose and pose.get("status") == "OK":
        return np.asarray(placement.map_point(pose, xy_mm), dtype=np.float64)
    return None


def _is_knit_piece(doc: dict, pid: str) -> bool:
    """Return True if piece uses a knit/stretch fabric (weft_stretch >= 1.8 or knit/rib/jersey keyword)."""
    pf = (doc.get("piece_fabrics") or {}).get(pid)
    fabrics = doc.get("fabrics") or {}
    fab = fabrics.get(pf) if pf else None
    if fab is None and len(fabrics) == 1:
        fab = next(iter(fabrics.values()))
    if isinstance(fab, dict):
        try:
            if float(fab.get("weft_stretch", 1.0)) >= 1.8:
                return True
        except (TypeError, ValueError):
            pass
        ftag = f"{fab.get('id', '')} {fab.get('name', '')}".lower()
        if any(k in ftag for k in ("knit", "rib", "jersey", "stretch", "针织", "罗纹", "弹力", "卫衣", "毛衣")):
            return True
    p = (doc.get("pieces") or {}).get(pid) or {}
    ptag = f"{pid} {p.get('name', '')}".lower()
    return any(k in ptag for k in ("rib", "罗纹"))


def _seam_ease_exemption(doc: dict, sid: str, seam: dict, len_a: float, len_b: float) -> tuple[str, str]:
    """Return (exemption_tag, max_severity) for intentional tailoring ease or knit negative ease.

    max_severity:
      - "INFO": fully exempted intentional tailoring allowance (does NOT trigger ERROR or WARNING)
      - "WARNING": oversized stretch/ease worthy of a reminder, never a hard blocking ERROR
      - "": not exempted (standard strict balance rules apply)
    """
    if seam.get("intentional_ease") or seam.get("allow_ease"):
        return "intentional_ease", "INFO"

    plan = (doc.get("notch_plans") or {}).get(sid)
    if plan and plan.get("enabled") and plan.get("valid"):
        return "notch_plan", "INFO"

    pa, pb = seam["a"]["piece"], seam["b"]["piece"]
    edges_a = {e for e, _, _ in paper_seams.resolved_side(doc, seam["a"])}
    edges_b = {e for e, _, _ in paper_seams.resolved_side(doc, seam["b"])}
    for ec in (doc.get("edge_craft") or {}).values():
        if not ec.get("enabled", True) or not ec.get("valid", True):
            continue
        if ec.get("target_kind") != "EDGE":
            continue
        if abs(float(ec.get("elastic_ratio", 1.0)) - 1.0) <= 0.02:
            continue
        if (ec.get("piece") == pa and ec.get("edge_id") in edges_a) or (
            ec.get("piece") == pb and ec.get("edge_id") in edges_b
        ):
            return "edge_elastic", "INFO"

    diff = abs(len_a - len_b)
    pct = diff / max(min(len_a, len_b), 1.0) * 100.0
    na = f"{pa} {doc['pieces'][pa].get('name', '')}".lower()
    nb = f"{pb} {doc['pieces'][pb].get('name', '')}".lower()

    # B-07: Classify cuff independently BEFORE checking sleeve so Chinese "左袖克夫" never breaks XOR!
    cuff_keys = ("cuff", "袖口", "克夫")
    is_cuff_a = any(k in na for k in cuff_keys)
    is_cuff_b = any(k in nb for k in cuff_keys)
    is_sleeve_a = ("sleeve" in na or "袖" in na) and not is_cuff_a
    is_sleeve_b = ("sleeve" in nb or "袖" in nb) and not is_cuff_b
    is_body_a = any(k in na for k in ("front", "back", "yoke", "body", "前", "后", "育克", "身")) and not is_sleeve_a and not is_cuff_a
    is_body_b = any(k in nb for k in ("front", "back", "yoke", "body", "前", "后", "育克", "身")) and not is_sleeve_b and not is_cuff_b

    if ((is_sleeve_a and is_cuff_b) or (is_sleeve_b and is_cuff_a)) and diff <= 26.0:
        return "cuff_gather_ease", "INFO"
    if ((is_sleeve_a and is_body_b) or (is_sleeve_b and is_body_a)) and diff <= 22.0 and pct <= 14.0:
        return "sleeve_cap_ease", "INFO"

    # Knit / rib negative-ease exemption (e.g. rib neckband, knit cuff/waistband 5%-16% stretch allowance)
    knit_pair = _is_knit_piece(doc, pa) or _is_knit_piece(doc, pb)
    band_keys = ("band", "neck", "collar", "rib", "waistband", "cuff", "领", "罗纹", "腰头", "克夫", "下摆条")
    has_band = any(k in na for k in band_keys) or any(k in nb for k in band_keys)
    if knit_pair and (has_band or pct <= 12.0):
        if pct <= 16.0 and diff <= 36.0:
            return "knit_negative_ease", "INFO"
        if pct <= 25.0 and diff <= 55.0:
            return "knit_negative_ease_high", "WARNING"
    return "", ""


def _effective_piece_bbox_mm(doc: dict, pid: str) -> dict:
    """Compute effective 2D net-pattern dimensions along grain warp/weft after applying craft shrink percentages."""
    piece = doc["pieces"][pid]
    pts = []
    for eidx in range(len(piece.get("edges") or ())):
        curve = geometry._curve(piece, eidx)
        for t in np.linspace(0.0, 1.0, 9):
            pts.append(curve.point(float(t)))
    if not pts:
        pts = [(float(p["x"]), float(p["y"])) for p in piece.get("points") or ()]
    arr = np.asarray(pts, dtype=np.float64)
    grain = (doc.get("grains") or {}).get(pid, {}).get("direction") or (0.0, 1.0)
    g = np.asarray(grain, dtype=np.float64)
    gn = float(np.linalg.norm(g))
    g = g / gn if gn > 1e-9 else np.array([0.0, 1.0], dtype=np.float64)
    t_ax = np.array([-g[1], g[0]], dtype=np.float64)

    st = craft_state.piece_state(doc, pid)
    sw = float(st.get("shrink_warp_pct", 100.0)) * 0.01
    sf = float(st.get("shrink_weft_pct", 100.0)) * 0.01

    warp_vals = (arr @ g) * sw
    weft_vals = (arr @ t_ax) * sf
    warp_span = float(warp_vals.max() - warp_vals.min())
    weft_span = float(weft_vals.max() - weft_vals.min())

    # Estimate sleeve cap height: distance from widest weft horizontal slice (bicep line) to highest warp point
    max_w = float(warp_vals.max())
    min_w = float(warp_vals.min())
    cap_height = 0.0
    if warp_span > 50.0:
        bins = np.linspace(min_w, max_w, 17)
        best_width = -1.0
        best_z = max_w
        for b0, b1 in zip(bins[:-1], bins[1:]):
            mask = (warp_vals >= b0) & (warp_vals <= b1)
            if np.count_nonzero(mask) >= 2:
                w_slice = float(weft_vals[mask].max() - weft_vals[mask].min())
                z_mid = 0.5 * (b0 + b1)
                if w_slice > best_width and z_mid > min_w + 0.35 * warp_span:
                    best_width = w_slice
                    best_z = z_mid
        if best_width > 0.0:
            cap_height = max(0.0, max_w - best_z)

    return dict(
        warp_mm=round(warp_span, 2),
        weft_mm=round(weft_span, 2),
        cap_height_mm=round(cap_height, 2),
        shrink_warp_pct=round(sw * 100.0, 1),
        shrink_weft_pct=round(sf * 100.0, 1),
    )


def _find_lining_shell_pairs(doc: dict) -> list[tuple[str, str, str]]:
    """Pair lining pieces against their corresponding outer shell pieces."""
    pieces = doc.get("pieces") or {}
    by_low = {pid.lower(): pid for pid in pieces}
    pairs = []
    for pid in sorted(pieces):
        low = pid.lower()
        rest = None
        m1 = _LINING_PREFIX_RE.match(low)
        m2 = _LINING_SUFFIX_RE.match(low)
        if m1:
            rest = m1.group(2)
        elif m2:
            rest = m2.group(1)
        if not rest:
            continue
        candidates = (
            f"shell-{rest}", f"shell_{rest}", f"shell.{rest}",
            f"{rest}-shell", f"{rest}_shell", f"{rest}.shell",
            f"outer-{rest}", f"outer_{rest}", f"{rest}-outer",
            rest,
        )
        shell_pid = None
        for cand in candidates:
            if cand in by_low and by_low[cand] != pid:
                shell_pid = by_low[cand]
                break
        if shell_pid is None:
            continue
        role = "sleeve" if ("sleeve" in low or "袖" in pieces[pid].get("name", "")) else "body"
        pairs.append((pid, shell_pid, role))
    return pairs


def audit_garment_preflight(
    scene,
    *,
    length_warn_mm: float = 2.5,
    length_error_mm: float = 6.0,
    twist_margin_mm: float = 15.0,
    far_gap_mm: float = 300.0,
    lining_tol_mm: float = 1.5,
) -> dict:
    """Run the 3-in-1 pre-simulation audit gate (2D seam lengths, 3D seam twists, lining vs shell nesting)."""
    t0 = perf_counter()
    doc = api.view(scene)
    pieces = doc.get("pieces") or {}
    active_set = {
        pid for pid in pieces if not craft_state.piece_state(doc, pid).get("deactivated", False)
    }
    mesh_cache = _piece_mesh_cache(scene, doc)

    seam_length_issues = []
    seam_twist_issues = []
    exempted_ease_notes = []
    checked_seams = 0

    for sid, seam in sorted((doc.get("seams") or {}).items()):
        if not seam.get("enabled", True):
            continue
        pa, pb = seam["a"]["piece"], seam["b"]["piece"]
        if pa not in active_set or pb not in active_set:
            continue
        if not seam.get("valid", True):
            seam_length_issues.append(dict(
                seam_id=sid,
                seam_name=seam.get("name", sid),
                piece_a=pa,
                piece_b=pb,
                severity="ERROR",
                kind="INVALID_SEAM",
                message=seam.get("message") or "配缝引用已失效",
            ))
            continue

        checked_seams += 1
        try:
            path_a = seam_solver.side_path(doc, seam["a"])
            path_b = seam_solver.side_path(doc, seam["b"])
        except Exception as exc:
            seam_length_issues.append(dict(
                seam_id=sid, seam_name=seam.get("name", sid), piece_a=pa, piece_b=pb,
                severity="ERROR", kind="PATH_ERROR", message=str(exc),
            ))
            continue

        # 1. 2D Seam Length Balance
        len_a, len_b = float(path_a.length), float(path_b.length)
        diff_mm = abs(len_a - len_b)
        exempt_tag, exempt_sev = _seam_ease_exemption(doc, sid, seam, len_a, len_b)
        if exempt_tag and diff_mm > length_warn_mm:
            note = dict(
                seam_id=sid,
                seam_name=seam.get("name", sid),
                piece_a=pa,
                piece_b=pb,
                len_a_mm=round(len_a, 2),
                len_b_mm=round(len_b, 2),
                diff_mm=round(diff_mm, 2),
                exemption=exempt_tag,
                severity=exempt_sev,
                kind="INTENTIONAL_EASE",
                message=f"配缝「{seam.get('name', sid)}」({pa}↔{pb}) 弧长差 {diff_mm:.2f} mm 已按合理缩量/吃势放行（{exempt_tag}）",
            )
            if exempt_sev == "WARNING":
                seam_length_issues.append(note)
            else:
                exempted_ease_notes.append(note)
        elif not exempt_tag and diff_mm > length_warn_mm:
            sev = "ERROR" if diff_mm > length_error_mm else "WARNING"
            seam_length_issues.append(dict(
                seam_id=sid,
                seam_name=seam.get("name", sid),
                piece_a=pa,
                piece_b=pb,
                len_a_mm=round(len_a, 2),
                len_b_mm=round(len_b, 2),
                diff_mm=round(diff_mm, 2),
                severity=sev,
                kind="LENGTH_MISMATCH",
                message=f"配缝「{seam.get('name', sid)}」({pa}↔{pb}) 两岸弧长差 {diff_mm:.2f} mm（{len_a:.1f} vs {len_b:.1f} mm）",
            ))

        # 2. 3D Endpoint Twist & Far-Gap Check
        def _pt_at(path, frac: float):
            edge_id, param = path.location(frac)
            piece = pieces[path.piece_id]
            eidx = next(i for i, e in enumerate(piece["edges"]) if e["id"] == edge_id)
            xy = geometry._curve(piece, eidx).point(param)
            return _paper_to_world_mm(doc, path.piece_id, xy, mesh_cache)

        a0, a1 = _pt_at(path_a, 0.0), _pt_at(path_a, 1.0)
        b0, b1 = _pt_at(path_b, 0.0), _pt_at(path_b, 1.0)
        if a0 is not None and a1 is not None and b0 is not None and b1 is not None:
            # Avoid false positive on closed loops where start==end by sampling quarter stations
            if float(np.linalg.norm(a1 - a0)) < 12.0 or float(np.linalg.norm(b1 - b0)) < 12.0:
                a0, a1 = _pt_at(path_a, 0.25), _pt_at(path_a, 0.75)
                b0, b1 = _pt_at(path_b, 0.25), _pt_at(path_b, 0.75)
            d00 = float(np.linalg.norm(a0 - b0))
            d11 = float(np.linalg.norm(a1 - b1))
            d01 = float(np.linalg.norm(a0 - b1))
            d10 = float(np.linalg.norm(a1 - b0))
            d_direct = 0.5 * (d00 + d11)
            d_cross = 0.5 * (d01 + d10)
            max_gap = max(d00, d11)
            if d_direct > d_cross + twist_margin_mm:
                seam_twist_issues.append(dict(
                    seam_id=sid,
                    seam_name=seam.get("name", sid),
                    piece_a=pa,
                    piece_b=pb,
                    d_direct_mm=round(d_direct, 1),
                    d_cross_mm=round(d_cross, 1),
                    max_end_gap_mm=round(max_gap, 1),
                    severity="ERROR",
                    kind="TWISTED",
                    fix_action="reverse_b",
                    message=f"配缝「{seam.get('name', sid)}」({pa}↔{pb}) 三维呈 8 字扭结（直连 {d_direct:.1f} mm > 交叉 {d_cross:.1f} mm），建议反转乙岸缝向",
                ))
            elif max_gap > far_gap_mm:
                seam_twist_issues.append(dict(
                    seam_id=sid,
                    seam_name=seam.get("name", sid),
                    piece_a=pa,
                    piece_b=pb,
                    d_direct_mm=round(d_direct, 1),
                    d_cross_mm=round(d_cross, 1),
                    max_end_gap_mm=round(max_gap, 1),
                    severity="WARNING",
                    kind="FAR_GAP",
                    fix_action="rearrange",
                    message=f"配缝「{seam.get('name', sid)}」({pa}↔{pb}) 初始三维端点跨距过大（{max_gap:.1f} mm），易引起空中拉扯或穿模",
                ))

    # 3. Lining vs Shell Effective Dimension / Sleeve-Cap Height Nesting Check
    lining_size_issues = []
    for lining_pid, shell_pid, role in _find_lining_shell_pairs(doc):
        if lining_pid not in active_set or shell_pid not in active_set:
            continue
        lb = _effective_piece_bbox_mm(doc, lining_pid)
        sb = _effective_piece_bbox_mm(doc, shell_pid)
        if role == "sleeve":
            cap_over = lb["cap_height_mm"] - sb["cap_height_mm"]
            weft_over = lb["weft_mm"] - sb["weft_mm"]
            if cap_over > lining_tol_mm or weft_over > lining_tol_mm + 1.0:
                lining_size_issues.append(dict(
                    lining_piece=lining_pid,
                    shell_piece=shell_pid,
                    role="sleeve",
                    lining_cap_mm=lb["cap_height_mm"],
                    shell_cap_mm=sb["cap_height_mm"],
                    lining_weft_mm=lb["weft_mm"],
                    shell_weft_mm=sb["weft_mm"],
                    severity="ERROR",
                    kind="LINING_SLEEVE_OVERSIZED",
                    message=(
                        f"里袖「{lining_pid}」有效尺寸大于表袖「{shell_pid}」"
                        f"（袖山高 {lb['cap_height_mm']:.1f} vs {sb['cap_height_mm']:.1f} mm，袖肥 {lb['weft_mm']:.1f} vs {sb['weft_mm']:.1f} mm），极易在肩头顶出露里"
                    ),
                ))
        else:
            weft_over = lb["weft_mm"] - sb["weft_mm"]
            if weft_over > lining_tol_mm + 2.0:
                lining_size_issues.append(dict(
                    lining_piece=lining_pid,
                    shell_piece=shell_pid,
                    role="body",
                    lining_weft_mm=lb["weft_mm"],
                    shell_weft_mm=sb["weft_mm"],
                    severity="WARNING",
                    kind="LINING_BODY_OVERSIZED",
                    message=f"里布「{lining_pid}」有效宽度超出表布「{shell_pid}」{weft_over:.1f} mm，建议微缩纬向或由表布内偏生成",
                ))

    # 4. Workflow hygiene reminders
    workflow_warnings = []
    strengthened = [pid for pid in sorted(active_set) if craft_state.piece_state(doc, pid).get("strengthened")]
    if strengthened:
        workflow_warnings.append(dict(
            kind="STRENGTHEN_ACTIVE",
            severity="WARNING",
            pieces=strengthened,
            message=f"当前仍有 {len(strengthened)} 片裁片处于临时硬化状态，定型完成后请记得取消硬化。",
        ))
    temp_baste = [tid for tid in (doc.get("tacks") or ()) if tid.startswith("__gpw_temp_baste_")]
    if temp_baste:
        workflow_warnings.append(dict(
            kind="TEMP_BASTING_LEFT",
            severity="WARNING",
            tacks=temp_baste,
            message=f"检测到 {len(temp_baste)} 处未清理的临时防滑假缝，最终定型前请移除。",
        ))

    error_count = (
        sum(1 for x in seam_length_issues if x["severity"] == "ERROR")
        + sum(1 for x in seam_twist_issues if x["severity"] == "ERROR")
        + sum(1 for x in lining_size_issues if x["severity"] == "ERROR")
    )
    warning_count = (
        sum(1 for x in seam_length_issues if x["severity"] == "WARNING")
        + sum(1 for x in seam_twist_issues if x["severity"] == "WARNING")
        + sum(1 for x in lining_size_issues if x["severity"] == "WARNING")
        + len(workflow_warnings)
    )
    status = "FAIL" if error_count > 0 else ("WARN" if warning_count > 0 else "PASS")
    elapsed_ms = round((perf_counter() - t0) * 1000.0, 2)
    summary = (
        f"体检{'未通过' if status == 'FAIL' else '通过（含提醒）' if status == 'WARN' else '全部通过'}："
        f"共查 {checked_seams} 条缝 · {error_count} 项硬错误 · {warning_count} 项提醒（{elapsed_ms:.1f} ms）"
    )
    return dict(
        status=status,
        ok=(error_count == 0),
        error_count=error_count,
        warning_count=warning_count,
        elapsed_ms=elapsed_ms,
        seam_count=checked_seams,
        seam_length_issues=seam_length_issues,
        seam_twist_issues=seam_twist_issues,
        lining_size_issues=lining_size_issues,
        workflow_warnings=workflow_warnings,
        exempted_ease_notes=exempted_ease_notes,
        summary=summary,
    )


def fix_twisted_seams(scene, seam_ids: list[str] | None = None, *, actor: str = "agent") -> dict:
    """Flip side-B direction on all 3D twisted seams detected by audit_garment_preflight."""
    report = audit_garment_preflight(scene)
    twisted = [item for item in report["seam_twist_issues"] if item.get("kind") == "TWISTED"]
    if seam_ids is not None:
        wanted = set(seam_ids)
        twisted = [item for item in twisted if item["seam_id"] in wanted]
    doc = api.view(scene)
    fixed = []
    for item in twisted:
        sid = item["seam_id"]
        s = doc["seams"].get(sid)
        if not s:
            continue
        side_b = dict(s["b"])
        side_b["reverse"] = not bool(side_b.get("reverse", False))
        paper_seams.put(scene, dict(id=sid, b=side_b), actor=actor)
        fixed.append(sid)
    after = audit_garment_preflight(scene) if fixed else report
    return dict(fixed_seams=fixed, remaining_twisted=sum(1 for x in after["seam_twist_issues"] if x.get("kind") == "TWISTED"), after=after)
