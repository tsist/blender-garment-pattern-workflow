"""CPU preparation for a static paper revision preview that retains existing folds.

This opt-in path returns a fresh zero-velocity PPF input. A cold_required result
leaves the caller's independent loose-panel arrangement and solve available.
The static receipt, per-frame intersection audit and original placement digest
are trusted records retained by the caller with the previous solve.
"""
from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np

from ..placement import map_point
from .fabric_data import CARD_FIELD, area_weighted_density, check_capabilities
from .static_window import StaticWindow, validate_observations


@dataclass(frozen=True)
class RefitResult:
    mode: str
    reason: str
    geometry: dict | None = None
    source_frame: int | None = None


@dataclass(frozen=True)
class RetainedReadySource:
    """Archived interaction messages and independent 96 Hz geometric audit.

    Retain both hashes with the accepted run. The audit must name the exact
    solver input and the full native trajectory it inspected.
    """

    archive: Path
    archive_sha256: str
    audit: Path
    audit_sha256: str


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _json(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def _placement_request(request):
    placements = request["placements"]
    _require(placements and isinstance(request.get("reference"), str) and request["reference"]
             and type(request.get("use_wrists")) is bool and "clearance_mm" in request,
             "缺少人台或联合摆位请求")
    if request["use_wrists"]:
        _require(all(request.get(k) for k in ("forearm_L", "forearm_R")), "缺少腕关节摆位身份")
    panel_requests = {}
    for key, pose in placements.items():
        _require(pose["placed"] and pose["status"] == "OK" and not pose.get("wrap"),
                 "摆位无效或为当前未验证的包裹映射")
        panel_requests[key] = {k: v for k, v in pose.items() if k != "cylinder"}
    return dict(request, placements=panel_requests)


def _digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _source_identity(request, authored_sha256, solver_sha256):
    payload = [_placement_request(request),authored_sha256,solver_sha256]
    return hashlib.sha256(_json(payload).encode()).hexdigest()


def placement_signature(request, authored_geometry, solver_geometry):
    """Capture at cold-solve submission, with the exact loose and arranged NPZs.

    request['placements'] is the complete piece-ID keyed evaluated placement
    dictionary. Include the reference and all joint options. Derived cylinder
    extents follow the edited outline; map_point uses the recorded bend_frame.
    Keep the resulting digest with the run, independently of subsequent edits.
    """
    return _source_identity(request,_digest(authored_geometry),_digest(solver_geometry))


def _load(path, expected_hash=None):
    with Path(path).open("rb") as stream:
        if expected_hash is not None:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
            _require(actual == expected_hash, f"文件内容与原记录签名不同：{Path(path).name}")
            stream.seek(0)
        with np.load(stream, allow_pickle=False) as data:
            return dict(data)


def _check_authored(data, request):
    names = data["piece_names"].tolist()
    poses = request["placements"]
    _require(len(set(names)) == len(names) and set(names) == set(poses), "片件身份不唯一或摆位记录不全")
    _require(abs(1000*float(data["body_clearance_m"])-request["clearance_mm"]) < 1e-6,
             "实际碰撞距离与摆位请求不同")
    for i, name in enumerate(names):
        nodes = data["piece_id"] == i
        positions = np.asarray([map_point(poses[name], xy * 1000) for xy in data["rest_xy_m"][nodes]]) * .001
        _require(np.allclose(positions, data["x0_m"][nodes], rtol=0, atol=2e-7),
                 f"{name} 的初始三维点与已记录的纸样摆位不同")
    targets = np.einsum("ij,ijk->ik", data["pin_w"], data["x0_m"][data["pin_idx"]])
    _require(np.allclose(targets, data["pin_target_m"], atol=2e-7, rtol=0), "检测到额外或已移动的针目标")
    pin_names = data["pin_names"]
    _require(pin_names.shape == (len(targets),) and len(set(pin_names.tolist())) == len(targets),
             "临时针名称缺失或重复")
    validate_observations(data)


def _chart_boundary(tri, uv, nodes):
    """Prove a consistently oriented triangulation with one simple boundary."""
    chart = uv[tri]
    signed_area2 = np.linalg.det(chart[:, 1:] - chart[:, :1])
    _require(np.all(signed_area2 > 1e-14) or np.all(signed_area2 < -1e-14), "纸样面折返或退化")
    _require(np.array_equal(np.unique(tri), nodes), "纸样存在孤立点或顶点身份不对应")
    oriented = np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    _require(len(np.unique(oriented, axis=0)) == len(oriented), "纸样包含重叠有向边")
    edges, owners = np.unique(np.sort(oriented, axis=1), axis=0, return_counts=True)
    _require(owners.max() <= 2 and len(nodes)-len(edges)+len(tri) == 1, "仅接受单连通的裁片网格")
    boundary = edges[owners == 1]
    ends, counts = np.unique(boundary, return_counts=True)
    _require(len(ends) >= 3 and np.all(counts == 2), "纸样外环分叉或断开")
    neighbors = {int(i): [] for i in ends}
    for i, j in boundary:
        neighbors[i].append(j)
        neighbors[j].append(i)
    loop = [ends[0]]
    prev, current = ends[0], neighbors[ends[0]][0]
    while current != loop[0]:
        loop.append(current)
        first, second = neighbors[current]
        prev, current = current, first if first != prev else second
    _require(len(loop) == len(ends), "多个材料边界不能唯一对应")
    points = uv[loop]
    end = np.roll(points, -1, axis=0)
    def cross(u, v):
        return u[..., 0]*v[..., 1]-u[..., 1]*v[..., 0]
    for i, (a, b) in enumerate(zip(points, end)):
        idx = np.arange(i+2, len(points) - (1 if i == 0 else 0))
        c, d = points[idx], end[idx]
        overlap = np.all(np.maximum(np.minimum(a,b),np.minimum(c,d)) <=
                         np.minimum(np.maximum(a,b),np.maximum(c,d))+1e-12, axis=1)
        hit = ((cross(b-a,c-a)*cross(b-a,d-a) <= 0) & (cross(d-c,a-c)*cross(d-c,b-c) <= 0))
        _require(not np.any(overlap & hit), "纸样边界自交")
    return boundary, np.sign(signed_area2[0])


def _seed(old, revised, settled):
    before, after = old["rest_xy_m"], revised["rest_xy_m"]
    seed = settled.astype(np.float64, copy=True)
    changed = False
    for i, name in enumerate(old["piece_names"]):
        group = old["piece_id"] == i
        nodes = np.flatnonzero(group)
        orig, new = (p["tri"][group[p["tri"][:, 0]]] for p in (old, revised))
        if np.array_equal(before[nodes], after[nodes]) and np.array_equal(orig, new):
            continue
        changed = True
        old_edges, old_sign = _chart_boundary(orig, before, nodes)
        new_edges, new_sign = _chart_boundary(new, after, nodes)
        _require(np.array_equal(old_edges,new_edges) and old_sign == new_sign, f"{name} 边界或面方向改变")
        rim = np.unique(old_edges)
        samples = np.column_stack([after[rim], np.ones(len(rim))])
        inverse, _, rank, _ = np.linalg.lstsq(samples, before[rim], rcond=None)
        _require(rank == 3 and np.linalg.det(inverse[:2]) > 0 and
                 np.allclose(samples @ inverse, before[rim], rtol=0, atol=1e-9),
                 f"{name} 边界不是可验证的保向仿射变形")
        verts = before[orig]
        basis = np.linalg.inv((verts[:, 1:]-verts[:, :1]).transpose(0,2,1))
        queries = np.column_stack([after[nodes],np.ones(len(nodes))]) @ inverse
        for node, query in zip(nodes, queries):
            local = np.einsum("fij,fj->fi",basis,query-verts[:,0])
            weights = np.column_stack([1-local.sum(1),local])
            hits = np.flatnonzero(weights.min(axis=1) >= -2e-7)
            _require(len(hits), f"{name} 材料点在旧纸样外")
            candidates = np.einsum("fi,fij->fj",weights[hits],settled[orig[hits]])
            _require(np.max(np.linalg.norm(candidates-candidates[0],axis=1)) <= 1e-7,
                     f"{name} 材料点存在多个三维解")
            seed[node] = candidates[0]
    _require(changed, "没有纸样几何修订")
    return seed


def _check_window(track, observed, receipt, audit, frame):
    positions, times = track["positions"], track["frame_times_s"]
    fps = receipt["fps"]
    end = len(positions)-1 if frame is None else frame
    _require(type(end) is int and 12 <= end < len(positions), "所选帧缺少稳定窗")
    _require(fps==24 and len(positions)==receipt["native_frames_read"] and np.isfinite(positions).all()
             and positions.shape[1:] == observed["x0_m"].shape
             and times.shape == (len(positions),) and
             np.allclose(times,np.arange(len(positions))/fps,rtol=0,atol=1e-7), "轨迹时钟或顶点不完整")
    last = len(positions)-1
    terminal = receipt.get("native_terminal", "finished")
    if terminal == "saved_and_quit":
        window = receipt["static_window"]
        _require(window["outcome"] == "numeric_window" and window["window"] == [last-11,last]
                 and window["last"] == last and window["observation_count"] == len(observed["obs_seam"])
                 and 12 <= last <= receipt["frames_requested"], "提前保存回执缺少已落盘的完整数值窗")
    else:
        _require(terminal=="finished" and last == receipt["frames_requested"], "旧求解终态或帧数不完整")
    release = receipt.get("effective_pin_release_s",receipt["pin_release_s"]) if len(observed["pin_idx"]) else 0.
    _require(np.isfinite(release) and release >= 0 and times[end-12]+1e-7 >= release,
             "所选窗口包含未释放的临时针")
    rows = audit["rows"]
    _require(audit["sha256"] == receipt["trajectory_sha256"] and len(rows) == len(positions),
             "穿面审核与当前轨迹不匹配")
    total = len(observed["obs_seam"])
    _require(total > 0, "缺少独立缝站")
    for idx in range(end-11,end+1):
        row = rows[idx]
        pos = positions[idx]
        step = np.linalg.norm(pos-positions[idx-1], axis=1).max()
        banks = [np.einsum("ij,ijk->ik",observed["obs_"+side+"_w"],pos[observed["obs_"+side+"_idx"]])
                 for side in "ab"]
        gap = np.linalg.norm(banks[0]-banks[1], axis=1).max()
        rings = row["rings"]
        oriented = all(rings[k]["index"] == sign and rings[k]["chord_cross"] is False
                       for k,sign in (("L",-1),("R",1),("neck",1)))
        _require(row["i"]==idx and row["measured_gate"] is True and oriented and
                 row["within_2mm"]==total and gap<=.002 and step<=.0002 and
                 abs(row["gap_mm"]-1000*gap)<=2e-5 and abs(row["max_motion_mm"]-1000*step)<=2e-5 and
                 all(row[k]==0 for k in ("body_cross","self_cross","body_seam_chords")),
                 f"第 {idx} 个间隔未通过旧穿着的连续静止与碰撞审核")
    return end


def _check_retained_window(track, observed, receipt, source, frame):
    """Accept the first native publication before any interaction command."""
    _require(isinstance(source, RetainedReadySource), "缺少常驻试衣归档和独立审核签名")
    with Path(source.archive).open("rb") as stream:
        _require(hashlib.file_digest(stream, "sha256").hexdigest() == source.archive_sha256,
                 "常驻试衣归档与已保存签名不同")
        stream.seek(0)
        with ZipFile(stream) as archive:
            reply_bytes = archive.read("native/interaction/reply-00000000.json")
            ready = json.loads(reply_bytes)
            _require(ready["seq"] == 0 and ready["status"] == "ready"
                     and ready["positions"] == "frame-00000000.npy"
                     and ready["input_sha256"] == receipt["input_sha256"]
                     and ready["native_pid"] == receipt["native_pid"], "首次稳定布面与原生求解身份不同")
            position_bytes = archive.read("native/interaction/frame-00000000.npy")
    _require(hashlib.sha256(position_bytes).hexdigest() == ready["positions_sha256"], "首次稳定布面文件与回执不同")
    ready_positions = np.load(BytesIO(position_bytes), allow_pickle=False)

    positions, times = track["positions"], track["frame_times_s"]
    rate = receipt["grab_output_fps"]
    final, window = receipt["grab_final"], receipt["static_window"]
    _require(receipt["fps"] == 24 and rate == 96 and receipt["native_terminal"] == "saved_and_quit"
             and final["reason"] in ("requested_finish", "idle_finished")
             and len(positions) == receipt["native_frames_read"] == final["frame"]+1
             and positions.shape[1:] == observed["x0_m"].shape and np.isfinite(positions).all()
             and times.shape == (len(positions),)
             and np.allclose(times, np.arange(len(positions))/rate, rtol=0, atol=1e-7),
             "常驻轨迹时钟、终态或顶点不完整")
    end = ready["frame"]
    stride = rate // receipt["fps"]
    _require(type(end) is int and 12*stride <= end < len(positions) and end % stride == 0
             and (frame is None or type(frame) is int and frame == end)
             and abs(ready["time_s"]-end/rate) <= 1e-7
             and isinstance(ready_positions, np.ndarray) and ready_positions.dtype == positions.dtype
             and np.array_equal(ready_positions, positions[end]), "所选来源不是开始交互前的首次稳定布面")
    end_static = end // stride
    _require(window == ready["window"] and window["window"] == [end_static-11, end_static]
             and window["last"] == end_static and end_static <= receipt["frames_requested"],
             "常驻回执缺少与首次稳定布面相符的数值窗")
    assembly = receipt.get("static_assembly")
    checker = StaticWindow(observed, assembly_seconds=None if assembly is None else assembly["seconds"])
    for points in positions[:end+1:stride]:
        checker.push(points)
    _require(checker.matches(window), "按 24 Hz 重新量得的穿稳窗与常驻回执不同")

    audit_bytes = Path(source.audit).read_bytes()
    _require(hashlib.sha256(audit_bytes).hexdigest() == source.audit_sha256, "常驻几何审核与已保存签名不同")
    audit = json.loads(audit_bytes)
    rows = audit["rows"]
    _require(audit["trajectory_sha256"] == receipt["trajectory_sha256"]
             and audit["geometry_sha256"] == receipt["input_sha256"] and audit["sample_rate_hz"] == rate
             and len(rows) == audit["frames"] == len(positions), "常驻几何审核与源轨迹不匹配")
    for i in range(end-12*stride, end+1):
        row = rows[i]
        rings = row["rings"]
        _require(row["frame"] == i and 0 <= row["max_gap_mm"] <= 2.
                 and all(row[k] == 0 for k in ("body_cross", "self_cross", "body_coplanar", "self_coplanar", "seam_chords"))
                 and all(rings[k]["winding"] == sign and rings[k]["closing_chord"] is False
                         for k, sign in (("L", -1), ("R", 1), ("neck", 1))),
                 f"第 {i} 个原生采样未通过首次稳定布面的几何审核")
    return end, hashlib.sha256(reply_bytes).hexdigest()


def _check_revision(old, revised):
    _require(set(old)==set(revised), "新旧裁片数据字段不同")
    changing = {"x0_m","pin_target_m","tri","rest_xy_m"}
    if "piece_density_kg_m2" in old:
        for data in (old, revised):
            _require(np.isclose(float(data["density_kg_m2"]), area_weighted_density(data),
                                rtol=1e-12, atol=0.), "整衣面密度与逐片净样面积及面密度不符")
        changing.add("density_kg_m2")
    for key in old.keys()-changing:
        same = np.array_equal(old[key],revised[key])
        if key in ("obs_a_w","obs_b_w") and old[key].shape==revised[key].shape:
            same = np.allclose(old[key],revised[key],rtol=0,atol=1e-12)
        _require(same, "裁片、经向、针、缝、人台或材料身份变化："+key)


def map_settled_revision(old, revised, settled, frame, trajectory_hash):
    """Map the revised rest chart onto an admitted static frame and release its temporary pins."""
    from ..solver_backend import validate_geometry
    _check_revision(old, revised)
    revised = dict(revised)
    revised["x0_m"] = _seed(old, revised, settled)
    for key in ("pin_names","pin_idx","pin_w","pin_target_m"):
        revised[key]=revised[key][:0].copy()
    revised["refit_source_trajectory_sha256"] = np.asarray(trajectory_hash)
    revised["refit_source_frame"] = np.asarray(frame, dtype=np.int64)
    validate_geometry(revised)
    return RefitResult("worn_revision_preview", "从静止穿着状态预览修版，保留既有褶皱", revised, frame)


def prepare_refit(*, old_geometry, old_authored, revised_authored, trajectory, receipt, audit,
                  original_placement, revised_placement, source_placement_sha256,
                  reuse_released_pins, frame=None, retained_ready=None):
    """Return a worn revision preview input or a reason to perform cold dressing.

    The four NPZ paths are the previous signed solver input, the two loose
    authored exports (including independent observation stations), and the native
    trajectory. receipt uses finished static PPF worker fields. audit contains
    trajectory-bound rows with strict crossings, seam chords and signed openings.
    Both placement dictionaries are evaluated loose-panel requests. Retain the
    original placement_signature at solve submission. Explicit pin reuse means
    honoring their released state; no temporary pin is installed on the new run.
    For a retained run, pass its RetainedReadySource, audit=None, and the original
    96 Hz archive trajectory and receipt. Only the first ready frame is eligible.
    Pass the returned geometry to a fresh static solver without a motion clip.
    """
    from ..solver_backend import validate_geometry
    try:
        _require(reuse_released_pins is True, "未同意沿用旧穿着已释放的临时针状态")
        _require(receipt["stage"]=="finished" and receipt["native_exit"]==0 and
                 receipt["native_solve_count"]==1 and receipt.get("motion_sha256") is None and
                 not receipt.get("motion_poses"), "只接受成功完成的静态人台求解")
        for key in ("input_sha256","trajectory_sha256"):
            _require(isinstance(receipt[key], str) and len(receipt[key])==64, "旧输入缺少签名")
        old_authored_sha = _digest(old_authored)
        _require(_source_identity(original_placement,old_authored_sha,receipt["input_sha256"]) == source_placement_sha256,
                 "原始摆位、原纸样或原求解输入与归档身份不符")
        _require(_json(_placement_request(original_placement)) == _json(_placement_request(revised_placement)),
                 "摆位请求已改变")
        solver = _load(old_geometry, receipt["input_sha256"])
        _require(not any(k.startswith("refit_source_") for k in solver),
                 "上次结果本身来自热穿预览；当前版本需从同摆位的冷穿基线重新建立来源")
        old, revised = _load(old_authored,old_authored_sha), _load(revised_authored)
        track = _load(trajectory, receipt["trajectory_sha256"])
        for data in (solver, old, revised):
            validate_geometry(data)
            check_capabilities(data,"ppf")
        for data,request in ((old,original_placement),(revised,revised_placement)):
            _check_authored(data,request)
        collider = receipt["static_avatar"]
        _require(len(solver["body_tri"])>0 and
                 (collider["vertices"],collider["triangles"])==(len(solver["body_x_m"]),len(solver["body_tri"]))
                 and 0 <= collider["max_error_m"] <= 1e-6, "缺少已验证的静态碰撞人台")
        _require((CARD_FIELD in solver) == (CARD_FIELD in old), "旧纸样与已签名求解的显式 PPF 材料卡不同")
        for key in solver.keys()-{"x0_m","pin_target_m"}:
            _require(np.array_equal(solver[key],old[key]), "旧纸样与已签名求解几何不同："+key)
        signed_targets = np.einsum("ij,ijk->ik",solver["pin_w"],solver["x0_m"][solver["pin_idx"]])
        _require(np.allclose(signed_targets,solver["pin_target_m"],atol=2e-7,rtol=0),
                 "旧求解输入中的针带有独立三维目标")
        _require(receipt["weighted_pin_count"] == len(old["pin_idx"]), "旧临时针数量与求解回执不同")
        _require(np.allclose(track["positions"][0],solver["x0_m"],rtol=0,atol=2e-7), "旧轨迹起点不对应已签几何")
        if retained_ready is None:
            end = _check_window(track,old,receipt,audit,frame)
            return map_settled_revision(old,revised,track["positions"][end],end,receipt["trajectory_sha256"])
        _require(audit is None, "常驻试衣必须使用其独立原生采样审核")
        end, reply_sha = _check_retained_window(track,old,receipt,retained_ready,frame)
        result = map_settled_revision(old,revised,track["positions"][end],end,receipt["trajectory_sha256"])
        result.geometry["refit_source_geometry_sha256"] = np.asarray(receipt["input_sha256"])
        result.geometry["refit_source_audit_sha256"] = np.asarray(retained_ready.audit_sha256)
        result.geometry["refit_source_ready_sha256"] = np.asarray(reply_sha)
        return result
    except (OSError, EOFError, BadZipFile, ValueError, KeyError, TypeError, IndexError, np.linalg.LinAlgError) as exc:
        return RefitResult("cold_required", str(exc))


@dataclass(frozen=True)
class RefitHistoryRun:
    """Archived inputs/outputs and externally retained hashes from a completed static run.

    Provide geometry/trajectory hashes from its original acceptance record. Every
    worn run also needs the independent audit file's saved SHA-256. Rehashing
    untrusted files now does not establish that they were previously accepted.
    """
    geometry: Path
    authored: Path
    trajectory: Path
    receipt: Path
    audit: Path
    placement: dict
    geometry_sha256: str
    trajectory_sha256: str
    audit_sha256: str | None = None
    retained_ready: RetainedReadySource | None = None


def _history_records(run, warm):
    receipt = json.loads(Path(run.receipt).read_bytes())
    _require(isinstance(receipt, dict), "原生求解回执不是记录对象")
    _require(receipt["stage"]=="finished" and receipt["native_exit"]==0 and receipt["native_solve_count"]==1
             and receipt.get("motion_sha256") is None and not receipt.get("motion_poses"), "来源不是成功完成的静态穿着")
    _require(receipt["input_sha256"]==run.geometry_sha256 and receipt["trajectory_sha256"]==run.trajectory_sha256,
             "原生输入或轨迹签名与已归档验收记录不符")
    if run.retained_ready is not None:
        _require(not warm, "连续改版中仅最初冷穿可来自常驻首次稳定布面")
        return receipt, None
    audit_bytes = Path(run.audit).read_bytes()
    if warm or run.audit_sha256 is not None:
        _require(hashlib.sha256(audit_bytes).hexdigest()==run.audit_sha256,"独立审核文件与验收时的哈希不同")
    audit = json.loads(audit_bytes)
    _require(isinstance(audit, dict), "穿面审核不是记录对象")
    rows = audit["rows"]
    _require(audit["sha256"]==run.trajectory_sha256 and len(rows)==receipt["native_frames_read"]
             and all(row["i"]==i and all(row[key]==0 for key in
                 ("body_cross","self_cross","near_coplanar_body","near_coplanar_self","body_seam_chords"))
                 for i,row in enumerate(rows)), "历史轨迹缺少全帧零穿面、零近共面及缝弦审核")
    if warm:
        _require(receipt["weighted_pin_count"]==0 and receipt["effective_pin_release_s"]==0
                 and receipt["first_eligible_interval"]==audit["first_eligible_interval"]==1,
                 "上一热穿未证实从首间隔起没有活动针")
    return receipt,audit


def prepare_chained_refit(*, cold: RefitHistoryRun, worn_runs, cold_placement_sha256,
                          revised_authored, revised_placement, reuse_released_pins, frame=None):
    """Prepare a subsequent edit from a verified worn baseline; never runs a solver.

    Supply the chronological accepted worn runs since the signed cold submission.
    Each hop is replayed from the actual parent trajectory and its declared frame
    before we trust that hop's material identity or released pin state. We only
    re-equilibrate quiet static cloth, with fresh zero velocity and no active pins.
    """
    from ..solver_backend import validate_geometry
    try:
        _require(reuse_released_pins is True,"未同意连续沿用已经释放的临时针")
        runs = tuple(worn_runs)
        _require(runs and isinstance(cold,RefitHistoryRun) and all(isinstance(r,RefitHistoryRun) for r in runs),
                 "缺少按时间排列的原始冷穿和已验收热穿记录")
        identities = [r.trajectory_sha256 for r in (cold,*runs)]
        _require(len(set(identities))==len(identities),"历史轨迹重复或形成循环")
        cold_receipt,cold_audit = _history_records(cold,False)
        records = [_history_records(run,True) for run in runs]
        signed_cold = _load(cold.geometry, cold.geometry_sha256)
        expected = prepare_refit(old_geometry=cold.geometry,old_authored=cold.authored,revised_authored=runs[0].authored,
            trajectory=cold.trajectory,receipt=cold_receipt,audit=cold_audit,original_placement=cold.placement,
            revised_placement=runs[0].placement,source_placement_sha256=cold_placement_sha256,
            reuse_released_pins=True,frame=records[0][0]["refit_source_frame"],retained_ready=cold.retained_ready)
        previous = cold
        for i,(run,(receipt,audit)) in enumerate(zip(runs,records)):
            _require(expected.geometry is not None,expected.reason)
            expected_source = {key: value.item() for key, value in expected.geometry.items()
                               if key.startswith("refit_source_")}
            recorded_source = {key: value for key, value in receipt.items()
                               if key.startswith("refit_source_")}
            _require(expected_source == recorded_source and
                     expected_source["refit_source_trajectory_sha256"] == previous.trajectory_sha256,
                     "热穿回执中的直接来源或采样帧不符")
            for key in ("contact","fps","dt","static_avatar"):
                _require(receipt[key]==cold_receipt[key],"历史求解配置或碰撞人台不符："+key)
            # The paper edit changes each piece's reported area and total mass.
            # Preserve the shell law and density source, plus authored density below.
            for key in ("density_source","native_shell_parameters","unused_input_compliance"):
                _require(receipt["material"][key]==cold_receipt["material"][key],"历史求解材料参数不符："+key)
            actual = _load(run.geometry,run.geometry_sha256)
            for d, rec in ((signed_cold,cold_receipt),(actual,receipt)):
                _require(rec["shell"]["density"] == float(d["density_kg_m2"]),
                         "历史求解整衣面密度与已签几何不符")
            _require({k:v for k,v in receipt["shell"].items() if k!="density"} ==
                     {k:v for k,v in cold_receipt["shell"].items() if k!="density"},
                     "历史求解壳体材质配置不符")
            _require(actual.keys()==expected.geometry.keys(),"回放的热穿输入字段与原生输入不同")
            for key,value in expected.geometry.items():
                # LAPACK builds can differ by a few ulps in the affine inverse.
                same = (actual[key].shape==value.shape and np.allclose(actual[key],value,rtol=0,atol=1e-12)
                        if key=="x0_m" else np.array_equal(actual[key],value))
                _require(same,"热穿输入与直接父帧材料映射不符："+key)
            track = _load(run.trajectory,run.trajectory_sha256)
            _require(np.allclose(track["positions"][0],actual["x0_m"],rtol=0,atol=2e-7),
                     "热穿原生轨迹首态不同于其已签输入")
            next_frame = records[i+1][0]["refit_source_frame"] if i+1<len(runs) else frame
            end = _check_window(track,actual,receipt,audit,next_frame)
            _require(audit["rows"][end]["window12"] is True and end in audit["all_qualifying_end_indices"],
                     "所选直接来源帧未获独立稳定窗放行")
            next_path,next_pose = ((runs[i+1].authored,runs[i+1].placement) if i+1<len(runs)
                                   else (revised_authored,revised_placement))
            _require(_json(_placement_request(run.placement))==_json(_placement_request(next_pose)),
                     "连续改版期间重新摆位")
            old = _load(run.authored)
            _require(old.keys()==signed_cold.keys(),"热穿原纸样的数据字段与冷穿输入不同")
            _check_authored(old,run.placement)
            for key in ("pin_names","pin_idx","pin_w"):
                _require(np.array_equal(old[key],signed_cold[key]),"热穿原纸样与冷穿针身份不同："+key)
            for key in old.keys()-{"x0_m","pin_names","pin_idx","pin_w","pin_target_m"}:
                _require(np.array_equal(old[key],actual[key]),"热穿原纸样与已签输入不同："+key)
            next_paper = _load(next_path)
            validate_geometry(next_paper)
            check_capabilities(next_paper,"ppf")
            _check_authored(next_paper,next_pose)
            expected = map_settled_revision(old,next_paper,track["positions"][end],end,run.trajectory_sha256)
            expected.geometry["refit_source_geometry_sha256"] = np.asarray(run.geometry_sha256)
            expected.geometry["refit_source_audit_sha256"] = np.asarray(run.audit_sha256)
            previous = run
        return expected
    except (OSError, EOFError, BadZipFile, ValueError, KeyError, TypeError, IndexError, np.linalg.LinAlgError) as exc:
        return RefitResult("cold_required", str(exc))
