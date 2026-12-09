"""Connect the ordinary grab tool to a published static fitting via Pure-Warp NeDO GPU."""
from __future__ import annotations

import atexit
from dataclasses import dataclass
from hashlib import file_digest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import bpy
from bpy.app.handlers import persistent
import numpy as np

from . import api, automatic_fit, gpu_playback, gpu_scene, joint_arrangement_ui as joint, live_cloth
from . import precise_tryon as precise, refit_review, seam_display
from .backends.nedo_grab_transport import NedoGrabTransport
from .grab_constraints import Grab, vector


_runs = {}
_retiring = []
_finished = {}
_RECOVERY_FRAMES = 24
_GRAB_FRAMES = 480


@dataclass
class Panel:
    vertices: np.ndarray
    faces: np.ndarray
    paper: np.ndarray


@dataclass(eq=False)
class Run:
    scene: bpy.types.Scene
    parent: bpy.types.Scene
    guard: dict
    source_state: tuple
    temp: TemporaryDirectory
    transport: NedoGrabTransport
    task: dict
    geometry: dict
    panels: dict
    owner: str
    points: np.ndarray
    display: dict
    window: object = None
    window_state: tuple | None = None
    frame: int = 0
    hold_limit: int = 0
    phase: str = 'STARTING'
    message: str = '正在从已穿审样准备 NeDO 拉布'
    grab: Grab | None = None
    desired: tuple | None = None
    submitted: tuple | None = None
    release_at: int | None = None
    pending: bool = True


def _get(scene):
    return _runs.get(scene.session_uid)


def eligible(scene):
    parent = scene.get(precise.STATIC_RESULT)
    if not parent or parent.get(precise.SOURCE) != scene or refit_review.SNAPSHOT not in parent:
        return False
    try:
        receipt = json.loads(parent.get('gpw_precise_receipt', '{}'))
    except (TypeError, ValueError):
        return False
    return bool(receipt.get('revision') == api.view(scene)['revision'] and receipt.get('mode') == 'static')


def active(scene):
    return _get(scene) is not None


def ready(scene):
    run = _get(scene)
    return run is not None and run.phase in {'READY', 'DRAGGING', 'RECOVERING', 'FINISHING'}


def notice(scene):
    run = _get(scene)
    return run.message if run else _finished.get(scene.session_uid, {}).get('notice', '')


def status(scene):
    run = _get(scene)
    if run is None:
        return dict(_finished.get(scene.session_uid, {'state': 'IDLE'}))
    return dict(state=run.phase, notice=run.message, frame=run.frame,
                source_revision=run.task['revision'], owner=run.owner, grab=info(scene))


def frame(scene):
    return _runs[scene.session_uid].frame


def owner(scene):
    return _runs[scene.session_uid].owner


def surfaces(scene):
    run = _get(scene)
    return run.display if run else {}


def material_chart(scene, piece_id):
    return _runs[scene.session_uid].panels[piece_id].paper


def info(scene):
    run = _get(scene)
    return run.grab.info(run.points) if run and run.grab else None


def frozen_pieces(scene):
    run = _get(scene)
    if run is not None:
        return tuple(sorted(run.transport._frozen_pieces))
    from . import craft_state
    doc = api.view(scene)
    return tuple(sorted(pid for pid in doc.get('pieces', {}) if craft_state.piece_state(doc, pid)['frozen']))


def freeze_piece(scene, piece_id, frozen=True):
    run = _get(scene)
    if run is None:
        raise ValueError('当前未进入已穿拉布会话。')
    if piece_id not in run.panels:
        raise ValueError(f'裁片 {piece_id} 不在当前拉布布面中。')
    if frozen and run.grab is not None and run.grab.piece_id == piece_id:
        raise ValueError('请先松开正在拉动的裁片，再冻结它。')
    cur = set(run.transport._frozen_pieces)
    if frozen:
        cur.add(piece_id)
    else:
        cur.discard(piece_id)
    run.transport.set_frozen(cur)
    return tuple(sorted(cur))


def _source_state(scene):
    avatar = scene.gpw_place.reference
    parent = scene.get(precise.STATIC_RESULT)
    return (api.view(scene)['revision'], scene.frame_current, scene.frame_subframe,
            scene.render.fps, scene.render.fps_base, avatar.session_uid if avatar else None,
            scene.gpw_place.avatar_collision_enabled, scene.gpw_place.avatar_clearance_mm,
            scene.gpw_precise_narrow_seams, scene.gpw_joint_python, scene.get(joint._AUTHORITY),
            parent.session_uid if parent else None, live_cloth.state(scene))


def _display(run, points):
    run.points = np.ascontiguousarray(points, dtype=np.float32)
    run.display = {pid: (run.points[panel.vertices], panel.faces) for pid, panel in run.panels.items()}


def _export(scene, folder):
    with bpy.context.temp_override(scene=scene, view_layer=scene.view_layers[0]):
        return gpu_scene.export_scene(scene, folder, backend='nedo', prepared_only=False,
                                      include_seam_paths=True, include_seam_observations=True)


def start(scene, *, window=None):
    if active(scene):
        raise ValueError('此场景的已穿拉布仍在运行。')
    if any(uid == scene.session_uid and not transport.done for uid, _, transport in _retiring):
        raise ValueError('上一轮拉布正在退出，请稍候。')
    if (not eligible(scene) or live_cloth.state(scene) != 'IDLE' or precise.busy(scene)
            or automatic_fit.busy(scene) or scene.as_pointer() in joint._jobs):
        raise ValueError('请在制版场景从当前静立审样接手，先结束正在计算的试衣或摆位。')
    python = gpu_playback.interpreter()
    if python is None:
        raise ValueError('尚未找到 NeDO / Warp GPU Python 运行时，请在插件偏好设置中配置 Python 路径。')
    parent = scene[precise.STATIC_RESULT]
    if window is not None and window.scene != scene:
        raise ValueError('请在当前制版窗口发起已穿拉布。')
    window_state = (window.workspace.session_uid, window.screen.session_uid) if window is not None else None
    temp = TemporaryDirectory(prefix='gpw-worn-grab-')
    folder = Path(temp.name)
    try:
        authored = _export(scene, folder / 'source')
        contact = precise.scene_contact_parameters(scene, moving_avatar=False)
        path = folder / 'worn.npz'
        provenance = refit_review.prepare_worn(scene, parent, authored['geometry'], path, contact)
        guard = refit_review.publication_inputs(scene, parent, authored['geometry'], contact)
        provenance['authored_sha256'] = guard['authored']
        with np.load(path, allow_pickle=False) as loaded:
            geometry = dict(loaded)
        panels = {}
        for index, piece in enumerate(geometry['piece_names'].tolist()):
            ids = np.flatnonzero(geometry['piece_id'] == index)
            if not len(ids) or not np.array_equal(ids, np.arange(ids[0], ids[-1] + 1)):
                raise ValueError('签名审样的裁片点序不连续。')
            faces = geometry['tri'][geometry['piece_id'][geometry['tri'][:, 0]] == index] - ids[0]
            panels[piece] = Panel(ids, np.ascontiguousarray(faces), geometry['rest_xy_m'][ids] * 1000.)
        appearance = precise._capture_appearance(scene, geometry)
        try:
            seam_plan = seam_display.snapshot(api.view(scene), authored, geometry, appearance[0])
        except (KeyError, TypeError, ValueError, RuntimeError) as error:
            seam_plan, seam_reason = None, str(error)
        else:
            seam_reason = ''
        task = dict(scene=scene, geometry=str(path), authored=authored['geometry'], clip=None, settle=0,
                    first=scene.frame_current, last=scene.frame_current, subframe=scene.frame_subframe,
                    source=scene.gpw_place.reference.name, revision=provenance['source_revision'],
                    appearance=appearance, seam_plan=seam_plan, seam_reason=seam_reason,
                    source_pose=guard['pose'], contact=contact, refit=provenance)
        preset = getattr(scene, 'gpw_nedo_preset', 'interactive')
        if preset == 'motion':
            preset = 'interactive'
        transport = NedoGrabTransport(
            path,
            authored['material'],
            folder / 'solver',
            python,
            preset=preset,
            fps=24.0,
            extra_pythonpath=gpu_playback.extra_pythonpath(),
        )
    except BaseException:
        temp.cleanup()
        raise
    run = Run(scene, parent, guard, _source_state(scene), temp, transport, task, geometry,
              panels, uuid4().hex, geometry['x0_m'], {}, window=window, window_state=window_state)
    _display(run, run.points)
    _runs[scene.session_uid] = run
    _finished.pop(scene.session_uid, None)
    if not bpy.app.timers.is_registered(_poll):
        bpy.app.timers.register(_poll, first_interval=.02, persistent=True)
    return status(scene)


def pick_view(context, pixel):
    from . import surface_pen_core
    hit = surface_pen_core.pick_view(context, api.view(context.scene), pixel, allow_running=True)
    return hit if hit.status == 'HIT' else None


def visible_point(context, piece_id, paper_mm):
    from . import surface_pen_core
    return surface_pen_core.visible_point(context, api.view(context.scene), piece_id, paper_mm, allow_running=True)


def grab_begin(scene, piece_id, paper_mm, radius_mm=35., *, expected_frame=None):
    run = _get(scene)
    if run is None or run.phase != 'READY' or (expected_frame is not None and run.frame != expected_frame):
        raise ValueError('当前已穿布面或帧已变更，请重新拾取。')
    panel = run.panels.get(piece_id)
    if panel is None:
        raise ValueError('当前已穿布面没有此裁片。')
    run.grab = Grab(piece_id, paper_mm, radius_mm, panel.paper, panel.faces, panel.vertices[0], run.points)
    run.phase, run.message = 'DRAGGING', '正在实时拉布'
    return info(scene)


def _dragging(scene):
    run = _get(scene)
    if run is None or run.phase != 'DRAGGING' or run.grab is None:
        raise ValueError('该次已穿拉布已结束，请重新拾取。')
    return run


def grab_update(scene, target):
    run = _dragging(scene)
    run.grab.target = vector(target, 3, '世界拖动目标')
    run.desired = tuple(run.grab.target)
    _dispatch(run)
    return info(scene)


def grab_release(scene):
    run = _dragging(scene)
    if run.desired is None or (np.array_equal(run.grab.origin, run.desired) and run.submitted is None):
        return cancel(scene)
    run.phase, run.message = 'RECOVERING', '松手后正在用 NeDO GPU 复稳整衣'
    _dispatch(run)
    return status(scene)


def _dispatch(run):
    if run.pending:
        return
    send = run.transport.send
    can_pull = run.frame + 1 <= run.hold_limit
    if can_pull and run.desired is not None and run.desired != run.submitted:
        anchor = run.grab
        brush = dict(
            id=anchor.grab_id,
            piece=anchor.piece_id,
            support=anchor.support,
            bary=anchor.bary,
            nodes=anchor.nodes,
            weights=anchor.weights[:, 0],
            radius_mm=float(getattr(anchor, 'radius', 35.0)),
        )
        if send('grab', brush=brush, target=run.desired):
            run.submitted = run.desired
            run.pending = True
    elif run.phase == 'DRAGGING' and run.submitted is not None:
        if can_pull:
            run.pending = send('advance', frames=1)
        else:
            run.message = '本次牵引已到帧预算，可松手复稳或取消'
    elif run.phase == 'RECOVERING':
        if run.release_at is None:
            start_frame = run.frame
            if send('release', frames=1):
                run.release_at = start_frame
                run.pending = True
        elif run.frame - run.release_at < _RECOVERY_FRAMES:
            remaining = _RECOVERY_FRAMES - (run.frame - run.release_at)
            run.pending = send('advance', frames=min(6, remaining))
        elif send('finish'):
            run.phase, run.message, run.pending = 'FINISHING', '正在发布复稳后的新审样', True


def _publish(run, event):
    folder = Path(run.temp.name)
    exported = _export(run.scene, folder / 'publication')
    contact = precise.scene_contact_parameters(run.scene, moving_avatar=False)
    if refit_review.publication_inputs(run.scene, run.parent, exported['geometry'], contact) != run.guard:
        raise ValueError('拉布期间纸样、姿态或来源已变更，原审样仍可回看。')
    report = dict(event['receipt'])
    with np.load(event['trajectory'], allow_pickle=False) as archive:
        states = archive['positions'].copy()
    if len(states) < 2 or not np.isfinite(states).all():
        raise ValueError('拉布复稳轨迹无效，原审样仍可回看。')
    native_hash = report['trajectory_sha256']
    path = folder / 'published-24hz.npz'
    np.savez(path, positions=states, frame_times_s=np.arange(len(states)) / 24.0)
    with path.open('rb') as stream:
        report['trajectory_sha256'] = file_digest(stream, 'sha256').hexdigest()
    report['contact'] = contact
    report['worn_grab'] = dict(
        native_trajectory_sha256=native_hash,
        native_rate=24,
        release_frame=run.release_at,
        final_frame=run.frame,
    )
    return precise._publish(run.task, states, report, None)


def _close(run, phase, message, *, review=None, notify=True):
    uid = run.scene.session_uid
    _runs.pop(uid, None)
    run.transport.cancel()
    _retiring.append((uid, run.temp, run.transport))
    outcome = dict(state=phase, notice=message, frame=run.frame, source_revision=run.task['revision'])
    if review is not None:
        outcome['review'] = review.name
    if notify:
        _finished[uid] = outcome
        from . import cloth_grab_ui
        cloth_grab_ui.worn_finished(run.scene, message)
    return outcome


def cancel(scene):
    run = _get(scene)
    return _close(run, 'CANCELLED', '已取消拉布，仍可回看原审样') if run else status(scene)


def _step(run):
    if run.window is not None and (run.window not in bpy.context.window_manager.windows[:]
            or run.window.scene != run.scene
            or (run.window.workspace.session_uid, run.window.screen.session_uid) != run.window_state):
        _close(run, 'CANCELLED', '制版窗口已切换，已退出拉布')
        return
    if _source_state(run.scene) != run.source_state:
        _close(run, 'CANCELLED', '纸样、姿态或碰撞设置已改变，已退出拉布')
        return
    event = run.transport.poll()
    if event is not None:
        run.pending = False
        if event.get('failure'):
            _close(run, 'FAILED', event['failure'])
            return
        op, reply = event['op'], event['reply']
        if event.get('points') is not None:
            run.frame = reply['frame']
            _display(run, event['points'])
        if op == 'ready':
            run.hold_limit = run.frame + _GRAB_FRAMES - _RECOVERY_FRAMES - 2
            run.phase, run.message = 'READY', '已穿布面就绪，可直接拖动整理褶皱'
        elif op == 'finish':
            review = _publish(run, event)
            _close(run, 'COMPLETED', '松手后已复稳，可回看新审样', review=review)
            if run.window is not None and run.scene.gpw_precise_open_static:
                try:
                    precise.switch_review(run.window, review)
                except (ReferenceError, RuntimeError, ValueError):
                    pass
            return
        from . import simulation_controls
        simulation_controls._redraw(run.scene)
    _dispatch(run)


def _poll():
    observed = {scene.session_uid for scene in bpy.data.scenes}
    for uid, run in tuple(_runs.items()):
        if uid not in observed:
            _runs.pop(uid)
            run.transport.cancel()
            _retiring.append((uid, run.temp, run.transport))
            continue
        try:
            _step(run)
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, ReferenceError) as error:
            _close(run, 'FAILED', str(error))
    for entry in _retiring[:]:
        _, temp, transport = entry
        if transport.done:
            try:
                temp.cleanup()
            except PermissionError:
                continue
            _retiring.remove(entry)
    return .02 if _runs or _retiring else None


def poll(scene):
    _poll()
    return status(scene)


@persistent
def clear(_dummy=None):
    for run in tuple(_runs.values()):
        _close(run, 'CANCELLED', '场景已切换，已退出拉布')
    _finished.clear()


def register():
    for handlers in (bpy.app.handlers.load_pre, bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre):
        handlers.append(clear)


def unregister():
    clear()
    for handlers in (bpy.app.handlers.load_pre, bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre):
        if clear in handlers:
            handlers.remove(clear)


atexit.register(clear)
