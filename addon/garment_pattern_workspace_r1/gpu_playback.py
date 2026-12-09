"""Transactional single-child Newton preview. All Blender access stays on its main thread."""
import atexit
from dataclasses import dataclass
import importlib.util
import json
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
import tempfile
from threading import Thread
from time import monotonic, sleep
from uuid import uuid4

import bpy
import numpy as np

_clients = {}


class PlaybackMirror:
    """Keep the committed GPU state. Build CPU checkpoint helpers only on a legacy operation."""
    staged_sewing = False
    grab = None

    def __init__(self, factory, points):
        self.factory = factory
        self.legacy = None
        self.x = np.array(points,dtype=float)
        self.velocity = np.zeros_like(self.x)

    def __getattr__(self, name):
        if self.legacy is None:
            self.legacy = self.factory()
        self.legacy.x = self.x
        self.legacy.velocity = self.velocity
        return getattr(self.legacy,name)

    def restore(self, checkpoint):
        if self.legacy is None:
            self.legacy = self.factory()
        self.legacy.restore(checkpoint)
        self.x,self.velocity = self.legacy.x,self.legacy.velocity


_DEFAULT_WARP_PYTHONS = (
    str(Path(__file__).resolve().parent / ".venv" / "Scripts" / "python.exe"),
    str(Path(__file__).resolve().parent / ".venv" / "bin" / "python"),
)
_probe_cache: dict[str, tuple[bool, str]] = {}


def probe_runtime(force: bool = False) -> tuple[bool, str]:
    """Check whether the configured or auto-discovered GPU Python runtime is ready."""
    py, extra_pp = runtime_spec()
    if py is None:
        return False, "未找到可用的 Warp GPU Python 运行环境（推荐安装含 Warp 的完整扩展包，或在下方指定路径）。"
    key = f"{py}|{extra_pp or ''}"
    if not force and key in _probe_cache:
        return _probe_cache[key]
    if not force:
        tag = "内置扩展 Warp" if extra_pp else py.name
        return True, f"已自动识别运行环境：{tag}（点击「检测环境」可核验显卡型号）"
    try:
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONNOUSERSITE="1")
        for drop in ("PYTHONHOME", "PYTHONPATH"):
            env.pop(drop, None)
        if extra_pp:
            env["PYTHONPATH"] = extra_pp
        proc = subprocess.run(
            [
                str(py),
                "-c",
                (
                    "import warp as wp; wp.init(); "
                    "dev = wp.get_cuda_device(0) if wp.is_cuda_available() else wp.get_cpu_device(); "
                    "print(f'{wp.__version__}|{dev.name}|cuda={wp.is_cuda_available()}')"
                ),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
            env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if proc.returncode == 0:
            lines = [ln.strip() for ln in proc.stdout.splitlines() if "|" in ln]
            if lines:
                ver, dev_name, cuda_flag = (lines[-1].split("|") + ["", "", ""])[:3]
                mode = "CUDA GPU 加速" if "True" in cuda_flag else "CPU 回退模式"
                res = (True, f"检测通过 · Warp {ver} · {dev_name}（{mode}）")
            else:
                res = (True, "检测通过 · GPU 试衣引擎可正常运行")
        else:
            tail = (proc.stderr or proc.stdout or "").strip().splitlines()
            res = (False, f"检测失败：{(tail[-1] if tail else '运行异常')[:120]}")
    except Exception as exc:
        res = (False, f"检测异常：{exc}")
    _probe_cache[key] = res
    return res


def require(scene, doc):
    if interpreter() is None:
        raise ValueError('尚未配置 GPU 试衣运行环境。请安装内置 Warp 的完整扩展包，或在「偏好设置 → 扩展 → 服装打板工作台」中指定安装了 NVIDIA Warp 的 Python。')
    from . import gpu_scene
    gpu_scene._materials(doc,sorted(doc['pieces']))


class GPW_OT_check_gpu_runtime(bpy.types.Operator):
    bl_idname = 'gpw.check_gpu_runtime'
    bl_label = '检测 GPU 试衣环境'
    bl_description = '立即测试当前配置的 Python 与 Warp CUDA 显卡环境是否可正常启动试衣引擎'

    def execute(self, context):
        ok, msg = probe_runtime(force=True)
        self.report({'INFO' if ok else 'WARNING'}, msg)
        for area in context.screen.areas:
            area.tag_redraw()
        return {'FINISHED'}


class GPW_OT_fill_default_gpu_python(bpy.types.Operator):
    bl_idname = 'gpw.fill_default_gpu_python'
    bl_label = '填入自动检测路径'
    bl_description = '将本机已自动发现的 GPU 试衣 Python 路径写入偏好设置并保存'

    def execute(self, context):
        py = interpreter()
        addon = context.preferences.addons.get(__package__)
        if py is None or addon is None:
            self.report({'WARNING'}, '本机未找到默认 GPU 运行环境，请手动选择 python.exe。')
            return {'CANCELLED'}
        addon.preferences.newton_python = str(py)
        _probe_cache.clear()
        self.report({'INFO'}, f'已填入运行路径：{py}')
        return {'FINISHED'}


class GPWPreferences(bpy.types.AddonPreferences):
    bl_idname = __package__
    newton_python: bpy.props.StringProperty(
        name='Python 路径',
        subtype='FILE_PATH',
        description='已安装 NVIDIA Warp（1.17+）的 Python 可执行文件（留空时自动优先使用扩展内置 Warp 环境）',
    )
    cursor_notes: bpy.props.BoolProperty(
        name='光标旁显示操作提示',
        default=True,
        description='当操作被拒或出现告警时，在 3D 视口光标附近短暂弹出中文提示气泡',
    )

    def draw(self, context):
        from . import ui_chrome

        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False

        # Section 1: GPU Simulation Engine Status & Path
        env_box = layout.box()
        py = interpreter()
        ok, status_msg = probe_runtime(force=False)
        ui_chrome.draw_card_header(
            env_box,
            'GPU 物理试衣运行环境',
            icon='PHYSICS',
            badge='已就绪' if ok else '需配置',
        )
        ui_chrome.draw_wrapped_labels(
            env_box,
            status_msg,
            max_units=52.0,
            icon='CHECKMARK' if ok else 'ERROR',
            alert=not ok,
        )
        if py is not None:
            path_col = env_box.column(align=True)
            path_col.enabled = False
            ui_chrome.draw_wrapped_labels(path_col, f'当前生效：{py}', max_units=62.0, icon='FILE_SCRIPT')

        env_box.separator(factor=0.4)
        env_box.prop(self, 'newton_python', text='自定义 Python 路径')
        btn_row = env_box.row(align=True)
        btn_row.scale_y = 1.15
        btn_row.operator('gpw.check_gpu_runtime', text='一键检测 GPU 环境', icon='VIEWZOOM')
        if py is not None and not (self.newton_python or '').strip():
            btn_row.operator('gpw.fill_default_gpu_python', text='锁定当前默认路径', icon='LOCKED')

        ui_box = layout.box()
        ui_chrome.draw_card_header(ui_box, '交互提示偏好', icon='INFO')
        ui_box.prop(self, 'cursor_notes', text='操作被拒时在光标旁显示即时提示')

        # Section 2: Quick-Start Guide & Shortcuts
        guide_box = layout.box()
        ui_chrome.draw_card_header(guide_box, '工作区入口与常用快捷键', icon='QUESTION')
        ui_chrome.draw_wrapped_labels(
            guide_box,
            '1. 顶部菜单栏点击「进入服装打板工作区」，或在 3D 视图侧边栏打开「服装打板」标签进入双窗工作台。',
            max_units=54.0,
            icon='WORKSPACE',
        )
        ui_chrome.draw_wrapped_labels(
            guide_box,
            '2. 推荐工序：制版画轮廓 → 缝合配缝与 15 mm／10 mm 切换 → 智能包裹摆位 → 实时试衣与精算 → 导出 1∶1 DXF。',
            max_units=54.0,
            icon='MOD_CLOTH',
        )
        ui_chrome.draw_wrapped_labels(
            guide_box,
            '3. 常用快捷键：空格 启动／暂停试衣 · Shift+空格 还原摆位 · G／R／B 三维摆片 · N 开关侧边栏。',
            max_units=54.0,
            icon='KEYINGSET',
        )


def _blender_python_executable() -> Path | None:
    """Resolve Blender's bundled Python executable cleanly across Windows/POSIX."""
    exe = Path(sys.executable)
    if exe.is_file() and "python" in exe.stem.lower():
        return exe.resolve()
    base = Path(sys.base_prefix)
    for rel in ("bin/python.exe", "bin/python3", "bin/python", "Scripts/python.exe"):
        cand = base / rel
        if cand.is_file():
            return cand.resolve()
    return None


def _discover_embedded_warp_site() -> str | None:
    """Find site-packages containing `warp` inside Blender's extension wheels without importing it."""
    try:
        spec = importlib.util.find_spec("warp")
    except (ValueError, ModuleNotFoundError):
        spec = None
    if spec is not None and spec.origin:
        site_dir = Path(spec.origin).resolve().parent.parent
        if site_dir.is_dir():
            return str(site_dir)
    # Fallback: scan Blender's extension `.local/lib/python*/site-packages` directories.
    pkg_dir = Path(__file__).resolve().parent
    for parent in (pkg_dir.parent.parent, pkg_dir.parent.parent.parent):
        local_lib = parent / ".local" / "lib"
        if local_lib.is_dir():
            for sp in sorted(local_lib.glob("python*/site-packages")):
                if (sp / "warp" / "__init__.py").is_file():
                    return str(sp.resolve())
    return None


def runtime_spec() -> tuple[Path | None, str | None]:
    """Return `(python_executable, extra_pythonpath)` preferring explicit override -> bundled extension Warp -> local venv."""
    addon = bpy.context.preferences.addons.get(__package__)
    option = getattr(getattr(addon, 'preferences', None), 'newton_python', '')
    raw = option or os.getenv('G05R_NEDO_PYTHON') or os.getenv('G05R_NEWTON_PYTHON')
    if raw:
        path = Path(bpy.path.abspath(raw)).expanduser()
        if path.is_file():
            return path.resolve(), None
    # Zero-venv native Blender Extension mode: Blender's own Python + bundled Warp wheel.
    warp_site = _discover_embedded_warp_site()
    if warp_site is not None:
        bpy_py = _blender_python_executable()
        if bpy_py is not None:
            return bpy_py, warp_site
    for candidate in _DEFAULT_WARP_PYTHONS:
        p = Path(candidate)
        if p.is_file():
            return p.resolve(), None
    return None, None


def interpreter():
    return runtime_spec()[0]


def extra_pythonpath() -> str | None:
    return runtime_spec()[1]


def configure(scene, run, *, restore_gpu=False, legacy=False):
    run.gpu_playback = False
    if legacy:
        run.engine_notice = 'CPU · 原试衣记录'
        return
    if interpreter() is None:
        reason = '请安装含内置 Warp 的完整扩展包，或在偏好设置中选择安装了 NVIDIA Warp 的 Python（或设置 G05R_NEDO_PYTHON）。'
    else:
        from .gpu_scene import export_scene, UnsupportedScene
        temp = tempfile.TemporaryDirectory(prefix='gpw-input-')
        try:
            run.gpu_input = export_scene(scene,temp.name,run=run,backend='nedo')
            run.gpu_input_temp = temp
            reason = ''
        except UnsupportedScene as exc:
            temp.cleanup()
            reason = str(exc)
        except BaseException:
            temp.cleanup()
            raise
    if reason:
        raise ValueError('GPU 试衣无法开始：'+str(reason))
    else:
        run.gpu_playback = True
        preset = getattr(scene, 'gpw_nedo_preset', 'interactive')
        preset_label = {'interactive': '交互档', 'fine': '精细档', 'motion': '动作档'}.get(preset, preset)
        run.engine_notice = f'GPU 试衣 · {preset_label}'
        if not restore_gpu:
            # Native CPU cloth may seed infinitesimal seam impulses for its specific integrator.
            for solver in run.solvers.values():
                solver.velocity.fill(0.)


def _read_output(proc, results, log):
    # The pipe thread never touches bpy or the context it belongs to.
    try:
        with log.open('w',encoding='utf8') as stream:
            for line in proc.stdout:
                if line.startswith('GPW_GPU '):
                    results.put(json.loads(line[len('GPW_GPU '):]))
                else:
                    stream.write(line)
                    stream.flush()
    finally:
        results.put(dict(exited=proc.wait()))


class Client:
    def __init__(self, scene, run):
        self.owner = run.owner
        self.temp = tempfile.TemporaryDirectory(prefix='gpw-newton-')
        self.root = Path(self.temp.name)
        self.queue = Queue()
        self.pending_ticket = None
        self.restore_next = True
        self.last_x = None
        self.proc = self.view = None
        try:
            self.slices = {p['id']:slice(p['offset'],p['offset']+p['count']) for p in run.gpu_input['pieces']}
            count = sum(s.stop-s.start for s in self.slices.values())
            self.view = np.memmap(self.root/'frame.f32',mode='w+',dtype=np.float32,shape=(2,count,3))
            program = Path(__file__).with_name('backends')/'nedo_session_entry.py'
            python, extra_pp = runtime_spec()
            if python is None:
                raise ValueError('NeDO / Warp GPU Python 路径不可用。')
            env = dict(os.environ,PYTHONIOENCODING='utf-8',PYTHONNOUSERSITE='1')
            for key in ('PYTHONHOME','PYTHONPATH'):
                env.pop(key,None)
            if extra_pp:
                env['PYTHONPATH'] = extra_pp
            self.proc = subprocess.Popen([str(python),'-B','-u',str(program),str(self.root),
                run.gpu_input['geometry'],run.gpu_input['material']],
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf8',
                errors='replace',env=env,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            self.thread = Thread(target=_read_output,args=(self.proc,self.queue,self.root/'worker.log'),daemon=True)
            self.thread.start()
        except BaseException:
            self.close()
            raise

    def close(self):
        self.pending_ticket = None
        if self.proc:
            if self.proc.poll() is None:
                self.proc.terminate()
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=2)
            self.proc.stdin.close()
            if hasattr(self,'thread'):
                self.thread.join(timeout=1)
            self.proc.stdout.close()
        if self.view is not None:
            self.view._mmap.close()
        self.temp.cleanup()

    def error(self):
        log = self.root/'worker.log'
        lines = log.read_text(encoding='utf8',errors='replace').splitlines() if log.is_file() else []
        return 'NeDO GPU 进程退出：'+(lines[-1][:350] if lines else '没有进程回执')


def close(scene=None):
    keys = list(_clients) if scene is None else [scene if isinstance(scene,int) else scene.session_uid]
    for uid in keys:
        client = _clients.pop(uid,None)
        if client:
            client.close()


@dataclass
class Job:
    client: Client
    ticket: str
    frame: int
    started: float
    gpu: bool = True


def submit(scene):
    from . import async_worker, live_cloth
    run = live_cloth._session(scene)
    async_worker._check_inputs(scene,run)
    reason = active_limit(run)
    if reason:
        raise ValueError(reason)
    client = _clients.get(scene.session_uid)
    if client is None or client.owner != run.owner or client.proc.poll() is not None:
        close(scene)
        client = _clients[scene.session_uid] = Client(scene,run)
    if client.proc.poll() is not None:
        raise ValueError(client.error())
    if client.pending_ticket is not None:
        raise ValueError('上一帧仍在计算。')
    job = Job(client,uuid4().hex,run.frame,monotonic())
    from . import api, craft_state
    doc = api.view(scene)
    persistent_frozen = {pid for pid in doc.get('pieces', {}) if craft_state.piece_state(doc, pid)['frozen']}
    eff_frozen = sorted(set(run.frozen) | persistent_frozen)
    cmd = dict(ticket=job.ticket,frame=run.frame,released=sorted(run.released_pins),
               frozen=eff_frozen,
               preset=getattr(scene, 'gpw_nedo_preset', 'interactive'))
    stamps = tuple(id(run.solvers[obj].x) for obj,group in run.groups)
    if client.restore_next or client.last_x != stamps:
        snapshot = client.root/(job.ticket+'.npz')
        q,v = (np.empty(client.view.shape[1:],np.float32) for _ in range(2))
        for obj,group in run.groups:
            solver = run.solvers[obj]
            for name,offset,count in group.pieces:
                q[client.slices[name]] = solver.x[offset:offset+count]
                v[client.slices[name]] = solver.velocity[offset:offset+count]
        np.savez(snapshot,q=q,v=v)
        cmd['restore'] = str(snapshot)
        client.restore_next = False
    brush = getattr(run.grab_solver,'grab',None)
    if brush is not None:
        _,_,offset,_ = live_cloth._piece_solver(run,brush.piece_id)
        shift = client.slices[brush.piece_id].start-offset
        contact = brush.position(run.grab_solver.x)
        displacement = brush.target - contact
        scale = max(float(np.abs(displacement).max()), 1e-12)
        direction = displacement / scale
        # A distant pointer must never teleport a material point through its neighbours.
        step = min(scale, .95 / (live_cloth.FPS * max(np.linalg.norm(direction), 1e-12)))
        cmd['brush'] = dict(nodes=(brush.nodes+shift).tolist(), support=(brush.support+shift).tolist(),
                            bary=list(brush.bary), paper_m=(brush.paper*.001).tolist(),
                            radius_m=max(brush.radius*.001, np.finfo(float).tiny),
                            displacement=(step*direction).tolist(),
                            pull_through=bool(getattr(brush, 'pull_through', False)),
                            untangle=bool(getattr(brush, 'untangle', False)))
    try:
        client.proc.stdin.write(json.dumps(cmd)+'\n')
        client.proc.stdin.flush()
    except OSError as exc:
        raise ValueError(client.error()) from exc
    client.pending_ticket = job.ticket
    return job


def active_limit(run):
    if getattr(run,'animated_tryon',None) is not None:
        return '动态人台请使用后台动作精算入口。'
    return ''


def cancel(job):
    if job.client.pending_ticket == job.ticket:
        job.client.pending_ticket = None
        job.client.restore_next = True


def poll(job, scene, *, allow_moving_grab=False):
    from . import live_cloth
    client = job.client
    if client.pending_ticket != job.ticket:
        return 'STALE'
    run = live_cloth._session(scene)
    if run is None or run.owner!=client.owner or run.frame!=job.frame or run.state!=live_cloth.RUNNING:
        cancel(job)
        return 'STALE'
    while True:
        try:
            response = client.queue.get_nowait()
        except Empty:
            if client.proc.poll() is not None:
                raise ValueError(client.error())
            if monotonic()-job.started > 90:
                close(scene)
                raise ValueError('NeDO GPU 等待超过 90 秒，已保留上一帧布面与速度。')
            return 'PENDING'
        if 'exited' in response:
            raise ValueError(client.error())
        if response['ticket']==job.ticket:
            break
    if response['frame']!=run.frame+1:
        cancel(job)
        raise ValueError('GPU 回执帧序与当前布面不一致。')
    q,v = client.view.copy().astype(np.float64)
    if not np.isfinite(q).all() or not np.isfinite(v).all():
        cancel(job)
        raise ValueError('GPU 返回无效位置或速度，上一帧保持可恢复。')
    surfaces = {}
    for obj,group in run.groups:
        solver = run.solvers[obj]
        rows = [client.slices[pid] for pid,_,_ in group.pieces]
        solver.x = np.concatenate([q[s] for s in rows])
        solver.velocity = np.concatenate([v[s] for s in rows])
        if obj not in run.native:
            obj.data.vertices.foreach_set('co',solver.x.astype(np.float32).ravel())
            obj.data.update()
        for pid,offset,count in group.pieces:
            surfaces[pid] = tuple(map(tuple,solver.x[offset:offset+count].tolist())),run.surfaces[pid][1]
    run.surfaces = surfaces
    client.last_x = tuple(id(run.solvers[obj].x) for obj,group in run.groups)
    run.frame = response['frame']
    client.pending_ticket = None
    run.release_motion.clear()
    if not hasattr(run,'gpu_first_frame'):
        run.gpu_first_frame = dict(worker_pid=client.proc.pid,request_to_publish_s=monotonic()-job.started,
            start_to_publish_s=monotonic()-getattr(run,'playback_start_clock',job.started),
            **{k:response[k] for k in ('setup_s','capture_s','compute_s','readback_s')})
    return 'APPLIED'


def step(scene):
    job = submit(scene)
    while poll(job,scene)=='PENDING':
        sleep(.002)


atexit.register(close)
