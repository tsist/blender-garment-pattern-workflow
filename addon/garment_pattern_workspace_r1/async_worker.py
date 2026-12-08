"""One in-flight private Blender proposal per live cloth session. Main-thread API."""
import atexit
from dataclasses import dataclass
import errno
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
from time import perf_counter
from uuid import uuid4

import bpy

from . import async_state, coupled_step, live_cloth as cloth, saved_components

_workers = {}
_RECEIPT_RETRY_SECONDS = 1.0


@dataclass
class Job:
    worker: object
    ticket: str
    key: tuple
    checksum: bytes
    timings: dict
    active: bool = True
    receipt_retry_until: float = 0.0


def single_group(scene):
    run = cloth._session(scene)
    if run is None or len(run.groups) != 1 or run.avatar is None or run.frozen:
        return False
    obj, group = run.groups[0]
    sol = run.solvers[obj]
    return bool(obj not in run.native and group.lanes and sol.native_sewing and not group.stitches
                and not sol.sewing and not run.fasteners and not group.pleats and not group.darts
                and not len(sol.fixed) and len(sol.materials) == len(group.pieces)
                and not (run.layer_enabled and run.layer_levels))


def _check_inputs(scene, run):
    cloth.require_material_unchanged(scene)
    cloth._require_notches_unchanged(scene, run)
    cloth._require_fasteners_current(scene, run)
    cloth.require_avatar_unchanged(scene)
    if cloth.inputs_changed(scene):
        raise cloth.LiveClothError('纸样或摆位已改变，需从新输入重新起算。')


def _protocol(scene):
    if getattr(cloth._session(scene), "animated_tryon", None) is not None:
        from . import motion_worker
        return motion_worker
    if single_group(scene):
        return async_state
    run = cloth._session(scene)
    if not saved_components.unsupported(run) and getattr(run, 'material_handoff', None) is None:
        return coupled_step
    return None


def supports(scene):
    return _protocol(scene) is not None


def _publish(scene, run, protocol, state):
    protocol.install(run, state)
    if run.fasteners:
        from . import fastener_objects
        fastener_objects.sync(scene, pose_only=True)


class _Worker:
    def __init__(self, scene, run):
        self.uid = scene.session_uid
        self.owner = run.owner
        self.protocol = _protocol(scene)
        self.latches = coupled_step.latch_states(run)
        self.job = None
        self.path = Path(tempfile.mkdtemp(prefix='gpw-cloth-'))
        self.proc = None
        try:
            # Write an isolated library of this scene including its referenced datablocks.
            # This operation does not save the current main file or switch its path.
            bpy.data.libraries.write(str(self.path / 'scene.blend'), {scene}, path_remap='ABSOLUTE')
            package = Path(__file__).resolve().parent
            command = [bpy.app.binary_path, '-b', '--factory-startup', '--disable-autoexec',
                       '--threads', '1', '--python-exit-code', '29', '--python',
                       str(package / 'async_worker_entry.py'), '--', str(self.path),
                       str(package), scene.name]
            env = dict(os.environ, PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1',
                       OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
            for key in ('PYTHONPATH', 'PYTHONHOME'):
                env.pop(key, None)
            env['BLENDER_USER_RESOURCES'] = str(self.path / 'user')
            env['BLENDER_USER_CONFIG'] = str(self.path / 'user/config')
            env['BLENDER_USER_SCRIPTS'] = str(self.path / 'user/scripts')
            env['BLENDER_USER_EXTENSIONS'] = str(self.path / 'user/extensions')
            scratch = self.path / 'temp'
            scratch.mkdir()
            env.update(TMP=str(scratch), TEMP=str(scratch), TMPDIR=str(scratch))
            with (self.path / 'worker.log').open('wb') as log:
                self.proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=log, stderr=log,
                    env=env, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        except BaseException:
            self.stop()
            raise

    def stop(self, shutting_down=False):
        proc, root = self.proc, self.path
        if self.job is not None:
            self.job.active = False
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass
        # Never wait for a Blender process on the UI thread.
        def reap():
            if proc is not None:
                try:
                    proc.communicate(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.communicate()
                except OSError:
                    pass
            shutil.rmtree(root, ignore_errors=True)
        if shutting_down:
            reap()
        else:
            threading.Thread(target=reap, name='garment-worker-cleanup', daemon=True).start()


def close(scene=None):
    """Close all, a live scene, or a saved integer session_uid after RNA deletion."""
    keys = list(_workers) if scene is None else [scene if isinstance(scene, int) else scene.session_uid]
    for key in keys:
        worker = _workers.pop(key, None)
        if worker is not None:
            worker.stop()


def cancel(job):
    if job is None or not job.active:
        return
    worker = job.worker
    job.active = False
    if _workers.get(worker.uid) is worker:
        _workers.pop(worker.uid)
        worker.stop()


def submit(scene):
    start = perf_counter()
    run = cloth._session(scene)
    if not supports(scene) or run.state != cloth.RUNNING:
        raise cloth.LiveClothError('当前试衣状态不支持工作进程。')
    _check_inputs(scene, run)
    worker = _workers.get(scene.session_uid)
    protocol = _protocol(scene)
    if worker is not None and (worker.owner != run.owner or worker.protocol is not protocol
                               or worker.latches != coupled_step.latch_states(run)):
        close(scene)
        worker = None
    cold = worker is None
    if cold:
        try:
            worker = _Worker(scene, run)
        except Exception as exc:
            run.state = cloth.PAUSED
            run.blocked = cloth.LiveClothError(f'无法建立试衣工作进程：{exc}', code='SOLVER')
            raise run.blocked from exc
        _workers[scene.session_uid] = worker
    if worker.job is not None:
        raise cloth.LiveClothError('本场景已有一帧在计算。')
    prepared = perf_counter()
    ticket = uuid4().hex
    try:
        snapshot = protocol.capture(run, False)
        checksum = coupled_step.checksum(snapshot) if protocol is coupled_step else protocol.digest(run)
        job = Job(worker, ticket, protocol.quick(run), checksum, {})
        async_state.write(worker.path / 'request.npz', snapshot)
        worker.job = job
        worker.proc.stdin.write((ticket + '\n').encode('ascii'))
        worker.proc.stdin.flush()
        job.timings.update(cold=cold, worker_prepare_s=prepared-start,
                           submit_s=perf_counter()-start)
        return job
    except Exception as exc:
        close(scene)
        run.state = cloth.PAUSED
        run.blocked = cloth.LiveClothError(f'无法提交试衣计算：{exc}', code='SOLVER')
        raise run.blocked from exc


def poll(job, scene, *, allow_moving_grab=False):
    if not job.active:
        return 'STALE'
    worker = job.worker
    run = cloth._session(scene)
    if worker.job is not job:
        job.active = False
        return 'STALE'
    protocol = worker.protocol
    now = protocol.quick(run) if run is not None and _protocol(scene) is protocol else None
    # Only target coordinates are coalescible. The grab ID, checkpoint, scene,
    # physics and start frame must match the committed proposal.
    valid = (now == job.key or (allow_moving_grab and now is not None and now[-1] is not None
                               and now[:-1] == job.key[:-1]))
    if (worker.uid != scene.session_uid or _workers.get(worker.uid) is not worker or not valid):
        cancel(job)
        return 'STALE'
    receive = worker.path / 'receipt.json'
    if not receive.exists() or (job.receipt_retry_until and worker.proc.poll() is not None):
        alive = worker.proc.poll() is None
        if alive and (not job.receipt_retry_until or perf_counter() < job.receipt_retry_until):
            return 'PENDING'
        error_path = worker.path / 'startup-error.txt'
        if alive:
            text = '等待共享占用消失后，本帧回执文件已不在。'
        else:
            text = error_path.read_text('utf8') if error_path.exists() else f'进程退出码 {worker.proc.returncode}'
        cancel(job)
        run.state = cloth.PAUSED
        run.blocked = cloth.LiveClothError(f'试衣工作进程未返回本帧：{text}', code='SOLVER')
        raise run.blocked
    begin = perf_counter()
    try:
        before = protocol.capture(run) if protocol is coupled_step else None
        current_checksum = coupled_step.checksum(before) if before is not None else protocol.digest(run)
        if current_checksum != job.checksum or cloth.inputs_changed(scene):
            cancel(job)
            return 'STALE'
        _check_inputs(scene, run)
        receipt = json.loads(receive.read_text('utf8'))
        if receipt['ticket'] != job.ticket:
            raise ValueError('子进程回执与当前请求不符')
        if 'error' in receipt:
            if receipt.get('avatar_issue'):
                cloth._avatar_issues[scene.session_uid] = receipt['avatar_issue']
            failed = receipt.get('retry_frame')
            code = receipt.get('code', 'SOLVER')
            if failed is not None and (type(failed) is not int or failed != run.frame + 1
                                       or code not in ('SEAM_UNSTABLE', 'AVATAR_CROSSING', 'SOLVER')):
                raise ValueError('工作进程返回的受阻帧与本次提议不符。')
            raise cloth.LiveClothError(receipt['error'], code=code, retry_frame=failed,
                                       seam_ids=tuple(receipt.get('seams', ())))
        state = async_state.read(worker.path / 'answer.npz')
        if state['frame'] != run.frame + 1:
            raise ValueError('子进程返回了不连续的帧')
        if protocol is coupled_step:
            coupled_step.verify_controls(before, state)
        else:
            before = protocol.capture(run)
        receive.unlink()
        try:
            _publish(scene, run, protocol, state)
        except Exception:
            _publish(scene, run, protocol, before)
            raise
        job.timings.update(child_s=receipt['seconds'], publish_s=perf_counter()-begin)
        worker.job, job.active = None, False
        return 'APPLIED'
    except Exception as exc:
        # Windows CRT opens can report only EACCES; unlink retains the native
        # sharing/lock code. Retry only this receipt, before publishing a frame.
        if (os.name == 'nt' and isinstance(exc, OSError) and exc.filename == str(receive)
                and (getattr(exc, 'winerror', None) in (32, 33) or
                     (getattr(exc, 'winerror', None) is None and exc.errno == errno.EACCES))
                and worker.proc.poll() is None):
            now = perf_counter()
            if not job.receipt_retry_until:
                job.receipt_retry_until = now + _RECEIPT_RETRY_SECONDS
            if now < job.receipt_retry_until:
                return 'PENDING'
        cancel(job)
        run.state = cloth.PAUSED
        run.blocked = exc if isinstance(exc, cloth.LiveClothError) else cloth.LiveClothError(
            f'布料预览在第 {run.frame + 1} 帧暂停：{exc}', code='SOLVER')
        raise run.blocked


def _shutdown():
    while _workers:
        _, worker = _workers.popitem()
        worker.stop(shutting_down=True)


atexit.register(_shutdown)
