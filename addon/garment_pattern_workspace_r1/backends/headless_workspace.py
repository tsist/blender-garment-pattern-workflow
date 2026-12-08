"""Run a headless PPF job on local scratch and publish its original outputs together."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import stat
import tempfile
from zipfile import ZIP_STORED, ZipFile


_VISIBLE = ("worker.log", "native/trajectory.npz", "native/receipt.json", "native/native.log")


def _is_link(info):
    return (stat.S_ISLNK(info.st_mode) or
            bool(getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT))


def _publish(local, staged):
    if _is_link(local.lstat()):
        raise ValueError(f"Cannot archive a linked solver workspace: {local}")
    for name in ("native/receipt.json", "native/trajectory.npz"):
        if not (local / name).is_file():
            raise FileNotFoundError(f"Missing headless PPF output: {local / name}")
    with ZipFile(staged / "native-scene.zip", "x", compression=ZIP_STORED) as archive:
        for directory, folders, files in os.walk(local, onerror=_raise_walk_error):
            parent = Path(directory)
            for name in (*folders, *files):
                path = parent / name
                if _is_link(path.lstat()):
                    raise ValueError(f"Cannot archive a linked workspace entry: {path}")
            relative_dir = parent.relative_to(local)
            if not folders and not files and relative_dir != Path("."):
                archive.write(parent, relative_dir.as_posix())
            for name in files:
                relative = relative_dir / name
                if relative.as_posix() in _VISIBLE:
                    dest = staged / relative
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(local / relative, dest)
                else:
                    archive.write(local / relative, relative.as_posix())


def _raise_walk_error(error):
    raise error


@contextmanager
def headless_workspace(target, *, scratch_root=None):
    """Yield a nonexistent solver output path. Wait for the worker and call job.read() inside.

    On success the original receipt, trajectory and logs are directly readable in target;
    native-scene.zip contains the remaining native files. On failure the adjacent lock
    file identifies the untouched scratch directory for recovery.
    """
    target = Path(target).absolute()
    if not target.name or target.name == "..":
        raise ValueError("Expected a named output directory")
    target.parent.mkdir(parents=True, exist_ok=True)
    target = target.parent.resolve(strict=True) / target.name
    scratch_parent = Path(scratch_root or tempfile.gettempdir()).resolve()
    if scratch_parent.is_relative_to(target):
        raise ValueError("The scratch root must be outside the persistent target")
    scratch_parent.mkdir(parents=True, exist_ok=True)
    lock = target.with_name(f".{target.name}.headless-workspace.json")
    with lock.open("x", encoding="utf8") as marker:
        try:
            try:
                original = target.lstat()
            except FileNotFoundError:
                original = None
            if original and (_is_link(original) or not stat.S_ISDIR(original.st_mode) or any(target.iterdir())):
                raise FileExistsError(f"Headless output target is occupied: {target}")
            scratch = Path(tempfile.mkdtemp(prefix="gpw-headless-", dir=scratch_parent))
        except BaseException:
            marker.close()
            lock.unlink()
            raise
        local = scratch / "solver"
        staged = target.with_name(f".{target.name}-publish-{scratch.name}")
        try:
            json.dump({"target": str(target), "scratch": str(scratch), "staging": str(staged)}, marker)
            marker.flush()
            yield local
            staged.mkdir()
            _publish(local, staged)
            if original is not None:
                if not os.path.samestat(original, target.lstat()):
                    raise FileExistsError(f"Headless output target was replaced: {target}")
                target.rmdir()  # Fails if another writer populated the originally empty target.
            elif os.path.lexists(target):
                raise FileExistsError(f"Headless output target was created during the run: {target}")
            staged.rename(target)
        except BaseException as error:
            error.add_note(f"Headless workspace retained: {scratch}. Recovery locator: {lock}.")
            if staged.exists():
                error.add_note(f"Unpublished staging directory: {staged}")
            raise
    shutil.rmtree(scratch)
    lock.unlink()
