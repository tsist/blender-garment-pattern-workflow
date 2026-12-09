"""ASCII compiler path protection for NVIDIA Warp / NVRTC on Windows.

On Windows, NVRTC and Warp's native loaders interpret file paths using the system
ANSI code page while Warp passes UTF-8 strings. When a Windows user profile,
TEMP folder, Warp install path, or kernel cache directory contains non-ASCII
characters (e.g. Chinese project paths or usernames), CUDA compilation fails with
error code 6 or UnicodeEncodeError.

This module maps non-ASCII directories to session-local DOS device aliases
(`\\\\.\\GPWP_<hash>`) via DefineDosDeviceW (falling back to 8.3 short paths),
rewriting only the arguments handed to `warp._src.build.build_cuda` and
`load_cuda`, plus enforcing UTF-8 writes for generated kernel source files.
"""
from __future__ import annotations

import contextlib
import functools
import hashlib
import inspect
import os
import sys
import tempfile
import threading
import types

DEVICE_PREFIX = "GPWP_"
_BS = chr(92)
DEVICE_ROOT = _BS * 2 + "." + _BS
LONG_PREFIX = _BS * 2 + "?" + _BS
NT_PREFIX = _BS + "??" + _BS

_marked: set[str] = set()
_env_lock = threading.Lock()
_env_users = 0
_env_saved: dict[str, str] = {}
_hook_lock = threading.Lock()
_applied = False


def _plain(path: str) -> str:
    return path[4:] if path.startswith(LONG_PREFIX) else path


def _kernel32():
    import ctypes
    from ctypes import wintypes

    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.DefineDosDeviceW.argtypes = [wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR]
    k.DefineDosDeviceW.restype = wintypes.BOOL
    k.QueryDosDeviceW.argtypes = [wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD]
    k.QueryDosDeviceW.restype = wintypes.DWORD
    k.GetShortPathNameW.argtypes = [wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD]
    k.GetShortPathNameW.restype = wintypes.DWORD
    return k, ctypes


def _device_target(k, ctypes, name: str) -> str | None:
    buf = ctypes.create_unicode_buffer(32768)
    n = k.QueryDosDeviceW(name, buf, len(buf))
    return buf.value if n else None


def _device_alias(path: str) -> str | None:
    if sys.platform != "win32":
        return None
    target = os.path.normpath(_plain(path))
    if not os.path.isdir(target):
        return None
    digest = hashlib.sha256(os.path.normcase(target).encode("utf-8")).hexdigest()[:16]
    name = DEVICE_PREFIX + digest
    k, ctypes = _kernel32()
    want = NT_PREFIX + target
    have = _device_target(k, ctypes, name)
    if have is None:
        # 0x8 = DDD_NO_BROADCAST_SYSTEM
        if not k.DefineDosDeviceW(0x8, name, target):
            return None
        have = _device_target(k, ctypes, name)
    if have is None or os.path.normcase(have) != os.path.normcase(want):
        return None
    alias = DEVICE_ROOT + name
    try:
        return alias if os.path.samefile(alias, target) else None
    except OSError:
        return None


def _short_path_name(path: str) -> str | None:
    if sys.platform != "win32":
        return None
    k, ctypes = _kernel32()
    size = k.GetShortPathNameW(path, None, 0)
    if not size:
        return None
    buf = ctypes.create_unicode_buffer(size)
    n = k.GetShortPathNameW(path, buf, size)
    return buf.value if 0 < n < size else None


def ascii_alias(path: str | None, makers=None) -> str | None:
    """Return an ASCII spelling for existing directory `path`, or `path` unchanged."""
    if not path or path.isascii():
        return path
    for make in (makers if makers is not None else (_device_alias, _short_path_name)):
        try:
            candidate = make(path)
        except (OSError, AttributeError, ValueError):
            candidate = None
        if candidate and candidate.isascii():
            return candidate
    return path


def _ascii_file(path: str | None, root: str | None, kind: str) -> str | None:
    if not path or path.isascii():
        return path
    plain = os.path.normpath(_plain(path))
    if root:
        top = os.path.normpath(_plain(root))
        if os.path.normcase(plain).startswith(os.path.normcase(top) + os.sep):
            alias = ascii_alias(top)
            suffix = plain[len(top) :]
            if alias and alias.isascii() and suffix.isascii():
                return alias + suffix
    head, tail = os.path.split(plain)
    alias = ascii_alias(head)
    if alias and alias.isascii() and tail.isascii():
        return os.path.join(alias, tail)
    _marked.add(kind)
    return path


def _original(fn):
    return getattr(fn, "__wrapped__", fn)


def _params(fn):
    return inspect.signature(_original(fn)).parameters


def contract_holds(build) -> bool:
    """Verify Warp build module exposes expected `warp_home`, `build_cuda`, `load_cuda`."""
    try:
        return (
            isinstance(getattr(build, "warp_home", None), str)
            and "warp_home" in _original(build.build_cuda).__code__.co_names
            and list(_params(build.build_cuda))[:3] == ["cu_path", "arch", "output_path"]
            and "pch_dir" in _params(build.build_cuda)
            and list(_params(build.load_cuda))[:1] == ["input_path"]
        )
    except (AttributeError, TypeError, ValueError):
        return False


@contextlib.contextmanager
def _ascii_temp_env(environ=None):
    global _env_users
    env = os.environ if environ is None else environ
    with _env_lock:
        if _env_users == 0:
            _env_saved.clear()
            try:
                for key in ("TEMP", "TMP"):
                    value = env.get(key)
                    if value and not value.isascii():
                        alias = ascii_alias(value)
                        if alias and alias.isascii():
                            _env_saved[key] = value
                            env[key] = alias
                        else:
                            _marked.add("temp")
            except BaseException:
                env.update(_env_saved)
                _env_saved.clear()
                raise
        _env_users += 1
    try:
        yield
    finally:
        with _env_lock:
            _env_users -= 1
            if _env_users == 0:
                env.update(_env_saved)
                _env_saved.clear()


def _with_home(cuda_fn, build, home: str):
    if home == build.warp_home:
        return cuda_fn
    names = dict(vars(build))
    names["warp_home"] = home
    fn = types.FunctionType(
        cuda_fn.__code__,
        names,
        cuda_fn.__name__,
        cuda_fn.__defaults__,
        cuda_fn.__closure__,
    )
    fn.__kwdefaults__ = cuda_fn.__kwdefaults__
    return fn


def _wrap_build_cuda(build, config):
    cuda = build.build_cuda
    if getattr(cuda, "_gpw_ascii", False):
        return

    def _rewrite(cu_path, output_path, pch_dir):
        root = getattr(config, "kernel_cache_dir", None)
        cu_out = _ascii_file(cu_path, root, "cache")
        out_p = _ascii_file(output_path, root, "cache")
        pch_out = _ascii_file(pch_dir, None, "temp") if pch_dir else pch_dir
        home = ascii_alias(build.warp_home) or build.warp_home
        if not home.isascii():
            _marked.add("runtime")
        return _with_home(cuda, build, home), cu_out, out_p, pch_out

    @functools.wraps(cuda)
    def build_cuda(cu_path, arch, output_path, *args, pch_dir=None, **kwargs):
        try:
            fn, cu, out_p, pch = _rewrite(cu_path, output_path, pch_dir)
        except Exception:
            _marked.add("contract")
            return cuda(cu_path, arch, output_path, *args, pch_dir=pch_dir, **kwargs)
        with _ascii_temp_env():
            return fn(cu, arch, out_p, *args, pch_dir=pch, **kwargs)

    build_cuda._gpw_ascii = True
    build.build_cuda = build_cuda


def _wrap_load_cuda(build, config):
    load = build.load_cuda
    if getattr(load, "_gpw_ascii", False):
        return

    @functools.wraps(load)
    def load_cuda(input_path, *args, **kwargs):
        try:
            path = _ascii_file(input_path, getattr(config, "kernel_cache_dir", None), "cache")
        except Exception:
            _marked.add("contract")
            path = input_path
        return load(path, *args, **kwargs)

    load_cuda._gpw_ascii = True
    build.load_cuda = load_cuda


def _utf8_open(file, mode="r", buffering=-1, encoding=None, *args, **kwargs):
    if encoding is None and "b" not in mode and any(c in mode for c in "wax"):
        encoding = "utf-8"
    return open(file, mode, buffering, encoding, *args, **kwargs)


def _utf8_source(context):
    if context is not None and getattr(context, "open", None) is not _utf8_open:
        context.open = _utf8_open


class _AfterImport:
    def __init__(self, name: str, then):
        self.name = name
        self.then = then

    def find_spec(self, fullname, path=None, target=None):
        if fullname != self.name:
            return None
        import importlib.machinery

        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None or not hasattr(spec.loader, "exec_module"):
            return None
        orig_exec = spec.loader.exec_module
        finder = self

        def exec_module(module):
            orig_exec(module)
            finder.remove()
            finder.then()

        spec.loader.exec_module = exec_module
        return spec

    def remove(self):
        with contextlib.suppress(ValueError):
            sys.meta_path.remove(self)


def _after_import(name: str, then):
    with _hook_lock:
        if not any(isinstance(f, _AfterImport) and f.name == name for f in sys.meta_path):
            sys.meta_path.insert(0, _AfterImport(name, then))


def ensure_ascii_cache_dir() -> str | None:
    """Return an ASCII-safe kernel cache directory if the default path is non-ASCII."""
    if sys.platform != "win32":
        return None
    local_app = os.environ.get("LOCALAPPDATA") or tempfile.gettempdir()
    if local_app.isascii():
        return None
    fallback = os.path.join(os.environ.get("SystemDrive", "C:") + os.sep, "ProgramData", "gpw_warp_cache")
    try:
        os.makedirs(fallback, exist_ok=True)
        if fallback.isascii():
            return fallback
    except OSError:
        pass
    return None


def apply(build=None, config=None, context=None) -> bool:
    """Install ASCII path wrappers for Warp's CUDA compiler/loader. Safe & idempotent."""
    global _applied
    if build is None and sys.platform != "win32":
        return False
    try:
        if build is None:
            if "warp" not in sys.modules:
                _after_import("warp", apply)
                return True
            import warp
            import warp._src.build as build
            import warp._src.context as context

            config = warp.config
        if not contract_holds(build):
            _marked.add("contract")
            return False
        tempfile.gettempdir()
        _wrap_build_cuda(build, config)
        _wrap_load_cuda(build, config)
        _utf8_source(context)
        _applied = True
        return True
    except Exception:
        _marked.add("contract")
        return False


def status() -> dict:
    return {"applied": bool(_applied), "marked": sorted(_marked)}
