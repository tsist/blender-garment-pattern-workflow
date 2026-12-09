"""Unified operator refusal interception & 3D-viewport cursor toast notifications.

Every add-on Operator's `report` passes through here (installed before class
registration, mirroring `undo_guard`). Benefits:
- Every report is captured in `RING` (last 200 entries) so tests & diagnostics
  can inspect exact operator warnings/errors without scraping console stdout.
- Nested operator warnings/errors are relayed to the outermost operator so they
  reach Blender's status bar instead of silently vanishing.
- When an operator rejects an action (`CANCELLED`, exception, or un-finished)
  while answering user input in a 3D/2D garment viewport, its first-line Chinese
  warning is rendered right beside the cursor for 4.0 seconds (and dismissed on
  the next click or key press), controlled by preference `cursor_notes`.
"""
from __future__ import annotations

import collections
import time

import blf
import bpy
import gpu

SHOWN = frozenset(("ERROR", "WARNING", "ERROR_INVALID_INPUT", "ERROR_INVALID_CONTEXT", "ERROR_OUT_OF_MEMORY"))
NOTE_SECONDS = 4.0
RING = collections.deque(maxlen=200)
_NOT_INPUT = frozenset(("TIMER", "TIMER_REPORT", "NONE"))
_PRESSES = frozenset(("PRESS", "CLICK", "DOUBLE_CLICK"))

_stack = []      # [(op, answering_bool), ...] outermost first
_pending = {}    # id(outermost_op) -> [(kinds_list, text)]
_held = []       # RING entries awaiting their operator's return value
_pointer = {"area": None, "xy": None}

# Active floating cursor toast state
_toast = {"area": None, "xy": None, "text": "", "expires": 0.0, "is_error": False}
_draw_handle = None


def cursor_notes_on(context=None) -> bool:
    try:
        ctx = context or bpy.context
        addon = ctx.preferences.addons.get(__package__)
        prefs = getattr(addon, "preferences", None)
        return bool(getattr(prefs, "cursor_notes", True)) if prefs is not None else True
    except Exception:
        return True


def _view_window(context):
    area = getattr(context, "area", None)
    region = getattr(context, "region", None)
    if area is None or getattr(area, "type", None) != "VIEW_3D" or region is None or getattr(region, "type", None) != "WINDOW":
        return None
    return area


def track(context, event):
    """Record the latest pointer position inside a 3D viewport's main window region."""
    area = _view_window(context)
    if area is not None and event is not None and hasattr(event, "mouse_region_x"):
        _pointer["area"] = area.as_pointer()
        _pointer["xy"] = (float(event.mouse_region_x), float(event.mouse_region_y))


def _redraw_view3d():
    if bpy.app.background:
        return
    try:
        for win in bpy.context.window_manager.windows:
            for area in win.screen.areas:
                if area.type == "VIEW_3D":
                    area.tag_redraw()
    except Exception:
        pass


def dismiss_note(reason: str = ""):
    """Dismiss any active cursor toast immediately."""
    if _toast["text"]:
        _toast["text"] = ""
        _toast["area"] = None
        _toast["expires"] = 0.0
        _redraw_view3d()


def _expire_timer():
    if not _toast["text"]:
        return None
    rem = _toast["expires"] - time.monotonic()
    if rem <= 0.0:
        dismiss_note("timeout")
        return None
    return min(rem + 0.05, 0.5)


def show_notice(area, xy, text: str, duration: float = NOTE_SECONDS, *, is_error: bool = False):
    """Display a short cursor-anchored toast pill inside the given VIEW_3D area."""
    if not text:
        return False
    _toast["area"] = area.as_pointer() if hasattr(area, "as_pointer") else area
    _toast["xy"] = (float(xy[0]), float(xy[1]))
    _toast["text"] = str(text)
    _toast["expires"] = time.monotonic() + max(0.5, float(duration))
    _toast["is_error"] = bool(is_error)
    if not bpy.app.background:
        if not bpy.app.timers.is_registered(_expire_timer):
            bpy.app.timers.register(_expire_timer, first_interval=min(float(duration), 0.5))
        _redraw_view3d()
    return True


def _draw_cursor_toast():
    if not _toast["text"]:
        return
    if time.monotonic() >= _toast["expires"]:
        _toast["text"] = ""
        return
    ctx = bpy.context
    area = getattr(ctx, "area", None)
    region = getattr(ctx, "region", None)
    if area is None or region is None or region.type != "WINDOW":
        return
    if _toast["area"] is not None and area.as_pointer() != _toast["area"]:
        return
    from . import ui_chrome

    text = _toast["text"]
    font_size = 13
    blf.size(0, font_size)
    tw, th = blf.dimensions(0, text)
    pad_x, pad_y = 12.0, 7.0
    w = min(max(tw + 2.0 * pad_x, 96.0), max(region.width - 28.0, 120.0))
    h = max(th + 2.0 * pad_y, 28.0)

    px, py = _toast["xy"] or (region.width * 0.5, region.height * 0.5)
    left = min(max(px + 14.0, 12.0), max(12.0, region.width - w - 12.0))
    bottom = min(max(py + 16.0, 12.0), max(12.0, region.height - h - 12.0))

    bg = (0.36, 0.13, 0.12, 0.95) if _toast["is_error"] else (0.16, 0.14, 0.09, 0.95)
    border = (0.95, 0.42, 0.36, 0.95) if _toast["is_error"] else (0.94, 0.72, 0.30, 0.95)
    accent = (1.00, 0.48, 0.40, 1.00) if _toast["is_error"] else (1.00, 0.78, 0.32, 1.00)

    prev_blend = gpu.state.blend_get()
    gpu.state.blend_set("ALPHA")
    try:
        ui_chrome.draw_rounded_rect(left, bottom, w, h, bg, radius=6.0)
        ui_chrome.draw_rounded_border(left, bottom, w, h, border, radius=6.0, line_width=1.2)
        ui_chrome.draw_rounded_rect(left + 3.0, bottom + 5.0, 3.0, h - 10.0, accent, radius=1.5)
        ui_chrome.draw_text(
            text,
            left + pad_x + 2.0,
            bottom + (h - th) * 0.5 + 1.0,
            size=font_size,
            color=(0.98, 0.97, 0.95, 1.0),
            max_width=w - 2.0 * pad_x - 4.0,
        )
    finally:
        gpu.state.blend_set(prev_blend)


def _at_cursor(context, text: str, is_error: bool = False) -> bool:
    area = _view_window(context)
    if area is None or _pointer["xy"] is None or _pointer["area"] != area.as_pointer():
        return False
    if not cursor_notes_on(context):
        return False
    return show_notice(area, _pointer["xy"], text, NOTE_SECONDS, is_error=is_error)


def _first_line(text: str) -> str:
    lines = [s.strip() for s in str(text).strip().splitlines() if s.strip()]
    return lines[0] if lines else ""


def _report(self, kinds, message, rep):
    kinds_set = set(kinds)
    text = str(message)
    nested = bool(_stack) and _stack[0][0] is not self
    entry = dict(
        t=round(time.time(), 3),
        op=getattr(self, "bl_idname", type(self).__name__),
        kinds=sorted(kinds_set),
        text=text,
        nested=nested,
        cursor=False,
    )
    if kinds_set & SHOWN:
        if bool(_stack) and _stack[0][1]:
            entry.update(frame=id(self), decided=None)
            _held.append(entry)
        if nested:
            _pending.setdefault(id(_stack[0][0]), []).append((sorted(kinds_set), text))
    RING.append(entry)
    return rep(kinds_set, text)


def _relay(op):
    items = _pending.pop(id(op), ())
    seen = set()
    for kinds, text in items:
        if text in seen:
            continue
        seen.add(text)
        try:
            _BASE_GET(op, "report")(set(kinds), text)
            RING.append(
                dict(
                    t=round(time.time(), 3),
                    op=getattr(op, "bl_idname", type(op).__name__),
                    kinds=kinds,
                    text=text,
                    nested=False,
                    cursor=False,
                    relayed=True,
                )
            )
        except Exception:
            pass


def _decide(op, failed: bool):
    for e in _held:
        if e["frame"] == id(op) and e["decided"] is None:
            e["decided"] = "show" if failed else "quiet"


def _show_held(context):
    items = [e for e in _held if e["decided"] == "show"]
    _held.clear()
    if not items:
        return
    e = items[-1]
    is_err = any(k.startswith("ERROR") for k in e.get("kinds", ()))
    try:
        e["cursor"] = _at_cursor(context, _first_line(e["text"]), is_error=is_err)
    except Exception as exc:
        e["cursor_error"] = repr(exc)


def _answers(self, event) -> bool:
    if event is None:
        return True
    kind = getattr(event, "type", "NONE")
    if kind not in _NOT_INPUT:
        return True
    return kind == "TIMER" and getattr(type(self), "notice_answers_timer", False)


def _a_press(event) -> bool:
    return (
        event is not None
        and getattr(event, "value", "") in _PRESSES
        and getattr(event, "type", "NONE") not in _NOT_INPUT
        and getattr(event, "type", "") != "MOUSEMOVE"
    )


def _run(fn, self, context, event):
    answering = _answers(self, event)
    if event is not None and answering and getattr(event, "type", "") != "TIMER":
        track(context, event)
    if not _stack:
        _held.clear()
        if _a_press(event):
            dismiss_note("press")
    _stack.append((self, answering))
    failed = True
    try:
        r = fn(self, context) if event is None else fn(self, context, event)
        failed = not (isinstance(r, (set, frozenset)) and "FINISHED" in r)
        return r
    finally:
        _decide(self, failed)
        if _stack:
            _stack.pop()
        if not _stack:
            if answering:
                _show_held(bpy.context)
            _held.clear()
            _relay(self)


_BASE_GET = bpy.types.Operator.__getattribute__


def _getattribute(self, name):
    if name == "report":
        rep = _BASE_GET(self, "report")
        return lambda kinds, message: _report(self, kinds, message, rep)
    return _BASE_GET(self, name)


def _wrap(fn, name: str):
    if name == "execute":
        def run(self, context):
            return _run(fn, self, context, None)
    else:
        def run(self, context, event):
            return _run(fn, self, context, event)
    run.__name__ = fn.__name__
    run.__qualname__ = getattr(fn, "__qualname__", name)
    run.__doc__ = fn.__doc__
    run.__wrapped__ = fn
    run._gpw_notice = True
    return run


def install(modules) -> int:
    """Wrap Operator execute/invoke/modal and report lookup across `modules` before registration."""
    wrapped_count = 0
    for mod in modules:
        if mod is None or getattr(mod, "__name__", "") == __name__:
            continue
        for cls in list(vars(mod).values()):
            if not (isinstance(cls, type) and cls.__module__ == mod.__name__ and issubclass(cls, bpy.types.Operator)):
                continue
            touched = False
            for name in ("execute", "invoke", "modal"):
                fn = getattr(cls, name, None)
                if fn is not None and not getattr(fn, "_gpw_notice", False):
                    setattr(cls, name, _wrap(fn, name))
                    touched = True
            if "__getattribute__" not in vars(cls):
                cls.__getattribute__ = _getattribute
                touched = True
            if touched:
                wrapped_count += 1
    return wrapped_count


def since(t: float) -> list[dict]:
    """Return captured reports recorded at or after unix timestamp `t`."""
    return [e for e in RING if e["t"] >= round(float(t), 3) - 0.001]


def shown_since(t: float) -> bool:
    """Return True if any refusal at or after `t` was shown (or decided 'show') at the cursor."""
    return any(e.get("cursor") or e.get("decided") == "show" for e in since(t))


def register():
    global _draw_handle
    if not bpy.app.background and _draw_handle is None:
        _draw_handle = bpy.types.SpaceView3D.draw_handler_add(_draw_cursor_toast, (), "WINDOW", "POST_PIXEL")


def unregister():
    global _draw_handle
    dismiss_note("unregister")
    if bpy.app.timers.is_registered(_expire_timer):
        bpy.app.timers.unregister(_expire_timer)
    if _draw_handle is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_draw_handle, "WINDOW")
        _draw_handle = None
    _stack.clear()
    _pending.clear()
    _held.clear()
