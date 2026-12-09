"""Undo-boundary guard for garment_pattern_workspace_r1 operators.

Ensures that whenever a registered add-on operator returns control to Blender
(even after CANCELLED, an unhandled exception halfway through mutation, or
FINISHED without UNDO), Blender's undo stack records a clean step if any
datablock or pattern document was mutated. That guarantees Ctrl+Z never frees
a datablock still referenced by an object, collection, scene, or modifier.
"""
from __future__ import annotations

import bpy
from bpy.app.handlers import persistent

STEP = "服装打板：已保护回退点"
pushed = [0]        # Counter inspected by unit tests
_stack = []         # Outermost-first stack of (seq_at_start, fingerprint_at_start)
_modal = {}         # op.as_pointer() -> start tuple when operator went modal
_seq = [0]
_mark = [0, None]   # Last moment memory was known to equal a Blender undo step
_later = [False]    # True when an operator defers rollback to a timer


def _doc_fingerprints(data):
    """Lightweight fingerprint of each scene's pattern document string without full JSON parsing."""
    items = []
    for sc in data.scenes:
        raw = sc.get("gpw_pattern_document")
        if isinstance(raw, str):
            doc_sig = (len(raw), hash(raw))
        else:
            doc_sig = (0, 0)
        items.append((sc.session_uid, len(sc.objects), doc_sig))
    return tuple(items)


def fingerprint():
    """Cheap structural identity of Blender datablocks tracked across undo steps."""
    data = bpy.data
    return (
        tuple(
            (
                o.session_uid,
                o.data.session_uid if o.data is not None else 0,
                o.parent.session_uid if o.parent is not None else 0,
                len(o.modifiers),
                len(o.constraints),
                len(o.vertex_groups),
            )
            for o in data.objects
        ),
        tuple(m.session_uid for m in data.meshes),
        tuple((c.session_uid, len(c.objects), len(c.children)) for c in data.collections),
        tuple(g.session_uid for g in data.node_groups),
        tuple(mt.session_uid for mt in data.materials),
        _doc_fingerprints(data),
    )


def _note(now=None):
    _seq[0] += 1
    _mark[0] = _seq[0]
    _mark[1] = fingerprint() if now is None else now


def push(message: str = STEP):
    """Explicit undo push that also synchronizes the guard's baseline."""
    bpy.ops.ed.undo_push(message=message)
    try:
        _note()
    except ReferenceError:
        pass


def undone_later():
    """Signal that the current operator's changes will be undone asynchronously by a timer."""
    _later[0] = True


def _begin():
    try:
        _stack.append((_seq[0], fingerprint()) if not _stack else _stack[0])
    except ReferenceError:
        _stack.append(None)
    return _stack[0]


def _seal(start, result, cls):
    """Write a protective undo step whenever an operator mutated datablocks without Blender writing one."""
    if start is None or (result is not None and ("RUNNING_MODAL" in result or "PASS_THROUGH" in result)):
        return
    if _later[0]:
        _later[0] = False
        return
    try:
        now = fingerprint()
        bl_opts = getattr(cls, "bl_options", ())
        if result is not None and "FINISHED" in result and "UNDO" in bl_opts:
            _note(now)
            return
        baseline = _mark[1] if _mark[0] > start[0] else start[1]
        if now == baseline:
            return
        done = result is not None and "FINISHED" in result
        msg = getattr(cls, "bl_label", STEP) if done else STEP
        bpy.ops.ed.undo_push(message=msg)
        pushed[0] += 1
        _note(now)
    except (RuntimeError, ReferenceError):
        pass


def _wrap_execute(fn, cls):
    def execute(self, context):
        start, result = _begin(), None
        try:
            result = fn(self, context)
            if result is not None and "RUNNING_MODAL" in result and callable(getattr(cls, "modal", None)):
                _modal[self.as_pointer()] = start
            return result
        finally:
            if _stack:
                _stack.pop()
            if not _stack:
                _seal(start, result, cls)

    execute.__name__ = fn.__name__
    execute.__qualname__ = getattr(fn, "__qualname__", "execute")
    execute.__doc__ = fn.__doc__
    execute.__wrapped__ = fn
    execute._gpw_guard = True
    return execute


def _wrap_invoke(fn, cls):
    def invoke(self, context, event):
        start, result = _begin(), None
        try:
            result = fn(self, context, event)
            if result is not None and "RUNNING_MODAL" in result:
                _modal[self.as_pointer()] = start
            return result
        finally:
            if _stack:
                _stack.pop()
            if not _stack:
                _seal(start, result, cls)

    invoke.__name__ = fn.__name__
    invoke.__qualname__ = getattr(fn, "__qualname__", "invoke")
    invoke.__doc__ = fn.__doc__
    invoke.__wrapped__ = fn
    invoke._gpw_guard = True
    return invoke


def _wrap_modal(fn, cls):
    def modal(self, context, event):
        result = None
        try:
            result = fn(self, context, event)
            return result
        finally:
            if result is None or "CANCELLED" in result or "FINISHED" in result:
                _seal(_modal.pop(self.as_pointer(), None), result, cls)

    modal.__name__ = fn.__name__
    modal.__qualname__ = getattr(fn, "__qualname__", "modal")
    modal.__doc__ = fn.__doc__
    modal.__wrapped__ = fn
    modal._gpw_guard = True
    return modal


def install(modules) -> int:
    """Wrap execute/invoke/modal of every Operator subclass in `modules` before registration."""
    wrapped_count = 0
    for mod in modules:
        if mod is None or getattr(mod, "__name__", "") == __name__:
            continue
        for cls in list(vars(mod).values()):
            if not (isinstance(cls, type) and cls.__module__ == mod.__name__ and issubclass(cls, bpy.types.Operator)):
                continue
            touched = False
            for name, wrap in (("execute", _wrap_execute), ("invoke", _wrap_invoke), ("modal", _wrap_modal)):
                fn = getattr(cls, name, None)
                if fn is None or getattr(fn, "_gpw_guard", False):
                    continue
                setattr(cls, name, wrap(fn, cls))
                touched = True
            if touched:
                wrapped_count += 1
    return wrapped_count


_UNDO_OPS = ("ed.undo", "ed.redo", "ed.undo_history", "ed.undo_redo")
_NOT_KEYS = frozenset((
    "MOUSEMOVE", "INBETWEEN_MOUSEMOVE", "TIMER", "TIMER_REPORT",
    "LEFTMOUSE", "RIGHTMOUSE", "MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE",
    "ESC", "WINDOW_DEACTIVATE", "NONE",
))


def is_undo_event(context, event) -> bool:
    """Return True if this keypress triggers undo/redo according to the active keymap."""
    if event is None or getattr(event, "value", "") != "PRESS" or getattr(event, "type", "NONE") in _NOT_KEYS:
        return False
    found = False
    try:
        configs = context.window_manager.keyconfigs
        maps = [kc.keymaps.get("Screen") for kc in (configs.user, configs.active) if kc is not None]
    except (AttributeError, ReferenceError):
        maps = []
    for km in maps:
        if km is None:
            continue
        for item in km.keymap_items:
            if item.idname not in _UNDO_OPS or not item.active:
                continue
            found = True
            if item.type == event.type and (
                item.any
                or (
                    bool(item.ctrl) == bool(event.ctrl)
                    and bool(item.shift) == bool(event.shift)
                    and bool(item.alt) == bool(event.alt)
                    and bool(item.oskey) == bool(event.oskey)
                )
            ):
                return True
    if found:
        return False
    return event.type == "Z" and bool(event.ctrl or event.oskey) and not event.alt


@persistent
def _stepped(*_args):
    _stack.clear()
    _modal.clear()
    _later[0] = False
    try:
        _note()
    except ReferenceError:
        pass


def reset_counters():
    """Reset test counters and transient stacks cleanly."""
    pushed[0] = 0
    _stack.clear()
    _modal.clear()
    _later[0] = False


def register():
    for hlist in (bpy.app.handlers.load_post, bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
        if _stepped not in hlist:
            hlist.append(_stepped)


def unregister():
    for hlist in (bpy.app.handlers.load_post, bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
        if _stepped in hlist:
            hlist.remove(_stepped)
    _stack.clear()
    _modal.clear()
    _later[0] = False
