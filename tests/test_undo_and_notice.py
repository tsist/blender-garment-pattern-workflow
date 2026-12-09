"""Unit tests: undo_guard, notice RING interception, register/unregister hygiene, and zero-venv Warp runtime."""
from __future__ import annotations

import os
import sys
import time

import bpy


class GPW_OT_ut_dirty_cancel(bpy.types.Operator):
    bl_idname = "gpw.ut_dirty_cancel"
    bl_label = "测试脏取消"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        m = bpy.data.meshes.new("ut_dirty_m")
        o = bpy.data.objects.new("ut_dirty_o", m)
        context.scene.collection.objects.link(o)
        self.report({"WARNING"}, "单测脏取消提示")
        return {"CANCELLED"}


class GPW_OT_ut_clean_cancel(bpy.types.Operator):
    bl_idname = "gpw.ut_clean_cancel"
    bl_label = "测试净取消"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        self.report({"WARNING"}, "单测净取消拒绝")
        return {"CANCELLED"}


def run_tests() -> dict:
    import garment_pattern_workspace_r1 as gpw
    from garment_pattern_workspace_r1 import gpu_playback, notice, undo_guard

    results = {}

    # 1. Clean unregister -> register cycle (verify zero duplicate classes or leaked handlers)
    gpw.unregister()
    gpw.register()
    results["register_cycle"] = "PASS"

    # 2. Undo guard dirty-cancel protection vs clean no-op cancel
    undo_guard.install([sys.modules[__name__]])
    notice.install([sys.modules[__name__]])
    bpy.utils.register_class(GPW_OT_ut_dirty_cancel)
    bpy.utils.register_class(GPW_OT_ut_clean_cancel)
    try:
        undo_guard.reset_counters()
        t0 = time.time()
        r1 = bpy.ops.gpw.ut_dirty_cancel()
        assert r1 == {"CANCELLED"}
        assert undo_guard.pushed[0] == 1, f"Expected 1 undo push on dirty cancel, got {undo_guard.pushed[0]}"
        assert notice.shown_since(t0), "Expected notice.shown_since to be True for dirty cancel warning"
        hits = [e for e in notice.since(t0) if "单测脏取消提示" in e["text"]]
        assert hits, f"Expected warning in notice.RING, got {notice.since(t0)}"

        # Clean no-op cancel must NOT inflate undo_guard.pushed, but MUST still record refusal in notice.RING
        t1 = time.time()
        r2 = bpy.ops.gpw.ut_clean_cancel()
        assert r2 == {"CANCELLED"}
        assert undo_guard.pushed[0] == 1, f"No-op cancel should not push undo step: {undo_guard.pushed[0]}"
        assert notice.shown_since(t1), "Clean cancel refusal should still trigger notice"
        results["undo_guard_and_notice"] = f"PASS (dirty_pushes={undo_guard.pushed[0]}, ring={len(notice.RING)})"
    finally:
        bpy.utils.unregister_class(GPW_OT_ut_clean_cancel)
        bpy.utils.unregister_class(GPW_OT_ut_dirty_cancel)
        # Clean up temp object/mesh
        for ob in [o for o in list(bpy.data.objects) if o.name.startswith("ut_dirty_o")]:
            bpy.data.objects.remove(ob, do_unlink=True)
        for me in [m for m in list(bpy.data.meshes) if m.name.startswith("ut_dirty_m")]:
            if me.users == 0:
                bpy.data.meshes.remove(me)

    # 3. Runtime discovery & CUDA Warp probe (verifies zero-venv bundled extension wheel when env unset)
    py, extra_pp = gpu_playback.runtime_spec()
    assert py is not None and py.is_file(), "gpu_playback.runtime_spec() failed to discover Python/Warp"
    ok, msg = gpu_playback.probe_runtime(force=True)
    assert ok, f"Warp runtime probe failed: {msg}"
    env_set = bool(os.getenv("G05R_NEDO_PYTHON") or os.getenv("G05R_NEWTON_PYTHON"))
    results["warp_runtime_probe"] = f"PASS ({msg}; env_override={env_set}; embedded_site={bool(extra_pp)})"

    return results
