"""Unified headless Blender 5.3 unit test runner for garment_pattern_workspace_r1 v0.40.0.

Usage:
  blender --background --python-exit-code 1 --python tests/run_all.py -- [--addon-dir <dir>] [--report <path.json>]

When `--addon-dir` is omitted, imports `garment_pattern_workspace_r1` directly from the
installed Blender Extension (`bl_ext.user_default.garment_pattern_workspace_r1`).
"""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import sys
import time
import traceback

import bpy


MODULES = (
    "test_undo_and_notice",
    "test_collision_and_sew_first",
    "test_arrange_and_preflight",
    "test_measure_and_2d_tools",
    "test_export_and_backlog",
)


def _parse_args():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--addon-dir", type=Path, default=None, help="Optional dev addon parent dir (adds to sys.path).")
    parser.add_argument("--report", type=Path, default=None, help="Optional JSON report output path.")
    return parser.parse_args(argv)


def _ensure_addon_loaded(addon_dir: Path | None):
    if addon_dir is not None:
        p = str(addon_dir.resolve())
        if p not in sys.path:
            sys.path.insert(0, p)
        import garment_pattern_workspace_r1 as gpw
        if not hasattr(bpy.types.Scene, "gpw_ui"):
            gpw.register()
        return gpw

    # Native Blender Extension mode: ensure extension is enabled and alias is available
    for mod_name in ("bl_ext.user_default.garment_pattern_workspace_r1", "garment_pattern_workspace_r1"):
        try:
            gpw = importlib.import_module(mod_name)
            sys.modules.setdefault("garment_pattern_workspace_r1", gpw)
            if not hasattr(bpy.types.Scene, "gpw_ui"):
                gpw.register()
            return gpw
        except ModuleNotFoundError:
            continue
    raise RuntimeError("garment_pattern_workspace_r1 is not installed/enabled and --addon-dir was not provided.")


def main():
    args = _parse_args()
    tests_dir = Path(__file__).resolve().parent
    if str(tests_dir) not in sys.path:
        sys.path.insert(0, str(tests_dir))

    t_all = time.perf_counter()
    gpw = _ensure_addon_loaded(args.addon_dir)
    ver = getattr(gpw, "VERSION", None) or (getattr(gpw, "bl_info", None) or {}).get("version", (0, 40, 0))
    print(f"=== garment_pattern_workspace_r1 v{ver} Headless Test Suite ===")
    print(f"Module: {gpw.__file__}")

    report = {
        "version": list(ver),
        "module_file": str(gpw.__file__),
        "blender_version": list(bpy.app.version),
        "suites": {},
        "passed_cases": 0,
        "failed_suites": [],
    }

    for mod_name in MODULES:
        t0 = time.perf_counter()
        try:
            mod = importlib.import_module(mod_name)
            res = mod.run_tests()
            dt = round(time.perf_counter() - t0, 3)
            report["suites"][mod_name] = {"status": "PASS", "seconds": dt, "cases": res}
            report["passed_cases"] += len(res)
            print(f"[PASS] {mod_name} ({dt:.2f}s)")
            for k, v in res.items():
                print(f"       - {k}: {v}")
        except Exception as exc:
            dt = round(time.perf_counter() - t0, 3)
            tb = traceback.format_exc()
            report["suites"][mod_name] = {"status": "FAIL", "seconds": dt, "error": str(exc), "traceback": tb}
            report["failed_suites"].append(mod_name)
            print(f"[FAIL] {mod_name} ({dt:.2f}s): {exc}")
            print(tb)

    report["total_seconds"] = round(time.perf_counter() - t_all, 3)
    report["all_passed"] = len(report["failed_suites"]) == 0

    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Report written: {args.report}")

    print(
        f"=== Summary: {report['passed_cases']} cases passed, "
        f"{len(report['failed_suites'])} failed suites in {report['total_seconds']:.2f}s ==="
    )
    if not report["all_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
