"""Persistent warm batch solver daemon for Pure-Warp NeDO.

Keeps Python, Warp, CUDA context, and compiled kernel cache hot across successive
batch try-on / staged-dressing runs so repeated pattern edits pay near-zero cold-start
overhead (~0.1-0.4s vs 2.5-4s). Protocol: newline-delimited JSON on stdin/stdout.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import traceback

import compiler_paths as _compiler_paths

_compiler_paths.apply()
import warp as wp

from nedo_worker import run_batch_job


def main():
    wp.init()
    print("GPW_BATCH_READY", flush=True)
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            print("GPW_BATCH_RESP " + json.dumps({"ok": False, "error": f"Bad JSON: {exc}"}), flush=True)
            continue
        if req is None or req.get("cmd") == "quit":
            print("GPW_BATCH_RESP " + json.dumps({"ok": True, "quit": True}), flush=True)
            return
        job_id = req.get("job_id", "")
        log_path = Path(req["log"]) if req.get("log") else None
        try:
            diag = run_batch_job(
                input_path=Path(req["input"]),
                material_path=Path(req["material"]) if req.get("material") else None,
                output_path=Path(req["output"]),
                frames=int(req.get("frames", 73)),
                fps=float(req.get("fps", 24.0)),
                preset=str(req.get("preset", "fine")),
                motion_path=Path(req["motion"]) if req.get("motion") else None,
                settle_frames=int(req.get("settle_frames", 48)),
                assembly_seconds=float(req.get("assembly_seconds", 0.6)),
                sew_first=bool(req.get("sew_first", True)),
                sew_max_frames=int(req.get("sew_max_frames", 72)),
                max_total_frames=int(req.get("max_total_frames", 180)),
            )
            diag["resident_batch"] = True
            Path(req["output"]).with_suffix(".json").write_text(
                json.dumps(diag, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            if log_path is not None:
                log_path.write_text(json.dumps(diag, indent=2, ensure_ascii=False), encoding="utf-8")
            print("GPW_BATCH_RESP " + json.dumps({"ok": True, "job_id": job_id}), flush=True)
        except BaseException as exc:
            tb = traceback.format_exc()
            if log_path is not None:
                try:
                    log_path.write_text(tb, encoding="utf-8")
                except OSError:
                    pass
            print(
                "GPW_BATCH_RESP " + json.dumps({"ok": False, "job_id": job_id, "error": repr(exc)}),
                flush=True,
            )


if __name__ == "__main__":
    main()
