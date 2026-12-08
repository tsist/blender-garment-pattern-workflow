"""Deterministic release packager for blender-garment-pattern-workflow (pure Python stdlib)."""
from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

FIXED_ZIP_TIME = (2026, 12, 8, 0, 0, 0)
SKIP_DIRS = {"__pycache__", ".git", ".venv"}
SKIP_SUFFIXES = {".pyc", ".pyo", ".blend1", ".blend2"}


def _read_addon_version(addon_root: Path) -> str:
    init_py = (addon_root / "__init__.py").read_text(encoding="utf-8")
    m = re.search(r"'version'\s*:\s*\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)", init_py)
    if not m:
        raise ValueError(f"Cannot parse bl_info['version'] from {addon_root / '__init__.py'}")
    return ".".join(m.groups())


def _write_dir_to_zip(zf: ZipFile, src_dir: Path, arc_root: str, *, compile_py: bool = False) -> None:
    for path in sorted(src_dir.rglob("*")):
        if not path.is_file():
            continue
        if any(part in SKIP_DIRS for part in path.parts) or path.suffix.lower() in SKIP_SUFFIXES:
            continue
        data = path.read_bytes()
        if compile_py and path.suffix.lower() == ".py":
            compile(data, path.name, "exec")
        rel = path.relative_to(src_dir).as_posix()
        info = ZipInfo(f"{arc_root}/{rel}", FIXED_ZIP_TIME)
        info.compress_type = ZIP_DEFLATED
        zf.writestr(info, data)


def _write_file_to_zip(zf: ZipFile, src_file: Path, arc_name: str) -> None:
    info = ZipInfo(arc_name, FIXED_ZIP_TIME)
    info.compress_type = ZIP_DEFLATED
    zf.writestr(info, src_file.read_bytes())


def build_release(repo_root: Path, out_dir: Path) -> dict[str, tuple[Path, str]]:
    addon_src = repo_root / "addon" / "garment_pattern_workspace_r1"
    skill_src = repo_root / "skills" / "blender-garment-pattern"
    license_f = repo_root / "LICENSE"
    notice_f = repo_root / "NOTICE.md"

    version = _read_addon_version(addon_src)
    out_dir.mkdir(parents=True, exist_ok=True)

    addon_zip = out_dir / f"garment_pattern_workspace_r1-{version}.zip"
    with ZipFile(addon_zip, "w") as zf:
        _write_dir_to_zip(zf, addon_src, "garment_pattern_workspace_r1", compile_py=True)
        _write_file_to_zip(zf, license_f, "garment_pattern_workspace_r1/LICENSE")
        _write_file_to_zip(zf, notice_f, "garment_pattern_workspace_r1/NOTICE.md")

    skill_zip = out_dir / f"blender-garment-pattern-skill-{version}.zip"
    with ZipFile(skill_zip, "w") as zf:
        _write_dir_to_zip(zf, skill_src, "skills/blender-garment-pattern", compile_py=False)
        _write_file_to_zip(zf, license_f, "LICENSE")
        _write_file_to_zip(zf, notice_f, "NOTICE.md")

    checksum_lines = []
    results: dict[str, tuple[Path, str]] = {}
    for key, p in (("addon", addon_zip), ("skill", skill_zip)):
        digest = sha256(p.read_bytes()).hexdigest()
        checksum_lines.append(f"{digest}  {p.name}")
        results[key] = (p, digest)

    sums_path = out_dir / "SHA256SUMS.txt"
    sums_path.write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
    results["checksums"] = (sums_path, sha256(sums_path.read_bytes()).hexdigest())
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "dist",
        help="Destination directory for built release archives (default: ./dist).",
    )
    args = parser.parse_args()
    repo_root = Path(__file__).resolve().parent.parent
    res = build_release(repo_root, args.output.resolve())
    for key, (path, digest) in res.items():
        print(f"{key:10s} {digest}  {path}")


if __name__ == "__main__":
    main()
