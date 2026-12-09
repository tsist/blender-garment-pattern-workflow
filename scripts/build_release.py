"""Deterministic dual-flavor Blender Extension release packager (pure Python stdlib).

Builds:
  1. garment_pattern_workspace_r1-<ver>-win64-full.zip (Blender 5.2+ native extension with bundled warp_lang wheel)
  2. garment_pattern_workspace_r1-<ver>-lite.zip       (Blender 5.2+ native extension, source-only for external Python/Warp)
  3. blender-garment-pattern-skill-<ver>.zip           (optional agent skill bundle, if present)
  4. SHA256SUMS.txt                                    (SHA-256 checksums of all archives)
"""
from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

FIXED_ZIP_TIME = (2026, 12, 9, 0, 0, 0)
SKIP_DIRS = {"__pycache__", ".git", ".venv", "wheels"}
SKIP_SUFFIXES = {".pyc", ".pyo", ".blend1", ".blend2"}
PRIVACY_PATTERNS = (
    re.compile(r"[A-Za-z]:\\Users\\"),
    re.compile(r"/Users/[a-zA-Z0-9_.-]+/"),
    re.compile(r"/home/[a-zA-Z0-9_.-]+/"),
)


def _read_addon_version(addon_root: Path) -> str:
    init_py = (addon_root / "__init__.py").read_text(encoding="utf-8")
    m = re.search(r"VERSION\s*=\s*\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)", init_py)
    if not m:
        m = re.search(r"'version'\s*:\s*\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)", init_py)
    if not m:
        raise ValueError(f"Cannot parse version from {addon_root / '__init__.py'}")
    return ".".join(m.groups())


def _scan_privacy(path: Path, data: bytes) -> None:
    if path.suffix.lower() not in {".py", ".toml", ".md", ".txt", ".json"}:
        return
    text = data.decode("utf-8", errors="ignore")
    for pat in PRIVACY_PATTERNS:
        m = pat.search(text)
        if m:
            raise ValueError(f"Privacy scan failed in {path}: matched forbidden local pattern {m.group(0)!r}")


def _manifest_text(addon_root: Path, version: str, *, wheel_name: str | None = None) -> bytes:
    src = (addon_root / "blender_manifest.toml").read_text(encoding="utf-8")
    src = re.sub(r'(?m)^version\s*=\s*"[^"]+"', f'version = "{version}"', src, count=1)
    if wheel_name:
        block = f'\nplatforms = ["windows-x64"]\nwheels = [\n  "./wheels/{wheel_name}",\n]\n'
        marker = "tags ="
        idx = src.find(marker)
        if idx != -1:
            eol = src.find("\n", idx)
            src = src[: eol + 1] + block + src[eol + 1 :]
        else:
            src = src.rstrip() + "\n" + block
    return src.encode("utf-8")


def _write_dir_to_zip(
    zf: ZipFile,
    src_dir: Path,
    arc_root: str,
    *,
    compile_py: bool = False,
    skip_names: set[str] | None = None,
) -> None:
    skip_names = skip_names or set()
    for path in sorted(src_dir.rglob("*")):
        if not path.is_file():
            continue
        if any(part in SKIP_DIRS for part in path.parts) or path.suffix.lower() in SKIP_SUFFIXES:
            continue
        rel = path.relative_to(src_dir).as_posix()
        if rel in skip_names:
            continue
        data = path.read_bytes()
        _scan_privacy(path, data)
        if compile_py and path.suffix.lower() == ".py":
            compile(data, rel, "exec")
        arc = f"{arc_root}/{rel}" if arc_root else rel
        info = ZipInfo(arc, FIXED_ZIP_TIME)
        info.compress_type = ZIP_DEFLATED
        zf.writestr(info, data)


def _write_bytes_to_zip(zf: ZipFile, data: bytes, arc_name: str, *, compress_type: int = ZIP_DEFLATED) -> None:
    info = ZipInfo(arc_name, FIXED_ZIP_TIME)
    info.compress_type = compress_type
    zf.writestr(info, data)


def _write_file_to_zip(zf: ZipFile, src_file: Path, arc_name: str, *, compress_type: int = ZIP_DEFLATED) -> None:
    if not src_file.is_file():
        return
    data = src_file.read_bytes()
    _write_bytes_to_zip(zf, data, arc_name, compress_type=compress_type)


def build_release(
    repo_root: Path,
    out_dir: Path,
    *,
    warp_wheel: Path | None = None,
) -> dict[str, tuple[Path, str]]:
    addon_src = repo_root / "addon" / "garment_pattern_workspace_r1"
    skill_src = repo_root / "skills" / "blender-garment-pattern"
    license_f = repo_root / "LICENSE"
    notice_f = repo_root / "NOTICE.md"

    version = _read_addon_version(addon_src)
    out_dir.mkdir(parents=True, exist_ok=True)
    built: list[tuple[str, Path]] = []

    # 1. Lite Blender Extension (root-level blender_manifest.toml, no wheels)
    lite_zip = out_dir / f"garment_pattern_workspace_r1-{version}-lite.zip"
    with ZipFile(lite_zip, "w") as zf:
        _write_bytes_to_zip(zf, _manifest_text(addon_src, version, wheel_name=None), "blender_manifest.toml")
        _write_dir_to_zip(zf, addon_src, "", compile_py=True, skip_names={"blender_manifest.toml"})
        _write_file_to_zip(zf, license_f, "LICENSE")
        _write_file_to_zip(zf, notice_f, "NOTICE.md")
    built.append(("lite", lite_zip))

    # 2. Full Win64 Blender Extension (root-level blender_manifest.toml + bundled warp_lang wheel)
    if warp_wheel is not None:
        wheel_path = Path(warp_wheel).resolve(strict=True)
        if wheel_path.suffix.lower() != ".whl":
            raise ValueError(f"Expected a .whl file for --wheel, got {wheel_path}")
        full_zip = out_dir / f"garment_pattern_workspace_r1-{version}-win64-full.zip"
        with ZipFile(full_zip, "w") as zf:
            _write_bytes_to_zip(zf, _manifest_text(addon_src, version, wheel_name=wheel_path.name), "blender_manifest.toml")
            _write_dir_to_zip(zf, addon_src, "", compile_py=True, skip_names={"blender_manifest.toml"})
            _write_file_to_zip(zf, license_f, "LICENSE")
            _write_file_to_zip(zf, notice_f, "NOTICE.md")
            _write_file_to_zip(zf, wheel_path, f"wheels/{wheel_path.name}", compress_type=ZIP_STORED)
        built.append(("win64_full", full_zip))

    # 3. Optional Skill bundle
    if skill_src.is_dir():
        skill_zip = out_dir / f"blender-garment-pattern-skill-{version}.zip"
        with ZipFile(skill_zip, "w") as zf:
            _write_dir_to_zip(zf, skill_src, "skills/blender-garment-pattern", compile_py=False)
            _write_file_to_zip(zf, license_f, "LICENSE")
            _write_file_to_zip(zf, notice_f, "NOTICE.md")
        built.append(("skill", skill_zip))

    checksum_lines = []
    results: dict[str, tuple[Path, str]] = {}
    for key, p in built:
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
    parser.add_argument(
        "--wheel",
        type=Path,
        default=None,
        help="Optional path to warp_lang-*.whl to package into win64-full.zip.",
    )
    args = parser.parse_args()
    repo_root = Path(__file__).resolve().parent.parent
    res = build_release(repo_root, args.output.resolve(), warp_wheel=args.wheel)
    for key, (path, digest) in res.items():
        print(f"{key:12s} {digest}  {path}")


if __name__ == "__main__":
    main()
