# Blender Garment Pattern Workflow

An editable millimetre-accurate sewing pattern workbench native extension for Blender 5.3 (`garment_pattern_workspace_r1`) paired with its end-to-end AI agent skill (`blender-garment-pattern`). Covers 2D pattern drafting, 5 high-frequency 2D tailoring tools, ISO 8559-1 convex-hull tape measurement & post-try-on ease analysis, bidirectional AAMA/ASTM DXF exchange, a 28-fabric dual-calibrated physics & 1:1 true-scale PBR weave library, Pure-Warp NeDO GPU zero-gravity sewing and staged draping, 3-level garment diagnosis, non-destructive graded render thickness, satin-brass live slidable 3D metallic zippers, auto-shaded 3D topstitching, and zero-venv native extension installation.

**v0.40.0 · GPL-3.0-or-later · Blender 5.3.0 (Windows x64)**. The Blender extension UI and companion skill are primarily written in Simplified Chinese. 中文说明见 [README.md](README.md).

## Download & Installation

Download pre-packaged archives from [Releases](https://github.com/tsist/blender-garment-pattern-workflow/releases) or build locally with `python scripts/build_release.py` (pass `--wheel <warp_lang-*.whl>` to also build the self-contained Windows full extension):

| Archive | Purpose |
| --- | --- |
| `garment_pattern_workspace_r1-0.40.0-win64-full.zip` | **Recommended (Windows x64 zero-venv full extension)**: bundles `warp_lang` wheel for instant GPU draping inside Blender 5.3 with zero external Python setup |
| `garment_pattern_workspace_r1-0.40.0-lite.zip` | **Source-only lightweight extension**: for users bringing an external Python + NVIDIA Warp (1.17+) venv or custom Linux/macOS builds |
| `blender-garment-pattern-skill-0.40.0.zip` | Companion `blender-garment-pattern` skill and 3 full reference manuals |
| `SHA256SUMS.txt` | SHA-256 checksums for release archives |

1. **Blender 5.3 Native Extension**: Remove any legacy `v0.30.0` folder from `scripts/addons/garment_pattern_workspace_r1` first. In Blender 5.3.0, open `Edit -> Preferences -> Get Extensions -> Install from Disk` (or run `blender --background --command extension install-file -r user_default -e garment_pattern_workspace_r1-0.40.0-win64-full.zip`).
2. **GPU Simulation Runtime**: `win64-full.zip` automatically discovers its bundled Warp site-packages without setting `G05R_NEDO_PYTHON`. For `lite.zip`, install `warp-lang` and `numpy` in a standalone Python 3.11–3.13 venv and point Extension Preferences (`newton_python`) or `G05R_NEDO_PYTHON` to that executable.
3. **Companion Skill**: Extract `blender-garment-pattern-skill-0.40.0.zip` and copy `skills/blender-garment-pattern` (including `references/`, `LICENSE`, and `NOTICE.md`) into your agent's skills directory.

## Highlights (v0.40.0)

- **Pure-Warp NeDO Solver Upgrades**: Zero-gravity `sew_first` (`PieceSewing`) & single-piece refit auto-freeze (`GarmentHold`), vectorized CSR collision exclusion with Union-Find transitive stitch groups & symmetric EE filtering, C1 Baraff-Witkin compression softening & KES bending hysteresis, current-drape rest-angle lock for Strengthen, alternating seam-clamp / skin-pushout projection in static `fine` mode, persistent batch daemon, and non-ASCII Windows path isolation (6 mm 21,455-vertex knit top solves from scratch in 19.01 s with 0 body penetration and 1.44 mm max seam gap).
- **5 High-Frequency 2D Tailoring Tools & ISO 8559-1 Measurement**: Dart close & true, cross-seam corner blending (with same-handed reflection guard), slash & spread, one-click patch pocket clone with auto-seams, contour offset preserving internal lines; convex-hull tape vs surface measurement across 16 ISO landmarks with automatic post-try-on ease computation and 2D silhouette overlay.
- **Smart Arrangement, Preflight & 3-Level Diagnosis**: Dart self-seam guard (`B-05`), A-pose hanging-arm exclusion (`B-06`), non-physical snap-to-seam & push-outside tools, red/yellow/gray 3-level diagnosis with stretch heatmap & face orientation, `Ctrl+Alt` pull-through & `Ctrl+Shift` length-preserving untangle brushes, and Chinese cuff + knit negative-ease preflight exemptions (`B-07`).
- **UX Polish & Clean Commercial Exports**: Global undo safety guard (`undo_guard.py`), cursor-anchored viewport toast notices (`notice.py`), explicit 4-state garment lifecycle indicator, accurate linear dye `Kd` in exported `.mtl` (`B-01`), zero `.001` review naming suffixes across static & motion scenes (`B-02`), calibrated satin antique-brass zipper shader (`B-03`), and 0.28 mm auto-darkened matte 3D topstitching (`B-04`).
- **Built-In Headless Test Matrix (`tests/`)**: 22 automated tests across 5 suites runnable in under 5 seconds via `blender --background --python tests/run_all.py`.

## Verification & License

See [docs/VALIDATION.md](docs/VALIDATION.md) for the zero-venv 22/22 unit test matrix, 6 mm 3-way benchmark, 13/13 commercial regression suite, dual-engine Cycles/EEVEE Next parity checks, and known limitations. Source code, tests, scripts, skill manuals, and documentation are licensed under **GPL-3.0-or-later** ([LICENSE](LICENSE)); bundled NeDO weights (`backends/weights/nedo_2026_12_05.pt`) and the optional bundled `warp-lang` wheel in `win64-full` remain under **Apache-2.0**. See [NOTICE.md](NOTICE.md) for full details.
