# Blender Garment Pattern Workflow

An editable millimetre-accurate sewing pattern workbench add-on for Blender 5.3 (`garment_pattern_workspace_r1`) paired with its end-to-end AI agent skill (`blender-garment-pattern`). Covers 2D pattern drafting, bidirectional AAMA/ASTM DXF exchange, a 28-fabric dual-calibrated physics & 1:1 true-scale PBR weave library, Pure-Warp NeDO GPU live and staged draping, non-destructive graded render thickness, live slidable 3D metallic zippers, procedural 3D topstitching, and cold-reopen verified garment delivery.

**v0.30.0 · GPL-3.0-or-later · Blender 5.3.0 (Windows x64)**. The Blender add-on UI and companion skill are primarily written in Simplified Chinese. 中文说明见 [README.md](README.md).

## Download & Installation

Download pre-packaged archives from [Releases](https://github.com/tsist/blender-garment-pattern-workflow/releases/tag/v0.30.0) or build locally with `python scripts/build_release.py`:

| Archive | Purpose |
| --- | --- |
| `garment_pattern_workspace_r1-0.30.0.zip` | Installable Blender 5.3 add-on package (standalone, no `blenderctl` required) |
| `blender-garment-pattern-skill-0.30.0.zip` | Companion `blender-garment-pattern` skill and 3 full reference manuals |
| `SHA256SUMS.txt` | SHA-256 checksums for release archives |

1. **Add-on**: In Blender 5.3.0, open `Edit -> Preferences -> Add-ons -> Install from Disk`, select `garment_pattern_workspace_r1-0.30.0.zip`, and enable it. Do not install GitHub's auto-generated repository source ZIP directly.
2. **GPU Simulation Runtime**: Create a standalone Python virtual environment with NVIDIA Warp (`pip install warp-lang numpy`) and set its executable path either in Add-on Preferences (`newton_python`) or via the `G05R_NEDO_PYTHON` environment variable.
3. **Companion Skill**: Extract `blender-garment-pattern-skill-0.30.0.zip` and copy `skills/blender-garment-pattern` (including `references/`, `LICENSE`, and `NOTICE.md`) into your agent's skills directory (e.g., `~/.agents/skills/blender-garment-pattern`).

## Highlights (v0.30.0)

- **Bidirectional AAMA/ASTM DXF**: Lossless import verified on 3 external Style3D Pass 4 DXFs (65 pieces total, max contour error `< 0.04 mm`), plus curvature-adaptive compact DXF export (`-63.5%` to `-72.1%` smaller, with `SIZE:` metadata) and thick multi-material OBJ/FBX export.
- **28-Fabric Physical + 1:1 True-Scale PBR Library**: 25 solid-locked opaque weaves + 3 isolated sheer fabrics with single-call dye recoloring.
- **Non-Destructive Thickness & Live Material Inheritance**: Outward-normal unified `SOLIDIFY` with per-piece base thickness and smooth folded-edge hem/cuff/placket thickening; dual UVs (`UVMap` 1:1 metre + `UVMap_Packed01`), valid hardware/topstitch UVs, and automatic `hide_render=True` on authoring helpers.
- **Preflight Gate & Guided Inside-Out Staged Dressing**: Millisecond twisted-seam/oversize-lining preflight check, automated open-front temporary basting, core-lining freeze with border-piece skip, final `panel_layers` repulsion decay to `0.0`, deltoid-guided sleeve wrapping, one-click lining & pleat generators, and built-in smooth A-to-I studio pose transition.
- **Live Slidable 3D Metallic Zippers & Procedural 3D Topstitching**: Bottom-to-top Z-ordered zippers supporting `slider_ratio` (`0.0..1.0`) and `SINGLE` / `DOUBLE` / `COVER_402` 3D stitch meshes with animated motion shape keys.

## Verification & License

See [docs/VALIDATION.md](docs/VALIDATION.md) for the 12/12 automated regression suite, 3-garment benchmark audit, and known limitations. Source code, scripts, skill manuals, and documentation are licensed under **GPL-3.0-or-later** ([LICENSE](LICENSE)); bundled NeDO weights (`backends/weights/nedo_2026_12_05.pt`) remain under **Apache-2.0** (`NEDO_LICENSE_APACHE2.txt`). See [NOTICE.md](NOTICE.md) for full provenance and runtime dependency details.
