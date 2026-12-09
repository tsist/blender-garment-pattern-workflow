"""Built-in 1:1 true-scale procedural PBR weave & hardware shader library.

Implements the dual-channel "custom dye color + explicit weave normal/roughness"
architecture verified across Cycles and EEVEE Next, with strict separation
between opaque apparel fabrics (Alpha=1.0, Transmission=0.0 locked) and
explicitly tagged translucent/sheer fabrics.
"""
from __future__ import annotations

import math
from pathlib import Path

import bpy


def _srgb_to_linear(c: float) -> float:
    c = max(0.0, min(1.0, float(c)))
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _linear_to_srgb(c: float) -> float:
    c = max(0.0, min(1.0, float(c)))
    return 12.92 * c if c <= 0.0031308 else 1.055 * (c ** (1.0 / 2.4)) - 0.055


def hex_rgba(code: str) -> tuple[float, float, float, float]:
    h = str(code).strip().lstrip("#")
    if len(h) == 3:
        h = "".join(ch * 2 for ch in h)
    if len(h) != 6:
        raise ValueError(f"无效的十六进制颜色值：{code!r}，请使用 #RRGGBB 格式。")
    r = _srgb_to_linear(int(h[0:2], 16) / 255.0)
    g = _srgb_to_linear(int(h[2:4], 16) / 255.0)
    b = _srgb_to_linear(int(h[4:6], 16) / 255.0)
    return (r, g, b, 1.0)


def derive_weave_pair(base_hex: str, contrast: float = 0.16) -> tuple[str, str]:
    """Derive yarn-trough (darker) and yarn-crest (lighter) sRGB hex colors from one dye color."""
    h = str(base_hex).strip().lstrip("#")
    if len(h) == 3:
        h = "".join(ch * 2 for ch in h)
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    c = max(0.04, min(0.35, float(contrast)))
    lo = tuple(max(0, min(255, int(round(v * (1.0 - c * 0.55))))) for v in (r, g, b))
    hi = tuple(max(0, min(255, int(round(v + (255 - v) * (c * 0.65) + v * c * 0.25)))) for v in (r, g, b))
    return (f"#{lo[0]:02X}{lo[1]:02X}{lo[2]:02X}", f"#{hi[0]:02X}{hi[1]:02X}{hi[2]:02X}")


def _set_input(node, name: str, value):
    sock = node.inputs.get(name)
    if sock is not None:
        sock.default_value = value


def make_fabric_material(
    name: str,
    *,
    color_hex: str | None = None,
    color_a: str | None = None,
    color_b: str | None = None,
    pattern: str = "plain",
    scale_m: float = 0.0018,
    roughness: float = 0.84,
    specular: float = 0.14,
    sheen: float = 0.24,
    sheen_roughness: float = 0.52,
    metallic: float = 0.0,
    coat: float = 0.0,
    bump_strength: float = 0.24,
    bump_distance: float = 0.00048,
    translucent: bool = False,
    alpha: float = 1.0,
    normal_image_path: str | None = None,
    weave_contrast: float = 0.16,
) -> bpy.types.Material:
    """Create or rebuild a physically calibrated 1:1 UV PBR fabric shader.

    Opaque fabrics (`translucent=False`) strictly lock Alpha=1.0 and Transmission=0.0
    so skirts/trousers can never accidentally turn see-through.
    """
    if color_a is None or color_b is None:
        base = color_hex or color_a or color_b or "#7A828A"
        da, db = derive_weave_pair(base, contrast=weave_contrast)
        color_a = color_a or da
        color_b = color_b or db

    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (660, 0)

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (320, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    tex_coord.location = (-900, 0)

    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.location = (-680, 0)
    nt.links.new(tex_coord.outputs["UV"], mapping.inputs["Vector"])

    freq = max(0.5 / max(float(scale_m), 1e-4), 10.0)

    if pattern == "rib":
        wave = nt.nodes.new("ShaderNodeTexWave")
        wave.location = (-420, 160)
        wave.wave_type = "BANDS"
        wave.bands_direction = "X"
        wave.wave_profile = "SIN"
        wave.inputs["Scale"].default_value = freq * 0.5
        wave.inputs["Distortion"].default_value = 0.35
        wave.inputs["Detail"].default_value = 2.0
        nt.links.new(mapping.outputs["Vector"], wave.inputs["Vector"])

        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.location = (-420, -120)
        noise.inputs["Scale"].default_value = 950.0
        noise.inputs["Detail"].default_value = 6.0
        noise.inputs["Roughness"].default_value = 0.65
        nt.links.new(mapping.outputs["Vector"], noise.inputs["Vector"])

        mix_fac = nt.nodes.new("ShaderNodeMix")
        mix_fac.data_type = "FLOAT"
        mix_fac.location = (-160, 40)
        mix_fac.inputs["Factor"].default_value = 0.22
        nt.links.new(wave.outputs["Fac"], mix_fac.inputs["A"])
        nt.links.new(noise.outputs["Fac"], mix_fac.inputs["B"])
        height_out = mix_fac.outputs["Result"]

    elif pattern == "jersey":
        wx = nt.nodes.new("ShaderNodeTexWave")
        wx.location = (-420, 180)
        wx.wave_type = "BANDS"
        wx.bands_direction = "X"
        wx.wave_profile = "SIN"
        wx.inputs["Scale"].default_value = freq * 0.65
        wx.inputs["Distortion"].default_value = 0.55
        wx.inputs["Detail"].default_value = 2.5
        nt.links.new(mapping.outputs["Vector"], wx.inputs["Vector"])

        wy = nt.nodes.new("ShaderNodeTexWave")
        wy.location = (-420, -60)
        wy.wave_type = "BANDS"
        wy.bands_direction = "Y"
        wy.inputs["Scale"].default_value = freq * 0.8
        wy.inputs["Distortion"].default_value = 0.25
        nt.links.new(mapping.outputs["Vector"], wy.inputs["Vector"])

        mix_fac = nt.nodes.new("ShaderNodeMix")
        mix_fac.data_type = "FLOAT"
        mix_fac.location = (-160, 60)
        mix_fac.inputs["Factor"].default_value = 0.38
        nt.links.new(wx.outputs["Fac"], mix_fac.inputs["A"])
        nt.links.new(wy.outputs["Fac"], mix_fac.inputs["B"])
        height_out = mix_fac.outputs["Result"]

    elif pattern == "oxford":
        # Crisp basketweave oxford micro-check (2x2 warp/weft with slight tonal slub)
        wx = nt.nodes.new("ShaderNodeTexWave")
        wx.location = (-420, 220)
        wx.wave_type = "BANDS"
        wx.bands_direction = "X"
        wx.inputs["Scale"].default_value = freq * 0.55
        wx.inputs["Distortion"].default_value = 0.16
        nt.links.new(mapping.outputs["Vector"], wx.inputs["Vector"])

        wy = nt.nodes.new("ShaderNodeTexWave")
        wy.location = (-420, 20)
        wy.wave_type = "BANDS"
        wy.bands_direction = "Y"
        wy.inputs["Scale"].default_value = freq * 0.55
        wy.inputs["Distortion"].default_value = 0.16
        nt.links.new(mapping.outputs["Vector"], wy.inputs["Vector"])

        chk = nt.nodes.new("ShaderNodeTexChecker")
        chk.location = (-420, -180)
        chk.inputs["Scale"].default_value = freq * 1.1
        nt.links.new(mapping.outputs["Vector"], chk.inputs["Vector"])

        m1 = nt.nodes.new("ShaderNodeMix")
        m1.data_type = "FLOAT"
        m1.location = (-200, 120)
        m1.inputs["Factor"].default_value = 0.5
        nt.links.new(wx.outputs["Fac"], m1.inputs["A"])
        nt.links.new(wy.outputs["Fac"], m1.inputs["B"])

        m2 = nt.nodes.new("ShaderNodeMix")
        m2.data_type = "FLOAT"
        m2.location = (-40, 60)
        m2.inputs["Factor"].default_value = 0.28
        nt.links.new(m1.outputs["Result"], m2.inputs["A"])
        nt.links.new(chk.outputs["Fac"], m2.inputs["B"])
        height_out = m2.outputs["Result"]

    elif pattern in ("twill", "tweed"):
        mapping.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(45.0))
        wave = nt.nodes.new("ShaderNodeTexWave")
        wave.location = (-420, 160)
        wave.wave_type = "BANDS"
        wave.bands_direction = "X"
        wave.wave_profile = "SAW"
        wave.inputs["Scale"].default_value = freq * (0.42 if pattern == "tweed" else 0.5)
        wave.inputs["Distortion"].default_value = 0.85 if pattern == "tweed" else 0.25
        wave.inputs["Detail"].default_value = 3.5 if pattern == "tweed" else 1.5
        nt.links.new(mapping.outputs["Vector"], wave.inputs["Vector"])

        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.location = (-420, -120)
        noise.inputs["Scale"].default_value = 360.0 if pattern == "tweed" else 520.0
        noise.inputs["Detail"].default_value = 8.0 if pattern == "tweed" else 5.0
        noise.inputs["Roughness"].default_value = 0.72 if pattern == "tweed" else 0.55
        nt.links.new(tex_coord.outputs["UV"], noise.inputs["Vector"])

        mix_fac = nt.nodes.new("ShaderNodeMix")
        mix_fac.data_type = "FLOAT"
        mix_fac.location = (-160, 40)
        mix_fac.inputs["Factor"].default_value = 0.48 if pattern == "tweed" else 0.35
        nt.links.new(wave.outputs["Fac"], mix_fac.inputs["A"])
        nt.links.new(noise.outputs["Fac"], mix_fac.inputs["B"])
        height_out = mix_fac.outputs["Result"]

    elif pattern in ("plain", "canvas", "sheer"):
        wx = nt.nodes.new("ShaderNodeTexWave")
        wx.location = (-420, 200)
        wx.wave_type = "BANDS"
        wx.bands_direction = "X"
        wx.inputs["Scale"].default_value = freq * 0.5
        wx.inputs["Distortion"].default_value = 0.25 if pattern == "canvas" else 0.12
        nt.links.new(mapping.outputs["Vector"], wx.inputs["Vector"])

        wy = nt.nodes.new("ShaderNodeTexWave")
        wy.location = (-420, -20)
        wy.wave_type = "BANDS"
        wy.bands_direction = "Y"
        wy.inputs["Scale"].default_value = freq * 0.5
        wy.inputs["Distortion"].default_value = 0.25 if pattern == "canvas" else 0.12
        nt.links.new(mapping.outputs["Vector"], wy.inputs["Vector"])

        mix_fac = nt.nodes.new("ShaderNodeMix")
        mix_fac.data_type = "FLOAT"
        mix_fac.location = (-160, 80)
        mix_fac.inputs["Factor"].default_value = 0.5
        nt.links.new(wx.outputs["Fac"], mix_fac.inputs["A"])
        nt.links.new(wy.outputs["Fac"], mix_fac.inputs["B"])
        height_out = mix_fac.outputs["Result"]

    elif pattern == "linen":
        m1 = nt.nodes.new("ShaderNodeMapping")
        m1.location = (-560, 160)
        m1.inputs["Scale"].default_value = (1.0, 6.5, 1.0)
        nt.links.new(tex_coord.outputs["UV"], m1.inputs["Vector"])

        n1 = nt.nodes.new("ShaderNodeTexNoise")
        n1.location = (-360, 160)
        n1.inputs["Scale"].default_value = 260.0
        n1.inputs["Detail"].default_value = 5.0
        nt.links.new(m1.outputs["Vector"], n1.inputs["Vector"])

        m2 = nt.nodes.new("ShaderNodeMapping")
        m2.location = (-560, -100)
        m2.inputs["Scale"].default_value = (6.5, 1.0, 1.0)
        nt.links.new(tex_coord.outputs["UV"], m2.inputs["Vector"])

        n2 = nt.nodes.new("ShaderNodeTexNoise")
        n2.location = (-360, -100)
        n2.inputs["Scale"].default_value = 260.0
        n2.inputs["Detail"].default_value = 5.0
        nt.links.new(m2.outputs["Vector"], n2.inputs["Vector"])

        mix_fac = nt.nodes.new("ShaderNodeMix")
        mix_fac.data_type = "FLOAT"
        mix_fac.location = (-140, 40)
        mix_fac.inputs["Factor"].default_value = 0.5
        nt.links.new(n1.outputs["Fac"], mix_fac.inputs["A"])
        nt.links.new(n2.outputs["Fac"], mix_fac.inputs["B"])
        height_out = mix_fac.outputs["Result"]

    elif pattern == "leather":
        vor = nt.nodes.new("ShaderNodeTexVoronoi")
        vor.location = (-420, 120)
        vor.feature = "SMOOTH_F1"
        vor.inputs["Scale"].default_value = 420.0
        nt.links.new(mapping.outputs["Vector"], vor.inputs["Vector"])
        height_out = vor.outputs["Distance"]

    elif pattern == "suede":
        n1 = nt.nodes.new("ShaderNodeTexNoise")
        n1.location = (-420, 140)
        n1.inputs["Scale"].default_value = 1800.0
        n1.inputs["Detail"].default_value = 8.0
        n1.inputs["Roughness"].default_value = 0.78
        nt.links.new(mapping.outputs["Vector"], n1.inputs["Vector"])

        n2 = nt.nodes.new("ShaderNodeTexNoise")
        n2.location = (-420, -100)
        n2.inputs["Scale"].default_value = 35.0
        n2.inputs["Detail"].default_value = 3.0
        nt.links.new(mapping.outputs["Vector"], n2.inputs["Vector"])

        mix_fac = nt.nodes.new("ShaderNodeMix")
        mix_fac.data_type = "FLOAT"
        mix_fac.location = (-160, 40)
        mix_fac.inputs["Factor"].default_value = 0.35
        nt.links.new(n1.outputs["Fac"], mix_fac.inputs["A"])
        nt.links.new(n2.outputs["Fac"], mix_fac.inputs["B"])
        height_out = mix_fac.outputs["Result"]

    else:  # satin
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.location = (-420, 80)
        noise.inputs["Scale"].default_value = 1200.0
        noise.inputs["Detail"].default_value = 3.0
        nt.links.new(mapping.outputs["Vector"], noise.inputs["Vector"])
        height_out = noise.outputs["Fac"]

    mix_col = nt.nodes.new("ShaderNodeMix")
    mix_col.data_type = "RGBA"
    mix_col.location = (60, 180)
    mix_col.inputs["A"].default_value = hex_rgba(color_a)
    mix_col.inputs["B"].default_value = hex_rgba(color_b)
    nt.links.new(height_out, mix_col.inputs["Factor"])
    nt.links.new(mix_col.outputs["Result"], bsdf.inputs["Base Color"])

    map_r = nt.nodes.new("ShaderNodeMapRange")
    map_r.location = (60, -40)
    map_r.inputs["To Min"].default_value = max(0.08, float(roughness) - 0.05)
    map_r.inputs["To Max"].default_value = min(0.98, float(roughness) + 0.05)
    nt.links.new(height_out, map_r.inputs["Value"])
    nt.links.new(map_r.outputs["Result"], bsdf.inputs["Roughness"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (80, -240)
    bump.inputs["Strength"].default_value = float(bump_strength)
    bump.inputs["Distance"].default_value = float(bump_distance)
    nt.links.new(height_out, bump.inputs["Height"])

    # Optional external scanned normal map (strictly Non-Color, blended underneath procedural bump)
    if normal_image_path and Path(normal_image_path).is_file():
        img = bpy.data.images.load(str(Path(normal_image_path).resolve()), check_existing=True)
        try:
            img.colorspace_settings.name = "Non-Color"
        except Exception:
            pass
        tex_img = nt.nodes.new("ShaderNodeTexImage")
        tex_img.location = (-360, -340)
        tex_img.image = img
        nt.links.new(mapping.outputs["Vector"], tex_img.inputs["Vector"])
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.location = (-120, -340)
        nmap.inputs["Strength"].default_value = 0.7
        nt.links.new(tex_img.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bump.inputs["Normal"])

    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    _set_input(bsdf, "Metallic", float(metallic))
    _set_input(bsdf, "Specular IOR Level", float(specular))
    _set_input(bsdf, "Sheen Weight", float(sheen))
    _set_input(bsdf, "Sheen Roughness", float(sheen_roughness))
    _set_input(bsdf, "Coat Weight", float(coat))
    _set_input(bsdf, "Coat Roughness", 0.22)

    # Strict opaque vs translucent isolation (zero accidental see-through!)
    if translucent:
        eff_alpha = max(0.12, min(0.92, float(alpha)))
        _set_input(bsdf, "Alpha", eff_alpha)
        _set_input(bsdf, "Transmission Weight", max(0.0, 0.35 * (1.0 - eff_alpha)))
    else:
        _set_input(bsdf, "Alpha", 1.0)
        _set_input(bsdf, "Transmission Weight", 0.0)

    ca, cb = hex_rgba(color_a), hex_rgba(color_b)
    mid_rgba = (0.5 * (ca[0] + cb[0]), 0.5 * (ca[1] + cb[1]), 0.5 * (ca[2] + cb[2]), 1.0)
    # Keep BSDF Base Color & Roughness default values synchronized with the true dye color
    # so downstream OBJ/MTL/FBX exporters always emit accurate Kd/Pr instead of 0.8 gray (B-01).
    _set_input(bsdf, "Base Color", mid_rgba)
    _set_input(bsdf, "Roughness", float(roughness))
    mat.diffuse_color = mid_rgba
    mat.roughness = float(roughness)
    mat.metallic = float(metallic)
    mat["gpw_fabric_material"] = True
    mat["gpw_translucent"] = bool(translucent)
    mat["gpw_weave_pattern"] = str(pattern)
    mat["gpw_color_a"] = str(color_a)
    mat["gpw_color_b"] = str(color_b)
    if color_hex:
        mat["gpw_base_color_hex"] = str(color_hex)
    return mat


def update_fabric_color(mat: bpy.types.Material, color_hex: str, *, contrast: float = 0.16) -> bpy.types.Material:
    """Instantaneously re-dye an existing GPW PBR fabric material while preserving its weave normals."""
    if mat is None or not mat.use_nodes or mat.node_tree is None:
        raise ValueError("目标材质未启用节点树，无法快速换色。")
    ca_hex, cb_hex = derive_weave_pair(color_hex, contrast=contrast)
    ca, cb = hex_rgba(ca_hex), hex_rgba(cb_hex)
    mid_rgba = (0.5 * (ca[0] + cb[0]), 0.5 * (ca[1] + cb[1]), 0.5 * (ca[2] + cb[2]), 1.0)
    nt = mat.node_tree
    for node in nt.nodes:
        if node.type == "MIX" and getattr(node, "data_type", "") == "RGBA":
            if not node.inputs["A"].is_linked and not node.inputs["B"].is_linked:
                node.inputs["A"].default_value = ca
                node.inputs["B"].default_value = cb
                break
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = mid_rgba
    mat.diffuse_color = mid_rgba
    mat["gpw_color_a"] = ca_hex
    mat["gpw_color_b"] = cb_hex
    mat["gpw_base_color_hex"] = str(color_hex)
    return mat


def make_hardware_material(
    name: str,
    *,
    color_hex: str = "#6B5636",
    roughness: float = 0.36,
    metallic: float = 0.35,
    specular: float = 0.45,
    coat: float = 0.15,
) -> bpy.types.Material:
    """Create a Cycles/EEVEE Next balanced hardware shader (buttons, antique-brass zippers, snaps).

    Uses calibrated mid-metallic + roughness so metallic teeth never turn jet-black in Cycles
    while washing out bright silver in EEVEE Next.
    """
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    rgba = hex_rgba(color_hex)
    _set_input(bsdf, "Base Color", rgba)
    _set_input(bsdf, "Roughness", float(roughness))
    _set_input(bsdf, "Metallic", float(metallic))
    _set_input(bsdf, "Specular IOR Level", float(specular))
    _set_input(bsdf, "Coat Weight", float(coat))
    _set_input(bsdf, "Coat Roughness", 0.22)
    mat.diffuse_color = rgba
    mat.roughness = float(roughness)
    mat.metallic = float(metallic)
    return mat
