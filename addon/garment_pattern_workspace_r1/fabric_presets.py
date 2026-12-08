"""Built-in 24-fabric physical + 1:1 true-scale PBR weave presets calibrated for Pure-Warp NeDO.

Every preset carries BOTH physical simulation properties (areal density, warp/weft
stretch, shear ease, warp/weft bend) AND matched PBR weave appearance parameters
with strict separation between opaque fabrics (`translucent=False`) and sheer
fabrics (`translucent=True`).
"""
from __future__ import annotations

from . import api, fabric_materials, piece_mesh


PRESETS = (
    # --- Original 6 backwards-compatible core IDs (upgraded with PBR weave specs!) ---
    {
        "id": "preset_rib_knit_210",
        "name": "罗纹针织 · 210 g/m²",
        "category": "针织",
        "summary": "合体针织上衣、打底衫、罗纹领口与袖口；纬向弹力明显、柔软贴身",
        "areal_density_g_m2": 210.0,
        "warp_stretch": 1.25, "weft_stretch": 3.80, "shear_ease": 1.60,
        "warp_bend": 1.50, "weft_bend": 1.70, "rest_shape": "PAPER",
        "thickness_mm": 0.90, "translucent": False,
        "pbr": dict(pattern="rib", default_hex="#3E444D", scale_m=0.0022, roughness=0.86, specular=0.12, sheen=0.32, bump_strength=0.30),
    },
    {
        "id": "preset_cotton_poplin_125",
        "name": "棉府绸 · 125 g/m²",
        "category": "梭织衬衫",
        "summary": "日常长袖衬衫、领座与克夫；轻薄挺括、低弹、折痕干脆",
        "areal_density_g_m2": 125.0,
        "warp_stretch": 0.55, "weft_stretch": 0.70, "shear_ease": 0.95,
        "warp_bend": 0.90, "weft_bend": 1.05, "rest_shape": "PAPER",
        "thickness_mm": 0.55, "translucent": False,
        "pbr": dict(pattern="plain", default_hex="#D9E2EC", scale_m=0.0012, roughness=0.82, specular=0.14, sheen=0.18, bump_strength=0.18),
    },
    {
        "id": "preset_wool_suiting_260",
        "name": "精纺西裤羊毛 · 260 g/m²",
        "category": "正装毛纺",
        "summary": "平前西裤、半裙与正装外套；垂坠感强、保形稳定、适合烫压裤线",
        "areal_density_g_m2": 260.0,
        "warp_stretch": 0.65, "weft_stretch": 0.85, "shear_ease": 1.10,
        "warp_bend": 0.80, "weft_bend": 0.95, "rest_shape": "PAPER",
        "thickness_mm": 1.00, "translucent": False,
        "pbr": dict(pattern="twill", default_hex="#252C3B", scale_m=0.0014, roughness=0.84, specular=0.14, sheen=0.22, bump_strength=0.22),
    },
    {
        "id": "preset_jacket_canvas_310",
        "name": "夹克厚帆布 · 310 g/m²",
        "category": "外衣表布",
        "summary": "短夹克、风衣与挺括外搭表布；克重高、骨感强、撑起肩袖廓形",
        "areal_density_g_m2": 310.0,
        "warp_stretch": 0.40, "weft_stretch": 0.50, "shear_ease": 0.70,
        "warp_bend": 0.45, "weft_bend": 0.55, "rest_shape": "PAPER",
        "thickness_mm": 1.25, "translucent": False,
        "pbr": dict(pattern="canvas", default_hex="#2C361C", scale_m=0.0016, roughness=0.89, specular=0.10, sheen=0.20, bump_strength=0.38),
    },
    {
        "id": "preset_satin_lining_85",
        "name": "滑爽缎面里布 · 85 g/m²",
        "category": "内里袋布",
        "summary": "外套内里、夹克里袖与口袋布；极轻极软、顺滑随体不顶表布",
        "areal_density_g_m2": 85.0,
        "warp_stretch": 0.75, "weft_stretch": 0.85, "shear_ease": 1.35,
        "warp_bend": 2.20, "weft_bend": 2.40, "rest_shape": "PAPER",
        "thickness_mm": 0.35, "translucent": False,
        "pbr": dict(pattern="satin", default_hex="#B24E1E", scale_m=0.0010, roughness=0.34, specular=0.45, sheen=0.25, coat=0.12, bump_strength=0.06),
    },
    {
        "id": "preset_character_twill_240",
        "name": "角色垂坠斜纹 · 240 g/m²",
        "category": "角色多层",
        "summary": "多层长摆角色装、刀褶与偏襟外衣；兼顾折褶立体度与自然垂坠",
        "areal_density_g_m2": 240.0,
        "warp_stretch": 0.60, "weft_stretch": 0.75, "shear_ease": 1.05,
        "warp_bend": 0.75, "weft_bend": 0.90, "rest_shape": "PAPER",
        "thickness_mm": 0.95, "translucent": False,
        "pbr": dict(pattern="twill", default_hex="#233C42", scale_m=0.0017, roughness=0.90, specular=0.10, sheen=0.26, bump_strength=0.36),
    },
    # --- 18 Expanded Commercial Dual-Calibrated Presets (Opaque) ---
    {
        "id": "preset_cotton_poplin_40s",
        "name": "40支全棉府绸 · 130 g/m²",
        "category": "梭织衬衫",
        "summary": "标准商务休闲衬衫面料；平纹细密、手感清脆",
        "areal_density_g_m2": 130.0,
        "warp_stretch": 0.50, "weft_stretch": 0.65, "shear_ease": 0.90,
        "warp_bend": 0.85, "weft_bend": 1.00, "rest_shape": "PAPER",
        "thickness_mm": 0.56, "translucent": False,
        "pbr": dict(pattern="plain", default_hex="#E4E9F0", scale_m=0.0012, roughness=0.81, specular=0.15, sheen=0.16, bump_strength=0.20),
    },
    {
        "id": "preset_cotton_poplin_60s",
        "name": "60支高密府绸 · 110 g/m²",
        "category": "梭织衬衫",
        "summary": "正装细支高密衬衫布；光泽细腻、垂顺轻盈",
        "areal_density_g_m2": 110.0,
        "warp_stretch": 0.55, "weft_stretch": 0.70, "shear_ease": 1.05,
        "warp_bend": 1.05, "weft_bend": 1.20, "rest_shape": "PAPER",
        "thickness_mm": 0.48, "translucent": False,
        "pbr": dict(pattern="plain", default_hex="#F0F2F5", scale_m=0.0009, roughness=0.76, specular=0.18, sheen=0.20, bump_strength=0.14),
    },
    {
        "id": "preset_cotton_oxford_155",
        "name": "牛津纺衬衫布 · 155 g/m²",
        "category": "梭织衬衫",
        "summary": "美式休闲牛津纺；双经单纬小方格肌理明显、领型挺括",
        "areal_density_g_m2": 155.0,
        "warp_stretch": 0.48, "weft_stretch": 0.62, "shear_ease": 0.85,
        "warp_bend": 0.72, "weft_bend": 0.86, "rest_shape": "PAPER",
        "thickness_mm": 0.68, "translucent": False,
        "pbr": dict(pattern="oxford", default_hex="#CBD9E8", scale_m=0.0015, roughness=0.86, specular=0.12, sheen=0.22, bump_strength=0.30, weave_contrast=0.20),
    },
    {
        "id": "preset_cotton_twill_240",
        "name": "卡其棉斜纹 · 240 g/m²",
        "category": "梭织裤裙",
        "summary": "工装裤、休闲百褶裙与夹克；斜纹纹路清晰、耐磨保形",
        "areal_density_g_m2": 240.0,
        "warp_stretch": 0.48, "weft_stretch": 0.60, "shear_ease": 0.85,
        "warp_bend": 0.62, "weft_bend": 0.75, "rest_shape": "PAPER",
        "thickness_mm": 0.96, "translucent": False,
        "pbr": dict(pattern="twill", default_hex="#9C451C", scale_m=0.0014, roughness=0.82, specular=0.15, sheen=0.22, bump_strength=0.28),
    },
    {
        "id": "preset_cotton_denim_380",
        "name": "12盎司重磅丹宁 · 380 g/m²",
        "category": "外衣表布",
        "summary": "牛仔夹克与直筒牛仔裤；粗犷斜纹、骨感极强",
        "areal_density_g_m2": 380.0,
        "warp_stretch": 0.35, "weft_stretch": 0.45, "shear_ease": 0.60,
        "warp_bend": 0.38, "weft_bend": 0.48, "rest_shape": "PAPER",
        "thickness_mm": 1.40, "translucent": False,
        "pbr": dict(pattern="twill", default_hex="#263B59", scale_m=0.0020, roughness=0.88, specular=0.11, sheen=0.24, bump_strength=0.42, weave_contrast=0.24),
    },
    {
        "id": "preset_jersey_knit_180",
        "name": "精梳棉平纹针织 · 180 g/m²",
        "category": "针织",
        "summary": "日常圆领 T 恤与内搭针织衫；轻弹舒适、悬垂柔和",
        "areal_density_g_m2": 180.0,
        "warp_stretch": 1.60, "weft_stretch": 2.80, "shear_ease": 1.75,
        "warp_bend": 1.85, "weft_bend": 2.05, "rest_shape": "PAPER",
        "thickness_mm": 0.72, "translucent": False,
        "pbr": dict(pattern="jersey", default_hex="#E6E4DF", scale_m=0.0013, roughness=0.88, specular=0.10, sheen=0.30, bump_strength=0.22),
    },
    {
        "id": "preset_rib_2x2_260",
        "name": "2x2重磅罗纹 · 260 g/m²",
        "category": "针织",
        "summary": "卫衣与夹克罗纹领口/袖口/下摆；回弹紧实、坑条立体",
        "areal_density_g_m2": 260.0,
        "warp_stretch": 1.10, "weft_stretch": 4.20, "shear_ease": 1.50,
        "warp_bend": 1.20, "weft_bend": 1.45, "rest_shape": "PAPER",
        "thickness_mm": 1.15, "translucent": False,
        "pbr": dict(pattern="rib", default_hex="#2F3824", scale_m=0.0028, roughness=0.89, specular=0.10, sheen=0.34, bump_strength=0.40),
    },
    {
        "id": "preset_french_terry_320",
        "name": "毛圈卫衣布 · 320 g/m²",
        "category": "针织",
        "summary": "宽松连帽卫衣与运动裤；厚实有垂坠廓形",
        "areal_density_g_m2": 320.0,
        "warp_stretch": 1.15, "weft_stretch": 2.10, "shear_ease": 1.40,
        "warp_bend": 0.95, "weft_bend": 1.10, "rest_shape": "PAPER",
        "thickness_mm": 1.35, "translucent": False,
        "pbr": dict(pattern="jersey", default_hex="#5A616A", scale_m=0.0018, roughness=0.90, specular=0.09, sheen=0.35, bump_strength=0.28),
    },
    {
        "id": "preset_merino_knit_220",
        "name": "美利奴细针织 · 220 g/m²",
        "category": "针织",
        "summary": "高领毛衣与贴身羊绒针织；细糯绒感、垂顺贴体",
        "areal_density_g_m2": 220.0,
        "warp_stretch": 1.45, "weft_stretch": 3.20, "shear_ease": 1.65,
        "warp_bend": 1.60, "weft_bend": 1.80, "rest_shape": "PAPER",
        "thickness_mm": 0.92, "translucent": False,
        "pbr": dict(pattern="jersey", default_hex="#7A6B5C", scale_m=0.0016, roughness=0.87, specular=0.11, sheen=0.40, bump_strength=0.26),
    },
    {
        "id": "preset_worsted_flannel_280",
        "name": "精纺法兰绒 · 280 g/m²",
        "category": "正装毛纺",
        "summary": "秋冬西装与长裤；表面微起绒、哑光温润",
        "areal_density_g_m2": 280.0,
        "warp_stretch": 0.60, "weft_stretch": 0.80, "shear_ease": 1.05,
        "warp_bend": 0.72, "weft_bend": 0.85, "rest_shape": "PAPER",
        "thickness_mm": 1.10, "translucent": False,
        "pbr": dict(pattern="twill", default_hex="#464A52", scale_m=0.0015, roughness=0.91, specular=0.09, sheen=0.36, bump_strength=0.28),
    },
    {
        "id": "preset_tweed_360",
        "name": "粗花呢外套 · 360 g/m²",
        "category": "正装毛纺",
        "summary": "粗纺人字呢/花呢大衣与小香风外套；颗粒织理强烈",
        "areal_density_g_m2": 360.0,
        "warp_stretch": 0.45, "weft_stretch": 0.60, "shear_ease": 0.80,
        "warp_bend": 0.50, "weft_bend": 0.60, "rest_shape": "PAPER",
        "thickness_mm": 1.45, "translucent": False,
        "pbr": dict(pattern="tweed", default_hex="#5A5248", scale_m=0.0024, roughness=0.92, specular=0.08, sheen=0.34, bump_strength=0.45, weave_contrast=0.26),
    },
    {
        "id": "preset_melton_coat_480",
        "name": "麦尔登大衣呢 · 480 g/m²",
        "category": "正装毛纺",
        "summary": "重磅冬季大衣与海军呢外套；厚实立挺、折痕圆润",
        "areal_density_g_m2": 480.0,
        "warp_stretch": 0.35, "weft_stretch": 0.45, "shear_ease": 0.65,
        "warp_bend": 0.32, "weft_bend": 0.40, "rest_shape": "PAPER",
        "thickness_mm": 1.80, "translucent": False,
        "pbr": dict(pattern="suede", default_hex="#1E2430", scale_m=0.0018, roughness=0.93, specular=0.08, sheen=0.38, bump_strength=0.25),
    },
    {
        "id": "preset_slub_linen_180",
        "name": "粗纺竹节亚麻 · 180 g/m²",
        "category": "麻丝自然",
        "summary": "角色内搭长衫、夏季衬衫与阔腿裤；自然竹节肌理与干爽折皱",
        "areal_density_g_m2": 180.0,
        "warp_stretch": 0.45, "weft_stretch": 0.55, "shear_ease": 0.88,
        "warp_bend": 0.78, "weft_bend": 0.90, "rest_shape": "PAPER",
        "thickness_mm": 0.75, "translucent": False,
        "pbr": dict(pattern="linen", default_hex="#C4B094", scale_m=0.0015, roughness=0.88, specular=0.12, sheen=0.18, bump_strength=0.28),
    },
    {
        "id": "preset_silk_charmeuse_80",
        "name": "真丝素绉缎 · 80 g/m²",
        "category": "麻丝自然",
        "summary": "垂坠礼服、丝绸衬衫与高档里衬；流动丝光与柔顺小褶",
        "areal_density_g_m2": 80.0,
        "warp_stretch": 0.70, "weft_stretch": 0.90, "shear_ease": 1.45,
        "warp_bend": 2.40, "weft_bend": 2.60, "rest_shape": "PAPER",
        "thickness_mm": 0.40, "translucent": False,
        "pbr": dict(pattern="satin", default_hex="#D6C2AE", scale_m=0.0009, roughness=0.30, specular=0.48, sheen=0.28, coat=0.15, bump_strength=0.05),
    },
    {
        "id": "preset_poly_taffeta_75",
        "name": "涤塔夫滑爽里布 · 75 g/m²",
        "category": "内里袋布",
        "summary": "羽绒/冲锋衣与风衣薄里布；轻薄干爽、低摩擦",
        "areal_density_g_m2": 75.0,
        "warp_stretch": 0.60, "weft_stretch": 0.70, "shear_ease": 1.15,
        "warp_bend": 1.90, "weft_bend": 2.10, "rest_shape": "PAPER",
        "thickness_mm": 0.30, "translucent": False,
        "pbr": dict(pattern="plain", default_hex="#464D58", scale_m=0.0009, roughness=0.44, specular=0.35, sheen=0.15, bump_strength=0.08),
    },
    {
        "id": "preset_gabardine_270",
        "name": "华达呢风衣布 · 270 g/m²",
        "category": "外衣表布",
        "summary": "经典双排扣风衣与工装外套；急斜纹细密、防风挺括",
        "areal_density_g_m2": 270.0,
        "warp_stretch": 0.45, "weft_stretch": 0.58, "shear_ease": 0.80,
        "warp_bend": 0.56, "weft_bend": 0.68, "rest_shape": "PAPER",
        "thickness_mm": 1.05, "translucent": False,
        "pbr": dict(pattern="twill", default_hex="#A99677", scale_m=0.0012, roughness=0.72, specular=0.20, sheen=0.20, bump_strength=0.22),
    },
    {
        "id": "preset_matte_nylon_140",
        "name": "哑光机能尼龙 · 140 g/m²",
        "category": "机能皮革",
        "summary": "机能夹克、风壳与户外长裤；轻挺微皱、低反光",
        "areal_density_g_m2": 140.0,
        "warp_stretch": 0.52, "weft_stretch": 0.65, "shear_ease": 0.95,
        "warp_bend": 0.88, "weft_bend": 1.00, "rest_shape": "PAPER",
        "thickness_mm": 0.58, "translucent": False,
        "pbr": dict(pattern="plain", default_hex="#2D333B", scale_m=0.0010, roughness=0.62, specular=0.26, sheen=0.12, bump_strength=0.12),
    },
    {
        "id": "preset_pebble_leather_650",
        "name": "粒面头层牛皮 · 650 g/m²",
        "category": "机能皮革",
        "summary": "皮衣、领袢、皮搭扣与腰带；粒面清晰、厚实有清漆微光",
        "areal_density_g_m2": 650.0,
        "warp_stretch": 0.30, "weft_stretch": 0.38, "shear_ease": 0.50,
        "warp_bend": 0.28, "weft_bend": 0.34, "rest_shape": "PAPER",
        "thickness_mm": 1.55, "translucent": False,
        "pbr": dict(pattern="leather", default_hex="#682E16", scale_m=0.0020, roughness=0.46, specular=0.34, sheen=0.08, coat=0.14, bump_strength=0.30),
    },
    {
        "id": "preset_suede_380",
        "name": "磨砂绒面麂皮 · 380 g/m²",
        "category": "机能皮革",
        "summary": "复古麂皮短夹克与配饰；柔软哑光绒感、强边缘绒毛高光",
        "areal_density_g_m2": 380.0,
        "warp_stretch": 0.55, "weft_stretch": 0.70, "shear_ease": 0.85,
        "warp_bend": 0.52, "weft_bend": 0.62, "rest_shape": "PAPER",
        "thickness_mm": 1.35, "translucent": False,
        "pbr": dict(pattern="suede", default_hex="#8A5C3B", scale_m=0.0018, roughness=0.92, specular=0.08, sheen=0.55, sheen_roughness=0.45, bump_strength=0.24),
    },
    # --- 3 Strictly Partitioned Translucent / Sheer Fabrics ---
    {
        "id": "preset_silk_chiffon_35",
        "name": "真丝雪纺（透光）· 35 g/m²",
        "category": "轻薄透光",
        "summary": "飘逸薄纱层、头纱与雪纺衬衣；明确启用半透明通道",
        "areal_density_g_m2": 35.0,
        "warp_stretch": 0.80, "weft_stretch": 1.00, "shear_ease": 1.70,
        "warp_bend": 3.00, "weft_bend": 3.20, "rest_shape": "PAPER",
        "thickness_mm": 0.25, "translucent": True,
        "pbr": dict(pattern="sheer", default_hex="#F4EFEA", scale_m=0.0008, roughness=0.68, specular=0.18, sheen=0.25, bump_strength=0.10, alpha=0.52),
    },
    {
        "id": "preset_silk_organza_30",
        "name": "真丝欧根纱（透光）· 30 g/m²",
        "category": "轻薄透光",
        "summary": "建筑感薄纱礼服与蓬袖；轻透但具备明显硬挺支撑骨感",
        "areal_density_g_m2": 30.0,
        "warp_stretch": 0.45, "weft_stretch": 0.55, "shear_ease": 0.85,
        "warp_bend": 0.95, "weft_bend": 1.05, "rest_shape": "PAPER",
        "thickness_mm": 0.25, "translucent": True,
        "pbr": dict(pattern="sheer", default_hex="#EAEAF2", scale_m=0.0007, roughness=0.52, specular=0.28, sheen=0.35, bump_strength=0.08, alpha=0.45),
    },
    {
        "id": "preset_tulle_mesh_25",
        "name": "细网纱（透光）· 25 g/m²",
        "category": "轻薄透光",
        "summary": "多层网纱裙撑与透视拼接；高透轻柔",
        "areal_density_g_m2": 25.0,
        "warp_stretch": 1.20, "weft_stretch": 1.60, "shear_ease": 1.80,
        "warp_bend": 1.80, "weft_bend": 2.00, "rest_shape": "PAPER",
        "thickness_mm": 0.20, "translucent": True,
        "pbr": dict(pattern="sheer", default_hex="#2A2B30", scale_m=0.0012, roughness=0.72, specular=0.16, sheen=0.20, bump_strength=0.14, alpha=0.38),
    },
)

PRESET_MAP = {item["id"]: item for item in PRESETS}


def list_presets(*, category: str | None = None, include_translucent: bool = True) -> list[dict]:
    out = []
    for p in PRESETS:
        if not include_translucent and p.get("translucent", False):
            continue
        if category and p.get("category") != category:
            continue
        out.append({
            "id": p["id"],
            "name": p["name"],
            "category": p["category"],
            "areal_density_g_m2": p["areal_density_g_m2"],
            "thickness_mm": p["thickness_mm"],
            "translucent": bool(p.get("translucent", False)),
            "pattern": p["pbr"]["pattern"],
            "default_hex": p["pbr"]["default_hex"],
            "summary": p["summary"],
        })
    return out


def build_preset_material(
    preset_id: str,
    *,
    color_hex: str | None = None,
    material_name: str | None = None,
    normal_image_path: str | None = None,
):
    """Build or update the 1:1 true-scale PBR shader bound to a built-in fabric preset."""
    preset = PRESET_MAP.get(preset_id)
    if preset is None:
        raise ValueError(f"未找到内置面料预设：{preset_id}")
    spec = dict(preset["pbr"])
    dye = color_hex or spec.pop("default_hex")
    spec.pop("default_hex", None)
    mname = material_name or f"GPW_{preset['name']}_{dye.lstrip('#').upper()}"
    return fabric_materials.make_fabric_material(
        mname,
        color_hex=dye,
        translucent=bool(preset.get("translucent", False)),
        normal_image_path=normal_image_path,
        **spec,
    )


def apply_preset(
    scene,
    preset_id: str,
    *,
    scope: str = "ACTIVE",
    piece_id: str = "",
    piece_ids: list[str] | tuple[str, ...] | None = None,
    color_hex: str | None = None,
    bind_pbr: bool = True,
    material_name: str | None = None,
    normal_image_path: str | None = None,
    set_render_thickness: bool = False,
    actor: str = "ui",
) -> dict:
    """Install a built-in physical fabric preset AND optionally bind its 1:1 PBR weave material."""
    preset = PRESET_MAP.get(preset_id)
    if preset is None:
        raise ValueError(f"未找到内置面料预设：{preset_id}")
    doc = api.view(scene)
    pieces = doc.get("pieces") or {}
    if piece_ids is not None:
        targets = [pid for pid in piece_ids if pid in pieces]
    elif scope == "ALL":
        targets = sorted(pieces)
    elif scope == "ACTIVE":
        pid = piece_id or scene.gpw_ui.active_id
        targets = [pid] if pid in pieces else []
    else:
        targets = []

    actions = [
        {
            "op": "fabric",
            "id": preset["id"],
            "name": preset["name"],
            "areal_density_g_m2": preset["areal_density_g_m2"],
            "warp_stretch": preset["warp_stretch"],
            "weft_stretch": preset["weft_stretch"],
            "shear_ease": preset["shear_ease"],
            "warp_bend": preset["warp_bend"],
            "weft_bend": preset["weft_bend"],
            "rest_shape": preset["rest_shape"],
        }
    ]
    for pid in targets:
        grain_rec = doc.get("grains", {}).get(pid, {})
        if grain_rec.get("direction") is None:
            pts = pieces[pid]["points"]
            cx = sum(p["x"] for p in pts) / max(len(pts), 1)
            cy = sum(p["y"] for p in pts) / max(len(pts), 1)
            actions.append({"op": "direction", "piece": pid, "origin": [cx, cy], "angle_deg": 90.0})
        actions.append({"op": "assign", "piece": pid, "fabric": preset["id"]})

    res = api.commit(scene, {"grain_actions": actions}, actor=actor)
    if set_render_thickness and targets:
        t_mm = float(preset.get("thickness_mm", 0.65))
        api.set_piece_states(scene, {pid: {"render_thickness_mm": t_mm} for pid in targets}, actor=actor)

    bound_mat_name = None
    if bind_pbr and targets:
        mat = build_preset_material(
            preset_id, color_hex=color_hex, material_name=material_name, normal_image_path=normal_image_path,
        )
        bound_mat_name = mat.name
        for pid in targets:
            obj = piece_mesh.object_for(scene, pid)
            if obj is not None and obj.data is not None:
                obj.data.materials.clear()
                obj.data.materials.append(mat)
                obj.color = mat.diffuse_color

    if hasattr(scene, "gpw_grain_ui"):
        scene.gpw_grain_ui.fabric_id = preset["id"]
    return {
        "preset": preset["name"],
        "preset_id": preset["id"],
        "assigned_count": len(targets),
        "material": bound_mat_name,
        "translucent": bool(preset.get("translucent", False)),
        "thickness_mm": float(preset.get("thickness_mm", 0.65)),
        "revision": res["revision"],
    }
