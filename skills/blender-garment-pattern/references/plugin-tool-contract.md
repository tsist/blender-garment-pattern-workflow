# 服装制版工作台插件（`garment_pattern_workspace_r1` v0.40.0）操作与接口契约

本文记录自研 Blender 5.3 服装打板与 Pure-Warp NeDO GPU 试衣原生扩展的运行环境、界面导航、全部专业制衣与商业成衣 API（含零配置扩展运行时、ISO 8559-1 软尺量体与松量闭环、五项二维剪裁工具、28 款物理+织纹面料库、体检门禁、零重力先缝合与分步装衣、三级成衣诊断、非破坏性厚度、双向 AAMA DXF、复古缎面可滑动 3D 拉链、自动压暗 3D 明线、全局撤销卫士与冷重开验收）以及独立进程验收范式。

---

## 一、运行环境与求解引擎边界

- **目标宿主环境**：Windows Blender 5.3.0（x64）。
- **插件模块与安装方式**：
  - 扩展 ID：`garment_pattern_workspace_r1`（当前版本 `0.40.0`，GPL-3.0-or-later，标准 Blender 5.3 原生扩展，模块路径 `bl_ext.user_default.garment_pattern_workspace_r1` 并自动别名注册为 `garment_pattern_workspace_r1`）。
  - 通过 Blender「编辑 → 偏好设置 → 获取扩展 → 从磁盘安装」或命令行 `blender --background --command extension install-file -r user_default -e garment_pattern_workspace_r1-0.40.0-win64-full.zip` 一键安装；从 `v0.30.0` 旧版升级前请先停用并移除 `scripts/addons/garment_pattern_workspace_r1` 旧目录。
- **零外部虚拟环境 GPU 运行时**：`win64-full.zip` 已内置 `warp_lang`（1.17+）官方轮子，Pure-Warp NeDO 求解器由独立子进程/持久化驻留守护进程直接调用 Blender 自身 Python 与扩展本地 `site-packages` 运行（绝不把 Warp 直接导入 Blender 宿主进程），无需配置外部虚拟环境或 `G05R_NEDO_PYTHON`；如使用 `lite.zip` 或自定义外部环境，仍可通过扩展偏好设置或 `G05R_NEDO_PYTHON` 指定外部 `python.exe`。
- **求解引擎边界**：
  - **唯一正式 GPU 引擎**：Pure-Warp NeDO（静立精算、动作精算、实时交互试衣、实时拉布、统一测布卡片 `fabric_test`、试衣快照 `NeDO-1.0` 全线贯通）。
  - **已彻底退役**：旧版 `PPF` 二进制宿主与旧版 `Newton` 后端均已清除，严禁传 `engine='ppf'` 或 `engine='newton'`。
  - **无 GPU 兜底**：仅 `live_cloth.start(scene, engine='cpu_reference')` 与 `fabric_test` 保留轻量 CPU 兜底。

---

## 二、五大工作台阶段与界面控件速查

打开工作台后，右侧边栏按制衣顺序分为五个阶段，底部配有 3D 视口快捷操作条（含「冻结所选」「硬化所选」一键开关）：

| 阶段 | 核心界面能力 | `v0.40.0` 核心专业制衣控件与操作 ID |
| --- | --- | --- |
| **1. 纸样** | 2D 毫米纸样编辑、五项高频二维剪裁工具、ISO 8559-1 量体与 2D 轮廓参考、28 款面料预设与测布卡 | `gpw.import_paper_dxf`；`pattern_tools_2d`（闭省修顺、跨缝顺角、剪展、贴袋克隆、保内线外扩）；`garment_measure`（16 项凸包软尺量体与轮廓投影）；`api.apply_fabric_preset` / `api.update_fabric_color`；`api.generate_lining_from_shell`；`api.generate_pleat_array` |
| **2. 摆位** | 人台绑定、骨骼/三角肌引导无穿入摆位（省道防错缠、A 姿双臂排除）、一键贴缝/移出、层序与混合粒距 | `universal_arrange.snap_piece_to_seam_data` / `push_piece_outside_data`；`gpw.craft_piece_toggle`（冻结/当前垂坠角锁定硬化/停用）；`gpw.craft_piece_props`；`gpw.bonding_zone_add/remove`；`gpw.edge_craft_add/remove`；`gpw.tack_add/remove`；`api.set_piece_spacings` |
| **3. 配缝** | 2D/3D 配缝连线、1:N 分段配缝、反缝修复、纽扣、复古缎面可滑动 3D 拉链与 0.28 mm 自动压暗明线 | `gpw.seam_craft_edit`；`api.audit_garment_preflight`（支持中文袖克夫与针织负松量豁免）/ `api.fix_twisted_seams`；`api.set_zipper_slider`；`api.put_topstitch`（默认 `thread_radius_mm=0.28, color_hex='AUTO'`） |
| **4. 试穿** | 实时 NeDO GPU 试衣（`Ctrl+Alt` 跨层拉出 / `Ctrl+Shift` 理顺笔刷）、零重力先缝合、自动分步装衣、三级诊断 | `api.run_staged_dressing`；`api.run_a_to_i_pose_review`；`garment_diagnosis.diagnose_garment`（红/黄/灰三级诊断 + 拉伸热力图 + 正反面检查）；`gpw.pin_mode_set`；全局撤销卫士（`undo_guard`）与光标提示（`notice`） |
| **5. 成衣** | 零 `.001` 后缀静立/动作审样、非破坏性厚度、双 UV、成衣松量核算、精简 DXF 与真实主色厚边 OBJ | `scene.gpw_publish_thickness`；`garment_measure` 试穿后自动成衣松量核算；`UVMap` + `UVMap_Packed01`；`api.export_pattern_dxf`；`api.export_garment_mesh`（自动写出真实线性主色 `.mtl` 并恢复节点） |

### 3D 视口与 2D 画布状态色标
- **冰蓝色**：已冻结裁片（`frozen=True`，求解中作为刚性碰撞体零漂移）。
- **琥珀色**：临时硬化裁片（`strengthened=True`，面内 2.4× / 弯曲 8.0×，装衣到位后务必取消）。
- **暗灰色**：已停用裁片（`deactivated=True`，暂停参与求解与关联配缝）。

---

## 三、核心 Python 编程接口（全部支持撤销与 `.blend` 持久化）

在 Blender 脚本中导入 `garment_pattern_workspace_r1` 后，通过以下稳定公开接口驱动全流程（脚本调用时传 `actor='agent'`，自动遵守人机编辑锁 `api.is_edit_locked(scene)`）：

### 1. 体检门禁、装衣工艺、厚度与 3D 辅料（`api` / `seams` / `pins`）
```python
from garment_pattern_workspace_r1 import api, pins, seams

doc = api.view(scene)
scene.gpw_publish_thickness = True  # 开启非破坏性分级厚度发布（实时继承主面料材质）

# 1) 毫秒级试衣前体检门禁与一键反缝修复
audit = api.audit_garment_preflight(scene)
if audit["error_count"] > 0:
    api.fix_twisted_seams(scene, actor="agent")

# 2) 冻结 / 临时硬化 / 停用 & 分步装衣阶段分组
api.toggle_freeze(scene, ["liner-front-L", "liner-back-L"], frozen=True, actor="agent")
api.toggle_strengthen(scene, ["shell-front-L", "shell-front-R"], strengthened=True, actor="agent")
api.toggle_deactivate(scene, ["shell-front-L"], deactivated=True, actor="agent")
api.set_dressing_stages(scene, {"liner-front-L": 1, "shell-front-L": 2}, actor="agent")

# 3) 整片粘合衬、充气压、经纬缩率与渲染基础厚度 (mm)
# bond_preset: 'NONE' | 'LIGHT' | 'MEDIUM' | 'COLLAR_CUFF' | 'HEAVY'
api.set_piece_states(scene, {
    "stand-shell": dict(bond_preset="COLLAR_CUFF", pressure_pa=0.0, shrink_warp_pct=100.0, shrink_weft_pct=100.0, render_thickness_mm=1.35),
    "liner-sleeve-L": dict(bond_preset="NONE", shrink_warp_pct=82.0, shrink_weft_pct=82.0, render_thickness_mm=0.25),
}, actor="agent")

# 4) 免切分局部贴衬区（EDGE_STRIP / INTERNAL_STRIP / POLYGON）
api.put_bonding_zone(scene, dict(
    id="bz_placket_L", name="门襟局部衬", piece="front-L",
    kind="EDGE_STRIP", edge_id="front-edge", start_fraction=0.0, end_fraction=1.0,
    width_mm=30.0, preset="MEDIUM", enabled=True,
), actor="agent")

# 5) 边线橡筋 / 止口牵条 / 回折厚边渐变（可仅做厚边，elastic_ratio=1.0 且 taping=False）
api.put_edge_craft(scene, dict(
    id="ec_thick_open_L", name="前中门襟回折厚边", piece="shell-front-L",
    target_kind="EDGE", edge_id="opening", elastic_ratio=1.0, taping=False,
    edge_thickness_mm=2.1, edge_thickness_width_mm=15.0, enabled=True,
), actor="agent")

# 6) 3D 立体明线（SINGLE / DOUBLE / COVER_402，静态与动作全帧贴合跟随）
api.put_topstitch(scene, dict(
    id="ts_hem_402_L", name="前下摆402双针压线", piece="shell-front-L",
    target_kind="EDGE", edge_id="hem", style="COVER_402",
    offsets_mm=[7.0, 12.0], stitch_length_mm=3.6, thread_radius_mm=0.34, color_hex="#4A5730",
), actor="agent")

# 7) 可滑动开合 3D 金属拉链（自动按三维 Z 底到顶排序；slider_ratio=0.25 代表上 75% 敞开）
api.set_zipper_slider(scene, "cf_zipper", slider_ratio=0.25, open_from_end=True, actor="agent")

# 8) 缝线折角、三档定针与布对布暗针
seams.put(scene, dict(id="outer-collar-front-l", fold_angle_deg=325.0, fold_strength=2.4, taping=True), actor="agent")
p = pins.put(scene, "waistband", [120.0, 20.0], mode="TEMP", actor="agent")
pins.set_mode(scene, p["id"], "AVATAR", actor="agent")
api.put_tack(scene, dict(
    id="tk_cross_1", name="偏襟闭合暗针",
    a=dict(piece="facing-R", xy=[45.0, 1180.0]), b=dict(piece="facing-L", xy=[57.0, 1180.0]),
    rest_mm=2.2, stiffness=200.0, enabled=True,
), actor="agent")
```

### 2. 28 款一体化面料预设与一键改染（`api` / `fabric_presets`）
```python
# 一键同时应用物理参数与 1:1 真实尺度程序化织纹 PBR（不透明预设严格锁定 Alpha=1.0 / Transmission=0.0）
api.apply_fabric_preset(
    scene, "preset_cotton_oxford_155", scope="ALL", color_hex="#7CA4DB", bind_pbr=True, actor="agent",
)
# 也可按裁片列表分别赋料，或随时改染并保持厚度边实时同步
api.apply_fabric_preset(
    scene, "preset_satin_lining_85", piece_ids=["liner-front-L", "liner-front-R"], color_hex="#B24E1E", bind_pbr=True, actor="agent",
)
api.update_fabric_color(scene, piece_ids=["front-L", "front-R"], color_hex="#5A7EA8")
```

内置 **28 款**双校准预设 ID（25 款不透明 + 3 款独立透光薄纱）：
- **梭织衬衫（4）**：`preset_cotton_poplin_125`、`preset_cotton_poplin_40s`、`preset_cotton_poplin_60s`、`preset_cotton_oxford_155`
- **针织（5）**：`preset_rib_knit_210`、`preset_jersey_knit_180`、`preset_rib_2x2_260`、`preset_french_terry_320`、`preset_merino_knit_220`
- **正装毛纺（4）**：`preset_wool_suiting_260`、`preset_worsted_flannel_280`、`preset_tweed_360`、`preset_melton_coat_480`
- **外衣与裤裙（5）**：`preset_jacket_canvas_310`、`preset_cotton_twill_240`、`preset_cotton_denim_380`、`preset_gabardine_270`、`preset_character_twill_240`
- **麻丝与内里（4）**：`preset_slub_linen_180`、`preset_silk_charmeuse_80`、`preset_satin_lining_85`、`preset_poly_taffeta_75`
- **机能与皮革（3）**：`preset_matte_nylon_140`、`preset_pebble_leather_650`、`preset_suede_380`
- **轻薄透光独立仓（3，`translucent=True`）**：`preset_silk_chiffon_35`、`preset_silk_organza_30`、`preset_tulle_mesh_25`

### 3. 一键结构生成、局部加密、自动分步装衣、A 转 I 姿与双向导入导出
```python
from garment_pattern_workspace_r1 import api, precise_tryon

# 1) 双向 AAMA/ASTM DXF 导入（无损读取外部 Style3D/CAD 样片净边、剪口、纱向与内部线）
imp = api.import_pattern_dxf(scene, "external_pattern.dxf", clear_existing=True, generate_meshes=True, spacing_mm=10.0, actor="agent")

# 2) 一键由表布生成里布并建缝 & 一键生成刀褶/工字褶阵列并局部加密
api.generate_lining_from_shell(scene, ["front-L", "back-L", "sleeve-L"], inward_offset_mm=6.0, cap_reduce_mm=8.0, actor="agent")
api.generate_pleat_array(scene, "skirt-front", start_edge_id="waist", end_edge_id="hem", kind="KNIFE", count=5, fine_spacing_mm=6.0, actor="agent")

# 3) 骨骼/三角肌引导无穿入摆位 & 按裁片独立混合粒距（保留已穿形态）
api.universal_arrange(scene, mode="smart", clearance_mm=12.0, layer_step_mm=8.0)
api.set_piece_spacings(scene, {"stand-shell": 6.5, "cuff-shell-L": 6.5, "cuff-shell-R": 6.5}, preserve_shape=True, actor="agent")

# 4) 自动由内向外分步冻结装衣（自动开襟假缝、自动跳边界片、终稳层排斥归零）
staged = api.run_staged_dressing(
    scene, settle_per_stage=32, final_settle=44,
    strengthen_outer=True, auto_baste_open_front=True, freeze_skip_border=True,
    inner_hug_pa=-6.0, outer_push_pa=6.0, unfreeze_final=True, actor="agent",
)
static_rev = scene.get(precise_tryon.STATIC_RESULT)

# 5) 内置 A 姿转 I 姿平滑过渡审样（自动识别 Rigify FK 控制骨并保护 5.3 动作槽）
ipose = api.run_a_to_i_pose_review(scene, static_review=static_rev, transition_frames=22, settle_end_frames=6, drop_angle_deg=17.0)

# 6) 精简 AAMA DXF 导出（曲率抽稀 + SIZE 标注）& 带厚度多材质 OBJ/FBX 导出
api.export_pattern_dxf(scene, "garment_1to1.dxf", overwrite=True, simplify_tol_mm=0.08, size_label="M")
api.export_garment_mesh(scene, "garment_thick.obj", fmt="OBJ", include_thickness=True, include_hardware=True, pack_uv_01=False)
```

---

## 四、人机协同交接与冷重开验收红线

1. **人机编辑锁**：用户在 3D/2D 窗口打开「人工编辑锁定」（`api.is_edit_locked(scene) == True`）时，后台代理严禁强写场景，须等用户点击「结束编辑交给代理」后再继续。
2. **独立进程冷重开必查清单**：
   - 保存 `.blend` 后另起全新独立 Blender 5.3 进程重新打开；
   - 核对所有场景均为单一根集合，无报错、无丢失外部贴图、无未应用或负缩放、无孤立数据块；
   - 核对全部工艺状态（`piece_states`、`bonding_zones`、`edge_craft`、`tacks`、`topstitches`、`seams`、`pins`、`panel_layers`）无损回读，且最终交付前已解除临时硬化、临时充气压与分步冻结；
   - 核对制版工作区辅助纽扣与扣眼全部处于 `hide_render=True`；
   - 核对静立与动作布面均挂载 `GPW_非破坏性厚度`（`material_offset=0`、`material_offset_rim=0`、`offset=+1.0`、`use_even_offset=False`）且不透明预设锁定 `Alpha=1.0 / Transmission=0.0`；
   - 核对布面同时包含 `UVMap` 与 `UVMap_Packed01`，全部已发布纽扣、拉链与 3D 明线带有效 UV 且动作明线/拉链含形变键跟随；
   - 核对 Cycles 与 EEVEE Next 同机位静帧外观一致，以及导出精简 DXF 含净样/裁边/剪口/`SIZE:` 标注与厚边 OBJ/MTL 完整可读。
