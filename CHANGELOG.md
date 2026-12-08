# 更新日志（Changelog）

## v0.30.0 — 商业成衣版（2026-12-08）

### 新增功能
- **非破坏性分级厚度与回折厚边（`thickness.py`）**：发布前自动统一面向人台的外法线，挂载 `GPW_非破坏性厚度` 修改器（`offset=+1.0`、`use_even_offset=False`、`thickness_clamp=0.8`），支持按裁片设置基础厚度与边线平滑折边加厚且 100% 实时继承主面料材质；同步发布 `UVMap_Packed01`（`[0, 1]` 打包层）、五金与明线盒式 UV，并自动隐藏制版区纽扣/扣眼辅助物体的渲染可见性。
- **28 款物理与 1:1 真实尺度织纹面料库（`fabric_materials.py` / `fabric_presets.py`）**：由 6 套扩充至 28 套双校准预设（25 款严格不透明锁定 + 3 款独立轻透薄纱），支持一键赋料与实时换染。
- **结构生成与姿态审样（`garment_generators.py` / `universal_arrange.py`）**：新增骨架/三角肌引导袖山包裹初摆、一键表布内偏克隆里布并建缝（`generate_lining_from_shell`）、一键刀褶/工字褶阵列与自动局部加密（`generate_pleat_array`）、按缝线图定位的翻领预折与内置 A 姿转 I 姿平滑审样（`run_a_to_i_pose_review`，优先驱动 Rigify `upper_arm_fk.L/R` 并保护 Blender 5.3 动作槽）。
- **双向 AAMA/ASTM DXF 互通与厚边 OBJ/FBX 导出（`production_dxf_import.py` / `production_dxf.py` / `production_export.py`）**：新增标准 AAMA DXF 导入器（支持 `\U+XXXX` 解码与多图层提取，3 份外部 Style3D 样片 65 片实测最大误差 `< 0.04 mm`）；导出端支持 0.08 mm 弦高曲率自适应抽稀与 `SIZE:` 元数据（体积缩减 63.5%–72.1%），并新增带实体厚度与多材质分区的 OBJ/FBX 导出接口 `export_garment_mesh`。
- **可滑动 3D 金属拉链与 3D 立体明线（`zippers.py` / `topstitch.py`）**：拉链支持 `slider_ratio`（`0.0–1.0`）动态开合与按三维高度由底到顶自动重排；新增 `SINGLE` / `DOUBLE` / `COVER_402` 三种 3D 立体明线并在静立与动作全帧通过形变键跟随。

## v0.29.0 — 一期物理稳定性与装衣架构升级（2026-12-08）
- `fine` 终稳后半程与 `motion` 动作全过程自动将 `panel_layers` 人工层排斥衰减归零，彻底消除悬空漂浮与撑缝。
- 新增 `staged_dressing.py` 自动由内向外分步冻结装衣编排器，内置开襟内层自动前中临时假缝防滑肩与边界窄片免冻结保护。
- 新增 `preflight_audit.py` 毫秒级试衣前体检门禁与一键扭缝反缝修复。
- 新增 `set_piece_spacings` 单裁片独立混合网格粒距（保留三维已穿形态）。
- 优化高速降臂动态防穿，衬衫 38 帧快速动作实现 0 人台重叠。

## v0.28.0 — Pure-Warp NeDO 统一 GPU 基线
- 全面切换至 Pure-Warp NeDO 唯一 GPU 管线，退役旧 PPF 与 Newton 后端。
- 落地冻结、临时硬化、停用、免切分局部粘合衬、充气压、经纬缩率、橡筋/牵条、缝线折角与分段启缝、三档定针、布对布暗针与 3D 物理纽扣/拉链发布。
