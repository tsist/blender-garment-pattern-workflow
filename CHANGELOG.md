# 更新日志（Changelog）

## v0.40.0 — 零配置扩展、高密物理求解与制版全闭环升级（2026-12-09）

### 核心架构与求解器升级
- **Blender 5.3 原生扩展双形态分发（零外部虚拟环境）**：新增 `blender_manifest.toml` 与确定性双包构建器（`scripts/build_release.py`），同时提供内置 `warp_lang` 轮子的 `win64-full` 离线包（安装即用，免手工配 `venv` / `G05R_NEDO_PYTHON`）和面向自定义 Python 环境的 `lite` 纯源码包；`gpu_playback.py` 自动优先发现扩展内置 Warp 运行时。
- **Pure-Warp NeDO 求解器全面进化（`backends/nedo_solver.py`、`sew_first.py`、`nedo_collision.py`、`nedo_batch_daemon.py`、`compiler_paths.py`）**：
  - 新增零重力先缝合（`PieceSewing`）与单片改版自动冻结已穿成衣（`GarmentHold`），修复阶段缝（`st_stage > 0`）进度上限导致的等待卡滞，并在静态 `fine` 档改用多轮「缝口限距 → 贴肤外推」交替投影，彻底根除高密针织领口垮塌、腋下张口与混密缝隙发散（6 mm 21,455 顶点针织上衣纯求解 19.01 秒、0 人台穿透、最大缝隙 1.44 mm；5 mm/10 mm 混密缝隙收敛至 2.93 mm）。
  - 碰撞排除 CSR 全面向量化，引入主顶点并查集传递缝合豁免（`stitch_group_pairs`）与严格对称边-边排除表（`symmetrize_edge_csr`）。
  - 引入平滑 C1 Baraff-Witkin 压缩软化与 KES 弯曲滞回干摩擦模型，临时硬化（Strengthen）锁定当前三维垂坠二面角不再弹平；新增持久化后台批算驻留守护进程与 Windows 非 ASCII 用户名/中文路径编译器隔离。
- **实时三维修形笔刷（`cloth_grab_ui.py`、`gpu_playback.py`）**：交互抓布新增 `Ctrl+Alt` 跨层拉出（临时压低布对布阻挡并旁路单帧穿层限制）与 `Ctrl+Shift` 保边长理顺纠缠笔刷。

### 智能摆位、量体、二维剪裁与诊断闭环
- **智能摆位防错缠与非物理微调（`universal_arrange.py`、`joint_arrangement_ui.py`）**：限定仅跨整幅自缝的整筒裁片启用 332° 整筒包裹（清除省道自缝半身片错缠 `B-05`）；优先提取水平中心躯干闭环并剔除 A 姿下垂双臂区域（清除大臂拉宽躯干扫描 `B-06`）；新增一键贴缝对齐（`snap_piece_to_seam`）与移出人台外（`push_piece_outside`）。
- **ISO 8559-1 凸包软尺量体与试穿后松量闭环（`section_geometry.py`、`garment_measure.py`）**：区分凸包皮尺周长与体表周长，支持 16 项标准净体部位自动量测、试穿后自动成衣松量核算与 2D 画布轮廓投影参考。
- **五项高频二维剪裁工具（`pattern_tools_2d.py`）**：新增闭省修顺、跨缝顺角（带同向反射保护）、剪展加量、一键克隆贴袋并自动配缝与等距轮廓外扩（保留内部结构线）。
- **三级成衣诊断与体检增强（`garment_diagnosis.py`、`preflight_audit.py`）**：新增红/黄/灰三级试穿健康诊断、拉伸热力图与正反面朝向检查；体检门禁修复中文「左袖克夫」关键词冲突（`B-07`）并补充针织负松量分级放行。

### 工程体验、历史边界清零与回归矩阵
- **全局撤销卫士、光标操作提示与四态生命周期（`undo_guard.py`、`notice.py`、`panels.py`）**：自动兜底拦截未入栈的脏取消/异常操作，在 3D 视口光标附近短暂弹出中文操作反馈气泡，并在侧栏清晰展示「平片 / 已摆位 / 已调姿 / 已试穿」四态指示。
- **其余 4 项历史视觉与导出问题清零**：
  - `B-01`（`production_export.py`、`fabric_materials.py`）：导出厚边多材质 OBJ 时同步主色并临时断开非图像程序化连接，`.mtl` 准确输出真实线性染主色 `Kd`，结束后自动恢复节点连接。
  - `B-02`（`precise_tryon.py`、`seam_display.py`、`topstitch.py`）：区分静立与动作审样主命名并自动接管清理旧同名审样，彻底消除 `.001`–`.005` 后缀。
  - `B-03`（`fastener_objects.py`、`fabric_materials.py`）：金属拉链材质校准为复古缎面黄铜（`#7A633E`、`metallic=0.28`、`roughness=0.43`），显著收窄 Cycles 与 EEVEE Next 明暗反差。
  - `B-04`（`topstitch.py`）：3D 明线默认半径收窄至 `0.28 mm`，默认色 `AUTO` 按底布明度自动压暗半阶并采用哑光粗糙度（`0.74`）。
- **新增无头单元测试矩阵（`tests/`）**：内置 5 个模块共 22 项无头自动化单元测试（用时 `< 4.5 s`），可直接通过 `blender --background --python tests/run_all.py` 一键复验。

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
