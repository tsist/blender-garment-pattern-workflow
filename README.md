# Blender Garment Pattern Workflow

面向 Blender 5.3 的可编辑毫米级服装制版工作台原生扩展（`garment_pattern_workspace_r1`）与配套 AI 制衣技能（`blender-garment-pattern`）：覆盖 2D 毫米纸样打板、五项高频二维剪裁工具、ISO 8559-1 凸包软尺量体与成衣松量核算、双向 AAMA/ASTM DXF 互通、28 款物理与 1:1 真实尺度织纹面料库、Pure-Warp NeDO GPU 零重力先缝合与分步装衣、三级成衣诊断、非破坏性分级厚度、复古缎面可滑动 3D 金属拉链、自动配色 3D 立体明线以及零配置离线扩展一键安装。

**v0.40.0 · GPL-3.0-or-later · Blender 5.3.0 (Windows x64)**。插件界面主要为简体中文。English overview: [README.en.md](README.en.md)。

## 下载与安装

从 [Releases 页面](https://github.com/tsist/blender-garment-pattern-workflow/releases) 下载对应构建包，或运行本仓库 `scripts/build_release.py` 自行构建（传 `--wheel <warp_lang-*.whl>` 可同时产出内置 Warp 轮子的完整离线包）：

| 文件 | 用途 |
| --- | --- |
| `garment_pattern_workspace_r1-0.40.0-win64-full.zip` | **推荐（Windows x64 零配置完整扩展包）**：内置 `warp_lang` 轮子，直接在 Blender 5.3 扩展面板安装即可启用 GPU 试衣，无需配置任何外部 Python 虚拟环境或环境变量 |
| `garment_pattern_workspace_r1-0.40.0-lite.zip` | **纯源码轻量扩展包**：适合已自备独立 Python + NVIDIA Warp（1.17+）环境或 Linux/macOS 自定义编译场景 |
| `blender-garment-pattern-skill-0.40.0.zip` | 配套 `blender-garment-pattern` 技能及 3 份完整参考手册 |
| `SHA256SUMS.txt` | 发行包 SHA-256 校验清单 |

### 1. 安装 Blender 5.3 原生扩展（推荐）
1. 若之前曾把旧版（`v0.30.0` 及以前）作为传统插件装在 `scripts/addons/garment_pattern_workspace_r1`，请先在偏好设置中停用并删除旧目录，以免同名冲突。
2. 打开 Blender 5.3.0：「编辑 → 偏好设置 → 获取扩展 / Extensions → 右上角下拉菜单 → 从磁盘安装 / Install from Disk」，选择 `garment_pattern_workspace_r1-0.40.0-win64-full.zip` 安装并启用；或通过命令行一键安装：
   ```powershell
   blender.exe --background --command extension install-file -r user_default -e garment_pattern_workspace_r1-0.40.0-win64-full.zip
   ```
3. 启用后可在顶部菜单栏点击 **「进入服装打板工作区」**，或在 3D 视图右侧栏（`N`）找到 **服装打板** 面板。

### 2. GPU 试衣运行环境说明
- 安装 `win64-full.zip` 后，扩展会自动优先使用随包解压到扩展本地库中的 NVIDIA Warp，无需设置 `G05R_NEDO_PYTHON`，可在偏好设置中点击 **「检测 GPU 试衣环境」** 立即确认。
- 若使用 `lite.zip`，请在独立的 Python 3.11–3.13 虚拟环境中安装 `warp-lang` 与 `numpy`，并在扩展偏好设置中填入该 `python.exe` 路径或设置环境变量 `G05R_NEDO_PYTHON`。
- 无 CUDA 显卡时，实时交互试衣与测布卡仍提供轻量 CPU 兜底。

### 3. 安装配套技能
解压 `blender-garment-pattern-skill-0.40.0.zip`，将 `skills/blender-garment-pattern` 整个目录复制到你的 AI 代理技能目录（例如 `~/.agents/skills/blender-garment-pattern` 或 `~/.codex/skills/blender-garment-pattern`），并保留同包 `LICENSE` 与 `NOTICE.md`。请勿只复制单个 `SKILL.md`，否则会缺失 `references/` 下的三份工艺、排错与接口手册。

## 核心功能一览（v0.40.0）

- **Pure-Warp NeDO 求解器全面进化**：新增零重力先缝合（`PieceSewing`）、单片改版自动冻结已穿成衣（`GarmentHold`）、并查集传递缝合自碰撞豁免与对称边排除表、平滑 C1 压缩软化与 KES 弯曲滞回、临时硬化当前垂坠二面角锁定、静态 `fine` 档缝口限距与贴肤外推交替投影，以及中文用户名/非 ASCII 路径自动隔离。6 mm 高密针织上衣（21,455 顶点）从零试穿纯求解仅 19.01 秒、0 人台穿透、最大缝隙 1.44 mm。
- **2D 毫米制版、五项剪裁工具与双向 AAMA DXF 互通**：内置闭省修顺、跨缝顺角、剪展加量、一键克隆贴袋自动建缝与轮廓外扩（保留内部线）；直接无损导入外部 CAD 与 Style3D 导出的标准 AAMA/ASTM DXF（实测 3 份真实样片共 65 片，最大轮廓误差 `< 0.04 mm`）；导出支持曲率自适应抽稀与 `SIZE:` 标注（体积缩减 63%–72%）。
- **ISO 8559-1 凸包软尺量体、智能摆位与三级诊断**：区分凸包皮尺周长与体表周长，支持 16 项净体部位自动量测、试穿后自动成衣松量核算与 2D 画布轮廓投影；摆位新增省道自缝保护、A 姿双臂排除、一键贴缝对齐与移出人台外；提供红/黄/灰三级诊断、拉伸热力图、正反面朝向检查及实时 `Ctrl+Alt` 跨层拉出 / `Ctrl+Shift` 保长理顺笔刷。
- **28 款一体化面料库与商业成衣全套工艺**：涵盖 25 款严格不透明锁定面料与 3 款独立轻透薄纱；支持冻结、临时硬化、停用、整片与免切分局部粘合衬、表里隔离充气压、经纬缩率、橡筋/抽褶/止口牵条、缝线折角与分段启缝、三档定针、布对布暗针、毫秒级体检门禁（支持中文袖克夫与针织负松量分级豁免）与自动由内向外分步装衣。
- **非破坏性分级厚度、校准五金明线与干净交付**：自动统一外法线并挂载实时继承材质的分级厚度修改器（支持回折厚边）、双 UV（`UVMap` + `UVMap_Packed01`）、复古缎面可滑动 3D 金属拉链（`metallic=0.28, roughness=0.43`）、0.28 mm 自动同色压暗 3D 立体明线、静立与动作审样零 `.001` 后缀、全局撤销卫士、光标操作反馈气泡以及带真实染主色 `.mtl` 的厚边多材质 OBJ/FBX 导出。

## 仓库结构

```text
addon/garment_pattern_workspace_r1/  Blender 5.3 原生扩展完整源码、blender_manifest.toml、C/C++ 加速源码与预编译 x64 DLL、NeDO 权重与许可
skills/blender-garment-pattern/      配套 AI 技能主文档与三份完整参考手册
tests/                               5 个模块共 22 项无头自动化单元测试（blender --background --python tests/run_all.py）
docs/VALIDATION.md                   v0.40.0 全量隔离验收、6 mm 三方对比、13 项商业回归与已知细微局限说明
scripts/build_release.py             仅使用 Python 标准库的确定性双形态（win64-full / lite）扩展打包与隐私扫描脚本
CHANGELOG.md                         v0.28.0 -> v0.40.0 版本演进记录
LICENSE                              GPL-3.0-or-later 完整许可文本
NOTICE.md                            第三方依赖、NeDO 权重与内置 Warp 轮子 Apache-2.0 声明及许可边界
```

## 验证概况与已知局限

本版本在**零外部虚拟环境**的 Windows Blender 5.3.0 原生扩展环境（内置 `Warp 1.17.0` / RTX 5080）中，一次通过全部 **22 项无头单元测试**、**6 mm 高密从零试穿与衬衫热改版基准**、以及 **13 项商业全回归与三套成衣 Cycles / EEVEE Next 双引擎对照与冷重开验证**，全部 7 项 `v0.30.0` 遗留边界问题已关闭并通过独立只读复查。

详细量化指标与尚存的细微可打磨点详见 [docs/VALIDATION.md](docs/VALIDATION.md)。

## 许可与声明

本仓库插件源码、C/C++ 辅助源码、测试、脚本、配套技能与文档按 **GPL-3.0-or-later** 分发，完整文本见 [LICENSE](LICENSE)。内含的 NeDO 预训练权重文件（`addon/garment_pattern_workspace_r1/backends/weights/nedo_2026_12_05.pt`）遵循 **Apache License 2.0**（见同目录 `NEDO_LICENSE_APACHE2.txt`）。`win64-full` 离线扩展包所附带的 NVIDIA `warp-lang` 轮子遵循 Apache-2.0。完整声明见 [NOTICE.md](NOTICE.md)。
