# Blender Garment Pattern Workflow

面向 Blender 5.3 的可编辑毫米级服装制版工作台插件（`garment_pattern_workspace_r1`）与配套 AI 制衣技能（`blender-garment-pattern`）：覆盖 2D 纸样打板、双向 AAMA/ASTM DXF 互通、28 款物理与 1:1 真实尺度织纹面料库、Pure-Warp NeDO GPU 实时与分步装衣、非破坏性分级厚度、可滑动 3D 金属拉链、3D 立体明线与冷重开交付。

**v0.30.0 · GPL-3.0-or-later · Blender 5.3.0 (Windows x64)**。插件界面主要为简体中文。English overview: [README.en.md](README.en.md)。

## 下载与安装

从 [Releases 页面](https://github.com/tsist/blender-garment-pattern-workflow/releases/tag/v0.30.0)下载构建包（或运行本仓库 `scripts/build_release.py` 自行构建）：

| 文件 | 用途 |
| --- | --- |
| `garment_pattern_workspace_r1-0.30.0.zip` | Blender 5.3 插件安装包（可直接从磁盘安装，无需 `blenderctl`） |
| `blender-garment-pattern-skill-0.30.0.zip` | 配套 `blender-garment-pattern` 技能及 3 份完整参考手册 |
| `SHA256SUMS.txt` | 发行包 SHA-256 校验清单 |

### 1. 安装 Blender 插件
1. 打开 Blender 5.3.0：「编辑 → 偏好设置 → 插件 / Add-ons → 从磁盘安装 / Install from Disk」，选择 `garment_pattern_workspace_r1-0.30.0.zip` 并勾选启用。不要直接把 GitHub 自动生成的整个仓库 Source code ZIP 当作插件安装包。
2. 启用后可在顶部菜单栏点击 **「进入服装打板工作区」**，或在 3D 视图右侧栏（`N`）找到 **服装打板** 面板。

### 2. 配置 GPU 试衣运行环境（NVIDIA Warp）
插件的 Pure-Warp NeDO GPU 试衣求解器通过外部独立 Python 虚拟环境运行（不污染 Blender 内置 Python）：
1. 准备一个独立的 Python 3.11–3.13 虚拟环境并安装 NVIDIA Warp 与 NumPy（例如 `pip install warp-lang numpy`）。
2. 通过以下任一方式告知插件该虚拟环境的 `python.exe`：
   - 在 Blender「偏好设置 → 插件 → 服装打板工作台」里填入 **自定义 Python 路径** 并点击 **一键检测 GPU 环境**；
   - 或设置系统环境变量 `G05R_NEDO_PYTHON=/path/to/venv/Scripts/python.exe`。
3. 未配置 CUDA GPU 时，实时交互试衣与测布卡仍提供轻量 CPU 兜底。

### 3. 安装配套技能
解压 `blender-garment-pattern-skill-0.30.0.zip`，将 `skills/blender-garment-pattern` 整个目录复制到你的 AI 代理技能目录（例如 `~/.agents/skills/blender-garment-pattern` 或 `~/.codex/skills/blender-garment-pattern`），并保留同包 `LICENSE` 与 `NOTICE.md`。请勿只复制单个 `SKILL.md`，否则会缺失 `references/` 下的三份工艺、排错与接口手册。

## 核心功能一览（v0.30.0）

- **2D 毫米制版与双向 AAMA DXF 互通**：支持曲线/省道/褶裥/剪口/布纹/参数表达式编辑，直接无损导入外部 CAD 与 Style3D 导出的标准 AAMA/ASTM DXF（实测 3 份真实样片共 65 块裁片，轮廓最大误差 `< 0.04 mm`）；导出支持按曲率自适应抽稀与 `SIZE:` 尺码标注，体积缩小 63%–72%。
- **一键结构辅助**：骨架与三角肌引导无穿入摆位、一键由表布内偏克隆里布并建缝、一键生成刀褶/工字褶阵列并局部加密、按裁片独立指定混合网格粒距（如领座/袖口/刀褶 5.5–7 mm，主身 10 mm）。
- **28 款物理与 1:1 真实尺度织纹面料库**：涵盖牛津纺、府绸、厚帆布、斜纹、丹宁、罗纹、毛圈、羊毛、粗花呢、竹节亚麻、素绉缎、缎面里布、机能尼龙、粒面牛皮与 3 款独立分仓轻透薄纱；25 款不透明面料严格锁定不透光，支持一键换染。
- **专业制衣工艺与自动分步装衣**：支持冻结、临时硬化、停用、整片与免切分局部粘合衬、表里隔离充气压、经纬缩率、橡筋/抽褶/止口牵条、缝线折角与分段启缝、三档定针、布对布暗针；试衣前提供毫秒级体检门禁（`audit_garment_preflight`）与一键反缝修复；`run_staged_dressing` 自动编排由内向外分步冻结装衣、开襟内层自动挂临时假缝防滑肩，并在终稳与动作阶段自动将人工层排斥衰减归零。
- **非破坏性分级厚度与 3D 辅料发布**：自动统一朝向人台的外法线并挂载实时继承主面料材质的非破坏性厚度修改器（支持门襟/下摆/袖口平滑回折厚边），同步发布 `UVMap`（1:1 米制）+ `UVMap_Packed01`（`[0, 1]` 打包层）、3D 纽扣、支持 `0.0–1.0` 实时滑动开合的 3D 金属拉链、单针/双针/402 绷缝 3D 立体明线（均含静动态形变键跟随），以及一键 A 姿转 I 姿平滑审样与厚边多材质 OBJ/FBX 导出。

## 仓库结构

```text
addon/garment_pattern_workspace_r1/  插件完整源码、原生 C/C++ 加速源码与预编译 x64 DLL、NeDO 权重与许可
skills/blender-garment-pattern/      配套 AI 技能主文档与三份完整参考手册
docs/VALIDATION.md                   v0.30.0 回归测试、三件成衣实测与已知局限说明
scripts/build_release.py             仅使用 Python 标准库的确定性发行打包脚本
CHANGELOG.md                         v0.28.0 -> v0.30.0 版本演进记录
LICENSE                              GPL-3.0-or-later 完整许可文本
NOTICE.md                            第三方依赖、NeDO 权重 Apache-2.0 声明与许可边界
```

## 验证概况与已知局限

本版本在 Windows Blender 5.3.0 上通过全部 **12 项自动化回归测试**、三份外部 Style3D 标准 AAMA DXF 实盘无损导入验证，以及三件跨品类复杂成衣（17 片日常梭织衬衫、26 片有里短夹克、27 片三层角色装）的静立、Cycles/EEVEE Next 双引擎对照、38 帧动态试穿、A 姿转 I 姿、75% 拉链开合与独立进程冷重开独立复查。

当前已知局限详见 [docs/VALIDATION.md](docs/VALIDATION.md)，包括：衬衫尖翻领双侧领角仍有轻微卷折、夹克长动作末帧偶见极小袖里露点与金属拉链双引擎明暗差、紧贴脖颈的高立领内侧几何余量偏紧、以及程序化主面料经 Blender 原生导出 OBJ 时 `.mtl` 漫反射色会回退为默认 `Kd 0.8`（导入外部软件前建议先烘焙贴图或补色）。

## 许可与声明

本仓库插件源码、C/C++ 辅助源码、脚本、配套技能与文档按 **GPL-3.0-or-later** 分发，完整文本见 [LICENSE](LICENSE)。内含的 NeDO 预训练权重文件（`addon/garment_pattern_workspace_r1/backends/weights/nedo_2026_12_05.pt`）遵循 **Apache License 2.0**（见同目录 `NEDO_LICENSE_APACHE2.txt`）。完整组件与运行时依赖边界见 [NOTICE.md](NOTICE.md)。
