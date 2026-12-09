# Garment Pattern Workflow 来源、依赖与许可声明

本文件说明 `blender-garment-pattern-workflow` 仓库及双形态发行包的组件来源、第三方权重与运行时依赖边界。本仓库不包含任何商业三维模型、商业人台、私有审计数据、用户工程文件或本地凭据。

## 1. 仓库内组件与许可

| 路径 | 说明 | 许可 |
| --- | --- | --- |
| `addon/garment_pattern_workspace_r1/*.py`、`backends/*.py`、`blender_manifest.toml` | Blender 5.3 原生服装打板扩展、Pure-Warp NeDO 求解器与商业成衣工艺模块 | GPL-3.0-or-later |
| `addon/garment_pattern_workspace_r1/*.c`、`*.cpp`、`*_x64.dll` | 本地碰撞宽相、包围盒与静态接触求解 C/C++ 源码及对应 Windows x64 预编译库 | GPL-3.0-or-later |
| `addon/garment_pattern_workspace_r1/workspace_template.blend` | 工作区布局模板文件 | GPL-3.0-or-later |
| `addon/garment_pattern_workspace_r1/backends/weights/nedo_2026_12_05.pt` | NeDO 神经弹性本构预训练权重（附原许可文本 `NEDO_LICENSE_APACHE2.txt`） | Apache-2.0 |
| `skills/blender-garment-pattern/`、`tests/`、`docs/`、`scripts/` | 配套 AI 制衣技能、无头测试矩阵、验证文档与确定性双包构建脚本 | GPL-3.0-or-later |

## 2. 运行时依赖与双形态发行包边界

| 组件 | 用途 | 随包分发方式 | 许可与来源 |
| --- | --- | --- | --- |
| Blender 5.3.0（`bpy`、`bmesh`、`mathutils`） | 宿主三维软件与原生几何/渲染求值 | 不随包分发 | GPL-3.0-or-later（blender.org） |
| CPython 3.13 & NumPy | Blender 内置脚本与矩阵运算 | 不随包分发 | PSF License / BSD-3-Clause |
| NVIDIA Warp (`warp-lang`, 1.17+) | Pure-Warp NeDO GPU 物理仿真加速 | `win64-full.zip` 发行包随 Blender Extension 规范内置官方 wheel；本 Git 源码仓库与 `lite.zip` 不包含 wheel（由用户独立安装并配置） | Apache-2.0（NVIDIA） |

## 3. 许可兼容性

本仓库主体采用 **GNU General Public License v3.0 or later (GPL-3.0-or-later)**（全文见根目录 `LICENSE`）。内含的 Apache-2.0 权重文件以及 `win64-full` 发行包内置的 NVIDIA `warp-lang` 官方二进制轮子均依据 GPLv3 与 Apache-2.0 的单向兼容性要求完整保留原始许可与来源声明。不随包分发的 Blender、Python、NumPy 及用户自身创作的服装资产各自受其原始许可或著作权约束。
