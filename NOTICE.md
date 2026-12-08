# Garment Pattern Workflow 来源、依赖与许可声明

本文件说明 `blender-garment-pattern-workflow` 仓库及发行包的组件来源、第三方权重与运行时依赖边界。本仓库不包含任何商业三维模型、商业人台、私有审计数据、用户工程文件或本地凭据。

## 1. 仓库内组件与许可

| 路径 | 说明 | 许可 |
| --- | --- | --- |
| `addon/garment_pattern_workspace_r1/*.py`、`backends/*.py` | Blender 服装打板工作台、NeDO 桥接与商业成衣工艺模块 | GPL-3.0-or-later |
| `addon/garment_pattern_workspace_r1/*.c`、`*.cpp`、`*_x64.dll` | 本地碰撞宽相、包围盒与静态接触求解 C/C++ 源码及对应 Windows x64 预编译库 | GPL-3.0-or-later |
| `addon/garment_pattern_workspace_r1/workspace_template.blend` | 工作区布局模板文件 | GPL-3.0-or-later |
| `addon/garment_pattern_workspace_r1/backends/weights/nedo_2026_12_05.pt` | NeDO 神经弹性本构预训练权重（附原许可文本 `NEDO_LICENSE_APACHE2.txt`） | Apache-2.0 |
| `skills/blender-garment-pattern/`、`docs/`、`scripts/` | 配套 AI 制衣技能、验证文档与确定性构建脚本 | GPL-3.0-or-later |

## 2. 外部运行时依赖（不随包分发）

| 组件 | 用途 | 是否随包分发 | 许可与来源 |
| --- | --- | --- | --- |
| Blender 5.3.0（`bpy`、`bmesh`、`mathutils`） | 宿主三维软件与原生几何/渲染求值 | 否 | GPL-3.0-or-later（blender.org） |
| CPython 3.13 & NumPy | Blender 内置脚本与矩阵运算 | 否 | PSF License / BSD-3-Clause |
| NVIDIA Warp (`warp-lang`, 1.20+) | 外部独立 Python 环境中的 GPU 物理仿真加速 | 否（由用户独立安装并通过 `G05R_NEDO_PYTHON` 指定） | Apache-2.0（NVIDIA） |

## 3. 许可兼容性

本仓库主体采用 **GNU General Public License v3.0 or later (GPL-3.0-or-later)**（全文见根目录 `LICENSE`）。内含的 Apache-2.0 权重文件依据 GPLv3 与 Apache-2.0 的单向兼容性要求完整保留原始 `NEDO_LICENSE_APACHE2.txt` 文本与来源声明。不随包分发的 Blender、Python、NumPy、NVIDIA Warp 及用户自身创作的服装资产各自受其原始许可或著作权约束。
