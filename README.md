# microClimate_v1

求解器是根据 `/home/leezai/lcs/openfoam/openfoam_refs` 综合写的，求解器源码在 `/home/leezai/lcs/openfoam/openfoam12/microClimateFoam`，算例项目是 `/home/leezai/lcs/openfoam/openfoam12/microClimate_v1`，对齐目标是 ENVI-met (AOTI) `/home/leezai/lcs/openfoam/AOTI_example/AOTI8-5.5_output`。

`microClimate_v1` 是一个面向 AOTI 工况对齐的 OpenFOAM 12 多区域微气候算例。它把空气区、建筑固体区、地表固体区和植被区放在同一套运行链里，通过 `Allprepare -> Allrun -> 后处理对比脚本`，把 OpenFOAM 结果和 ENVI-met(AOTI) 输出放到同一参考框架下比较。这个项目既是一个可运行算例，也是一个“参数同步 + 几何重建 + 对齐验证”的实验平台。

## 项目目标

这个项目当前的直接目标，是让 `microClimateFoam` 在 `07:00 -> 08:00` 这一小时窗口内，尽可能复现实验目标 AOTI 工况的下列量：

- 1.5 m 与 10 m 的风速、温度、相对湿度、比湿
- 建筑和地表的表面温度
- MRT 以及导出后的 AOTI 风格结果包
- 植被对流场、湿度场、辐射场的影响

换句话说，`microClimate_v1` 不是一个泛化模板 case，而是一个围绕 AOTI 对齐任务持续演化的专用项目。

## 三个核心对象

### 1. 求解器

- 目录：`/home/leezai/lcs/openfoam/openfoam12/microClimateFoam`
- 当前 case 的可执行名：`microClimateFoam`
- 作用：提供空气、固体、植被、多区域耦合求解能力
- 主程序文件：`microClimateFoam/urbanMicroclimateFoam.C`
- 结构：
  - `fluid/`：空气区方程与控制
  - `solid/`：建筑/地表固体传热传湿与区域时间步
  - `veg/`：植被区求解
  - `_LIB/`：辐射、草地、植被模型、自定义 patch field 等
  - `control/`：运行时控制项

需要特别区分三个名字：

- `microClimate_v1/system/controlDict` 当前 `application` 是 `microClimateFoam`
- 这个可执行程序的主程序文件仍叫 `urbanMicroclimateFoam.C`
- sibling case `microClimate/system/controlDict` 当前 `application` 则是 `urbanMicroclimateFoam`

也就是说，`microClimate_v1` 和 `microClimate` 在求解器命名上不能混写；一个是 `microClimateFoam`，一个是 `urbanMicroclimateFoam`。

### 2. 算例

- 目录：`/home/leezai/lcs/openfoam/openfoam12/microClimate_v1`
- 作用：承载当前 AOTI 对齐实验的几何、网格、初始场、边界条件、脚本和运行日志

### 3. 对齐目标

- 目录：`/home/leezai/lcs/openfoam/AOTI_example/AOTI8-5.5_output`
- 作用：提供几何、植被、气象剖面、参考大气场、参考导出包
- 当前关键时刻：
  - 初始化参考：`07:00:00`
  - 对比目标：`07:59:59`

## 相关 sibling 项目

除了 `microClimate_v1` 本身，这个仓库里还有两个与它强相关、而且很容易在接手时混淆的目录：`microClimate` 和 `windFieldSimulation`。它们不是重复副本，而是处在同一条 AOTI 对齐链上的不同层级。

### 1. `microClimate`

- 目录：`/home/leezai/lcs/openfoam/openfoam12/microClimate`
- 定位：和 `microClimate_v1` 同属多区域微气候 sibling case，但更偏“当前维护中的运行基线”
- 共享内容：
  - 同样面向 `air + buildings + ground + vegetation` 四区域耦合
  - 同样围绕 AOTI `07:00 -> 08:00` 窗口对齐
  - 同样走 `Allprepare -> Allrun -> 切片对比` 的主链
- 与 `microClimate_v1` 的主要区别：
  - `microClimate/system/controlDict` 当前 `application` 是 `urbanMicroclimateFoam`；`microClimate_v1/system/controlDict` 当前则是 `microClimateFoam`，两者在求解器入口命名上已经分叉，不能混写
  - `microClimate` 保留了后续运行修复和重跑产物，例如 `25200/`、`28800/`、`analysis_25200_direct_stlmask/`、`analysis_28800_stlmask/`
  - `microClimate` 额外维护了 [`parameter_change_log.md`](../microClimate/parameter_change_log.md) 和 [`MICROCLIMATE_CONFIG_INVENTORY.md`](../microClimate/MICROCLIMATE_CONFIG_INVENTORY.md)，用于记录 2026-05-15 到 2026-05-18 这一轮 OF12 修复、重跑证据和配置口径
  - `microClimate_v1` 则更完整地保留了 AOTI 本地输入缓存与导出比对链，例如 `constant/case_inputs/`、`import_aoti_reference.py`、`export_aoti_results.py`、`compare_exported_aoti_fields.py`
- 实际使用上可以这样理解：
  - 想看“当前能跑到哪一步、最新 case 修到了什么状态”，优先看 `microClimate`
  - 想看“AOTI 数据是怎么进 case、怎么导出回 AOTI 风格结果包”的全链条说明，优先看 `microClimate_v1`

### 2. `windFieldSimulation`

- 目录：`/home/leezai/lcs/openfoam/openfoam12/windFieldSimulation`
- 定位：AOTI 对齐工作的上游风场标定与机制分析目录，重点不是完整微气候，而是“先把风场和植被阻力问题拆开研究”
- 它主要处理的内容：
  - 入口风速工况切换，例如 `1.0 / 5.5 / 10.8 m/s`
  - 建筑绕流、尾流、粗糙度、树木/草地下垫面对风速的影响
  - LAD 分布、树木 drag、草层厚度等风场敏感性分析
  - 与 AOTI 风场切片在 `1.5 m / 10 m / 100 m / 150 m` 等高度上的对比
- 它和 `microClimate_v1` 的关系：
  - `windFieldSimulation` 用来先决定几何、LAD、roughness、入口风剖面的合理方向，再把这些假设迁移到多区域微气候 case
  - `microClimate` 系列里已经直接复用了其中一部分结论，例如建筑 STL 与风场 case 的参考几何同步，地表粗糙度口径也按风场基线对齐
  - 它不是 `microClimate_v1` 的简化运行脚本，而是独立的风场研究工作台；这里的结论会影响 `microClimate_v1`，但不会自动替代四区域耦合求解


### 3. 一句话区分

- `windFieldSimulation`：先把风场问题拆出来单独校
- `microClimate`：当前维护中的四区域运行基线
- `microClimate_v1`：把 AOTI 输入、四区域求解、导出比对链串起来的说明型对齐工程

## 当前工况概要

当前 case 通过 [`case_config.env`](./case_config.env) 统一管理运行工况，主要设置包括：

- 水平分辨率：`4 m`
- 网格规模：`NX=134`, `NY=250`, `NZ=22`（与 ENVI 垂向层数一致）
- 求解时段：`25200 -> 28800`，即 `07:00 -> 08:00`
- 导出时刻：默认 `28800`
- 运行区域：`air + buildings + ground + vegetation`

这套设置的目的，是让 OpenFOAM 的计算域、输出层高和 AOTI 的 4 m 参考平面尽量对齐。

## 配置快照

为了让这个仓库只保留一个主说明文档，下面把原先分散在配置清单中的高频信息合并到这里。

### 网格与几何

- 计算域：`x=[0,535], y=[0,1000], z=[0,1084.122890]`（地表 z=0；垂向 ENVI 1.2 几何拉伸）
- 背景网格：`134 x 250 x 22`（单 block + `simpleGrading (1 1 46.005120)`；土壤在 `ground` 区 `extrudeMesh`）
- air / vegetation refinement box：`(0 0 0) -> (535 1000 90)`
- 建筑 STL：`constant/triSurface/buildings_repaired.stl`
- 树冠 STL：`constant/triSurface/trees.stl`
- snappy 用简化树 STL：`constant/triSurface/trees_simplified.stl`
- 树模板：`00MG35`

### AOTI 数据来源

- Root：`/home/leezai/lcs/openfoam/AOTI_example/AOTI8-5.5_output`
- INX：`inputData/AOTI.INX`
- EDB：`inputData/projectdatabase.edb`
- TreeList：`vegetation/static/AOTI8-5.5_TreeList.ListX`
- 对比大气时刻：`AOTI8-5.5_AT_2024-11-09_07.59.59.EDX`
- 初始化参考时刻：`2024-11-09 07:00:00`
- 目标对比时刻：`2024-11-09 07:59:59`

### 运行参数

- `VOXEL_RES=4`
- `DX_REF=4`, `DY_REF=4`, `DZ_REF=4`
- `NX=134`, `NY=250`, `NZ=23`
- `START_TIME=25200`
- `END_TIME=28800`
- `numberOfSubdomains=8`
- `RADIATION_NPROCS=32`

### 本地输入缓存

`constant/case_inputs/` 是 AOTI 对齐链的本地运行入口，核心文件包括：

- `initial_profile.csv`
- `boundary_profile.csv`
- `initial_anomaly_4m.csv`
- `canopy_model.json`
- `canopy_layout.csv`
- `reference/` 下的本地参考缓存

## 项目演化摘要

这个项目不是一次性搭出来的，它是在“先跑通，再逐步贴近 AOTI”这条线上持续迭代的。保留在 README 里的关键节点如下：

- 已完成 OpenFOAM 12 兼容性改造，包括多区域 patch 映射、旧版关键字替换、部分网格与场文件修正。
- AOTI 默认目标已经统一切到 `AOTI8-5.5_output`，并围绕 `07:00 -> 08:00` 建立了对齐链。
- 树木几何已经改成 `00MG35` 单株模板 -> 模板简化 -> 批量摆放的流程，便于复现与维护。
- 对比脚手架已经覆盖 `1.5 m / 10 m` 的 `U/T/w/RH` 切片比较。
- 导出链已经可以生成 AOTI 风格结果目录，并与参考 AOTI 结果包比较。

如果需要追具体一次修改发生了什么，最可靠的证据仍然在：

- `analysis_*` 目录
- `log.*`
- `exports/*/export_manifest.json`
- 求解器源码与 case 脚本的 git 历史

## 项目目录说明

### 顶层运行文件

- [`Allclean`](./Allclean)：清理 case
- [`Allprepare`](./Allprepare)：生成网格、区域、材料分区、初始场、LAD 等
- [`Allrun`](./Allrun)：并行辐射预处理、分解、求解、重构
- [`case_config.env`](./case_config.env)：整个项目的共享运行配置

### 场文件与区域

- `0/`：初始场
- `25200/`：起始求解时刻
- `28800/`：目标输出时刻
- `constant/air`、`constant/buildings`、`constant/ground`、`constant/vegetation`：各区域网格与物性
- `system/`：控制字典、网格字典、切片输出、分解配置等

### 脚本

`scripts/` 是本项目很关键的一层，负责把 AOTI 数据链接到 OpenFOAM case。常用脚本包括：

- `import_aoti_reference.py`
  - 从 AOTI 结果中提取本地运行所需的参考缓存和输入文件
- `build_initial_fields.py`
  - 根据本地 profile/anomaly 生成 `0/air` 与 `25200/air` 初始场
- `generate_aoti_forcing_tables.py`
  - 生成 `Tambient`、`wambient`、`cloudCover` 等时间表
- `assign_solid_material_zones.py`
  - 为建筑和地表生成材料分区
- `generate_layered_lad_field.py`
  - 构建 LAD 场
- `compare_openfoam_envimet_10m.py`
  - 对比 OpenFOAM 与 AOTI 的切片结果
- `compute_rh_from_report_slices.py`
  - 由 `T` 与 `w` 切片计算 RH
- `export_aoti_results.py`
  - 把 OpenFOAM 结果导出为 AOTI 风格目录
- `compare_exported_aoti_fields.py`
  - 将导出的 AOTI 风格结果包与参考 AOTI 包逐项比较

## 数据流与运行流程

### 1. AOTI 数据导入

项目先从 AOTI 输出中抽取几类信息：

- 初始三维大气场
- Inflow1D 剖面
- 几何和植被静态信息
- 材料/土壤/冠层参数
- 参考导出包

这些数据会被整理到 `constant/case_inputs/` 和 `constant/case_inputs/reference/`，作为后续运行的本地输入缓存。

### 2. Allprepare

`Allprepare` 负责把“参考数据”转成“可运行 case”，核心步骤包括：

1. `blockMesh`
2. `snappyHexMesh` 生成 air / vegetation 网格
3. `extrudeMesh` 生成 buildings / ground 区域
4. `createPatch` / `changeDictionary` / `topoSet`
5. 分配固体材料区
6. 生成 LAD
7. 构建初始空气场和边界剖面

因此，`Allprepare` 不只是网格预处理，它同时定义了 case 的大量物理输入。

### 3. Allrun

`Allrun` 负责真正的计算流程，通常包含：

1. 准备 `25200` 时刻场文件
2. 准备辐射相关输入场
3. 并行执行 `faceAgglomerate`、`viewFactorsGen`、`solarRayTracingGen`
4. `decomposePar`
5. 并行运行 `microClimateFoam`
6. `reconstructPar`

## 对齐验证链

本项目有两条主要验证链。

### 1. 切片验证

对比 AOTI 与 OpenFOAM 的：

- `U`
- `T`
- `w`
- `RH`

主要脚本与产物：

- `scripts/compare_openfoam_envimet_10m.py`
- `analysis_*/compare_slices_*_summary.md`

### 2. 导出包验证

先把 OpenFOAM 结果导出成 AOTI 风格目录，再与 AOTI 参考包比较：

- atmosphere
- surface
- radiation

主要脚本与产物：

- `scripts/export_aoti_results.py`
- `scripts/compare_exported_aoti_fields.py`
- `exports/<time>/`
- `analysis_*/export_compare_<time>.md`

## 当前文档与记录

现在 `README.md` 是项目的唯一总入口文档。若要快速了解项目现状，建议配合下面这些文件一起看：

- [`case_config.env`](./case_config.env)
  - 当前运行开关、网格参数、时间窗口
- [`constant/case_inputs/README.md`](./constant/case_inputs/README.md)
  - 本地 case 输入文件的来源和含义
- `analysis_*`
  - 与 AOTI 的对齐分析结果
- `log.*`
  - 网格、辐射、求解器运行日志

## 建议阅读顺序

第一次接手这个项目时，推荐按下面顺序阅读：

1. 本文档
2. [`case_config.env`](./case_config.env)
3. [`Allprepare`](./Allprepare)
4. [`Allrun`](./Allrun)
5. `scripts/build_initial_fields.py`
6. `scripts/compare_openfoam_envimet_10m.py`
7. `scripts/export_aoti_results.py`
8. `microClimateFoam/urbanMicroclimateFoam.C`

## 一句话总结

`microClimate_v1` 是围绕 AOTI 目标工况建立的一套 OpenFOAM 12 多区域微气候对齐工程：它把参考数据导入、网格与区域生成、初始场构建、并行求解、AOTI 风格导出和误差评估整合在一个可反复迭代的项目里。
