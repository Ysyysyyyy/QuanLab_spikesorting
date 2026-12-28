# NeuroFlow Ephys (`neuroflow_ephys` / 多通道在体细胞外电生理尖峰脉冲分选套件)

[![Python 3.10–3.11](https://img.shields.io/badge/python-3.10%20%7C%203.11-blue.svg)](pyproject.toml)
[![SpikeInterface](https://img.shields.io/badge/SpikeInterface-%E2%89%A50.105.0-teal.svg)](https://github.com/SpikeInterface/spikeinterface)
[![Phy 2.1](https://img.shields.io/badge/Phy-2.1.0-orange.svg)](https://github.com/cortex-lab/phy)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **语言切换 (Language)**: [English (README.md)](README.md) | **简体中文 (当前)**

**v2.0.0 (`neuroflow_ephys`, CLI: `nf-ephys`)**：面向在体细胞外多通道电生理记录的模块化、支持 NAS 跨机迁移与数据库编排的尖峰脉冲分选（Spike Sorting）、MClust 无损迁移与 Phy 2.1 交互式核验套件，完整覆盖**高密度刚性硅探针**、**连续宽频微丝四极管**、**在线阈值截断切片（`.plx`）**以及 **MClust 4.4 历史归档数据**。

---

## 0. v2.0.0 (`neuroflow_ephys`) 核心升级

- **四层解耦架构**：
  1. **存储 / NAS 路径层**（`.env` / `core/paths.py`）：通过 `EPHYS_DATA_ROOT`、`EPHYS_OUTPUT_ROOT`、`EPHYS_SCRATCH_ROOT`、`EPHYS_CATALOG_DB` 实现基于相对路径的跨主机与实验室 NAS 无缝迁移。
  2. **纯计算核心包**（`src/neuroflow_ephys/`）：拆分 `config/`、`io/`、`probes/`、`preprocess/`、`sort/`、`postprocess/`、`export/`、`pipeline/`，以 Pydantic v2 (`PipelineConfig`) 与确定性 `param_hash()` 保障可复现性，并提供 `recipes/*.yaml` 标准配方。
  3. **本地 SQLModel 目录库**（`catalog/models.py`、`catalog/store.py`）：10 张核心表（`Lab`、`Subject`、`Session`、`ProbeInsertion`、`Recording`、`ParamSet`、`PreprocessingRun`、`SortingRun`、`Curation`、`UnitMetric`），支持 `nf-ephys catalog sync-phy` 与 `nf-ephys catalog rebuild`。
  4. **可选 DataJoint + Elements 关系层**（`catalog/dj_pipeline.py`、`docker/docker-compose.yml`）：支持 MySQL 8.0 与 `element-lab` / `element-animal` / `element-session`，并通过 `activate_pipeline()` 接入 `ProbeInsertion`、`Recording`、`ParamSet`、`SortingRun`。
- **连续分选管线升级**：
  - 新增 `highpass` / `bandpass` 滤波、`destripe`（IBL 空间去条纹）、`detect_and_remove_artifacts`（`saturation` / `envelope` + `artifact_method_kwargs`）、`bad_channel_method="auto"`（四极丝或 `<12` 通道自动选 `mad`，`>=12` 通道硅探针选 `coherence+psd`）、`max_bad_channel_fraction` 熔断器（`allow_high_bad_fraction`）及硅探针可选 DREDge 漂移校正（`--motion-preset`）。
  - **四极丝 Kilosort 4 独立隔离**：默认启用 `group_by_shank=True`，并将 KS4 参数自动锁定为 `whitening_range=4`、`nearest_chans=4`、`max_channel_distance=max(50, 2*pitch)`、`dmin=dminx=pitch`、`nblocks=0`、`do_CAR=False`、`do_correction=False`、`invert_sign=(detect_sign==1)`，同时过滤 `<2` 通道异常分组。
  - 新增官方 **SpyKING CIRCUS 2 (`spykingcircus2`)** 与 **Lupin (`lupin`)** 分选引擎，配合 `amplitude_scalings`、`l1` 模板相似度、`remove_redundant_units`、10× 单通道 `template_metrics`、全量 `quality_metrics`（含 `amplitude_median`、`noise_cutoff`、`sliding_rp_violation`、`isolation_distance`、`l_ratio`）、官方 `auto_merge`（导出 `auto_merge_suggestions.tsv` 与 `auto_merge_log.json`）及默认 `bombcell` 质控（`non_soma -> mua`、`sliding_rp_violation -> rp_contamination` 回退）；并同步修复 snippet/MClust 适配器传参及 SQLite `UnitMetric` 别名入库（`n_spikes`/`isi_violation_rate`）。
  - **Phy 内实时官方 `auto_merge_suggestions.tsv` 自动更新器（`InVivoCurationPlugin` / `Alt+P`）**：在 Phy 中执行任何原生或插件再分选/拆分/合并/撤销操作后，后台防抖线程（`1.5s`）与 `Ctrl+S` 保存自动增量重算真实均值模板（`raw_waveforms.npy` → `recording.dat` → `_phy_spikes_subset.waveforms.npy`），调用官方 `compute_merge_unit_groups` 实时原子更新 `auto_merge_suggestions.tsv`（缺失该文件的老数据也会在打开后自动补全生成）。
- **零回归遗产保护**：5 套切片/MClust 引擎（`src/neuroflow_ephys/engines/`）与 Phy 插件（`plugins/invivo_tetrode_plugins.py`）保持逐字节不变，通过适配器与 `scripts/` 兼容封装接入新体系。
- **全参数多线程并发桌面工作台 GUI**（`scripts/launch_gui.py`、`scripts/launch_gui.bat`、`nf-ephys gui`）：独立 PyQt5 工作台，完整暴露全部 12 个工具的所有自定义参数，支持多文件拖放批量并发队列、实时流式日志以及 Matplotlib 分选 QC 与 2D 探针 / `.plx` 体检可视化（已同步至 `v1.x` 分支与老分发包 `invivo_ephys_preprocessing.zip`）。
- **基于官方 ProbeInterface 的自定义 Tetrode 通道分组**（`--channel-groups`、`--channel-index-base`、`--probe-file`）：支持默认连续分组（`0,1,2,3 | 4,5,6,7 ...`）与任意非连续手工焊线分组（如 `1,2,4,5` 及 2–4 线残缺组），全面覆盖连续四极丝、4 套 `.plx` 片段引擎及桌面端可视化编组编辑器（可导出/复用官方 `.json`/`.prb` 文件）。
- **跨 Agent 工程规范**：新增 `AGENTS.md`、`CLAUDE.md` 与架构决策记录（`docs/adr/0001..0004.md`）；退役手工 `.zip` 打包，全面采用 `pip install -e .` 与 GitHub Releases（完整保留 `v1.0.0` 与 `v1.1.0` 标签）。

---

## 目录

- [1. 套件架构与管线选型决策矩阵](#1-套件架构与管线选型决策矩阵)
- [2. 物理模态与生物物理安全机制](#2-物理模态与生物物理安全机制)
- [3. 安装部署与依赖版本兼容策略](#3-安装部署与依赖版本兼容策略)
- [4. 刚性硅微针连续宽频分选 (`sort_silicon_probe.py`)](#4-刚性硅微针连续宽频分选-sort_silicon_probepy)
- [5. 离散微丝四极管连续宽频分选 (`sort_continuous_tetrode.py`)](#5-离散微丝四极管连续宽频分选-sort_continuous_tetrodepy)
- [6. 在线截断四极管切片分选（四大脚本变体全解）](#6-在线截断四极管切片分选四大脚本变体全解)
  - [6.1 核心物理机制与零失真保障](#61-核心物理机制与零失真保障)
  - [6.2 `sort_tetrode_snippets_ms5_aligned.py`（默认推荐主线）](#62-sort_tetrode_snippets_ms5_alignedpy默认推荐主线)
  - [6.3 `sort_tetrode_snippets_ms5_scheme1.py`（原生 MS5 Scheme 1）](#63-sort_tetrode_snippets_ms5_scheme1py原生-ms5-scheme-1)
  - [6.4 `sort_tetrode_snippets_waveclus3.py`（Wave_clus 3.0 + SPC）](#64-sort_tetrode_snippets_waveclus3pywave_clus-30--spc)
  - [6.5 `sort_tetrode_snippets.py`（严格四丝交集基线）](#65-sort_tetrode_snippetspy严格四丝交集基线)
- [7. MClust 4.4 → Phy 2.1.0 官方格式转换器 (`convert_mclust_to_phy.py`)](#7-mclust-44--phy-210-官方格式转换器-convert_mclust_to_phypy)
- [8. 辅助诊断与部署工具脚本](#8-辅助诊断与部署工具脚本)
- [9. Phy 2.1 交互式核验与九大全参数再分选插件 (`invivo_tetrode_plugins.py`)](#9-phy-21-交互式核验与九大全参数再分选插件-invivo_tetrode_pluginspy)
- [10. 输出数据结构与文件规格说明](#10-输出数据结构与文件规格说明)
- [11. 质控指标与生理学自动化分类标准](#11-质控指标与生理学自动化分类标准)
- [12. 学术引用、GitHub PR 协作与故障排查](#12-学术引用github-pr-协作与故障排查)

---

## 1. 套件架构与管线选型决策矩阵

### 仓库目录结构

```text
in_vivo_ephys_suite/
├── README.md                              # 英文主文档（GitHub 仓库首页）
├── README_CN.md                           # 简体中文完整文档（当前文件）
├── AGENTS.md                              # 跨 Agent 统一架构与维护规范
├── CLAUDE.md                              # 指向 AGENTS.md 的兼容入口
├── LICENSE                                # MIT 开源协议与第三方 GPL 组件声明
├── pyproject.toml                         # PEP 621 包定义（neuroflow-ephys, CLI: nf-ephys）
├── requirements.txt                       # 经实测锁定的 pip 依赖清单
├── environment.yml                        # 完整 Conda 虚拟环境配置文件
├── .env.example                           # NAS / 存储四根目录环境变量模板
├── CHANGELOG.md                           # 版本变更日志
├── CONTRIBUTING.md                        # GitHub 贡献与依赖升级 PR 规范
├── src/neuroflow_ephys/
│   ├── core/                              # 兼容垫片、日志、清单、四根目录路径解析
│   ├── config/                            # Pydantic v2 模型、param_hash()、YAML 加载
│   ├── io/, probes/, preprocess/          # 数据读取、探针构建、滤波/去条纹/伪迹剔除
│   ├── sort/, postprocess/, export/       # KS4/MS5/TDC2/SC2/Lupin、分析器、Phy 导出与钩子
│   ├── pipeline/                          # 统一管线调度器
│   ├── catalog/                           # 10 表 SQLModel SQLite 库 + DataJoint 管线层
│   ├── engines/                           # 受保护的逐字节不变切片/MClust 遗产引擎
│   └── cli.py                             # nf-ephys 命令（run, schema, catalog, sort-continuous, sort-snippets, convert-mclust, install-plugins）
├── scripts/                               # 向后兼容的 CLI 薄封装与 Phy 辅助工具
├── plugins/invivo_tetrode_plugins.py      # Phy 2.1.0 插件：9 大全参数再分选引擎 + 动态指标
├── recipes/                               # 标准 YAML 配方（四极管、硅探针、切片、MClust）
├── docker/                                # 无头计算 Dockerfile 与 DataJoint MySQL 8.0 编排
│   ├── Dockerfile                         # CPU/GPU nf-ephys 批处理分选镜像
│   └── docker-compose.yml                 # DataJoint MySQL 8.0 (`db`) + 可选 `runner` 服务
├── env/                                   # 拆分环境定义（env-core.yml, env-phy.yml）
├── tests/                                 # Pytest 测试集（配置路径、目录库、慢速端到端）
├── docs/                                  # SCRIPT_ITERATION_HISTORY.md + docs/adr/0001..0004.md
└── third_party/                           # wave_clus/, bin/klustakwik.exe, wTEMP.npz
```

### 管线选型快速决策矩阵

| 物理输入模态 | 数据格式 | 推荐脚本 | 核心算法与机制 | 核心输出 |
| :--- | :--- | :--- | :--- | :--- |
| **高密度刚性硅微针探针** | SpikeGLX, Open Ephys, Intan, Plexon, Binary | `sort_silicon_probe.py` | Kilosort 4 (`nblocks>=1`), MountainSort 5 (`1/2/3`), Tridesclous 2 (可选 DREDge) | `phy_export/` + `sorting_analyzer/` + `sorting_metadata.json` |
| **离散微丝四极管连续宽频** | Plexon WB, Intan, Neuralynx, Open Ephys, Binary | `sort_continuous_tetrode.py` | Kilosort 4 (`nblocks=0`, `templates_from_data=False`), MS5 (`1/2/3`), TDC2 (按 Shank 隔离) | Shank 隔离 `phy_export/` + `sorting_analyzer/` |
| **在线切片数据（主推默认）** | Plexon `.plx` (56 点 `TETSPK`) | `sort_tetrode_snippets_ms5_aligned.py` | Plan A 并集 + 5x `CubicSpline` 波谷对齐 + MS5 Scheme 1/3 + `SortingAnalyzer` | 物理 $\mu\text{V}$ Phy + 9 项 SI 扩展 + `alignment_diagnostics.tsv` |
| **在线切片数据（原生 Scheme 1）** | Plexon `.plx` (56 点 `TETSPK`) | `sort_tetrode_snippets_ms5_scheme1.py` | Plan A 并集 + 基线归零 + MS5 Scheme 1 | Phy + `si.NumpySorting` |
| **在线切片数据（Wave_clus 3.0）** | Plexon `.plx` (56 点 `TETSPK`) | `sort_tetrode_snippets_waveclus3.py` | Plan A 并集 + 4 层 Haar 小波 + MATLAB `cluster_64.exe` SPC | Phy + `waveclus_native_outputs/` (`times_*.mat`, 图表) |
| **在线切片数据（严格交集基线）** | Plexon `.plx` (56 点 `TETSPK`) | `sort_tetrode_snippets.py` | 四丝严格同时戳交集 `intersect1d` + MS5 核心 | 原始基线 Phy 工程 |
| **MClust 4.4 目录转 Phy 2.1.0** | `.ntt` + `FD/*.clu` / `.t64` (`-CluQual.mat`) + 可选 `.plx` | `convert_mclust_to_phy.py` | 按四极管自动混合识别人工核验与 `RunClustBatch`，`.plx` 头定标 + `SortingAnalyzer`/`export_to_phy` | 完整 Phy 2.1 + `L_Ratio` / `IsolationDistance` TSV |
| **Phy 核验与辅助工具** | `params.py`, `phy_export/`, `.plx` | `launch_phy.py`, `install_phy_plugins.py`, `invivo_tetrode_plugins.py`, `cache_phy_waveforms.py`, `check_plx_duration.py` | 9 大全参数 Qt5 再分选引擎 + 动态 `ClusterView` 生理指标 | 人工核验后 `good` / `mua` / `noise` |

---

## 2. 物理模态与生物物理安全机制

1. **刚性硅微针探针 (`sort_silicon_probe.py`)**：触点间距 $10\text{–}25\,\mu\text{m}$，单神经元电场跨 5–10 个位点，组织存在纵向相对漂移，必须开启连续漂移校正（Kilosort 4 `nblocks >= 1` 或 Tridesclous 2 `--tdc2-motion-correction`）。
2. **连续宽频微丝四极管 (`sort_continuous_tetrode.py`)**：4 根微丝绞合（间距 $25\,\mu\text{m}$），四极管束之间相距 $\ge 300\,\mu\text{m}$。脚本为每束分配独立 `shank_id` / `group`，**强制锁定 `nblocks = 0`** 并使用 Kilosort 4 内置通用模板（`templates_from_data=False`, `wTEMP.npz`），杜绝跨束误插值。
3. **在线硬件截断切片 (`sort_tetrode_snippets*.py`)**：仅保存离散 56 点波形，不存在连续背景电压时序 $V(t)$：
   - **零白化红线 (Zero-Whitening Guard)**：严禁对离散切片构造跨通道伪白化矩阵，`whitening_mat.npy` 严格为单位阵 $I$；
   - **物理微伏保真**：`templates.npy`、`amplitudes.npy` 与 `raw_waveforms.npy` 全程保留真实物理 $\mu\text{V}$ 量纲；
   - **预触发基线归零**：逐脉冲扣除触发前静息段中位数/均值，消除慢漂移；
   - **100% 脉冲保留**：未达标或子阈值事件路由至各四极管 `noise` 簇，便于在 Phy 中复核找回。
4. **MClust 4.4 → Phy 2.1.0 无损迁移 (`convert_mclust_to_phy.py`)**：支持同一目录下部分四极管已完成 MClust GUI 人工核验（`.t64`/`.t` + `-CluQual.mat`）、其余四极管保持 `RunClustBatch`（`FD/*.KKmat.*` + `FD/*.clu.*`）的混合目录，并能在 $< 2\,\text{ms}$ 内从同源 `.plx` 文件头恢复精确微伏增益与总时长。

---

## 3. 安装部署、多环境打包、Docker 容器与 NAS 存储指南

请根据工作站或集群条件选择部署方式。以下所有方式均提供统一的 `nf-ephys` 命令及向后兼容的 `python scripts/<脚本名>.py` 封装。

### 方案 A — Conda 单环境一键安装（`environment.yml`，桌面端最快上手）

```bash
git clone https://github.com/Ysyysyyyy/QuanLab_spikesorting.git
cd QuanLab_spikesorting
conda env create -f environment.yml
conda activate neurobiology_workflow
pip install -e . --no-deps --no-build-isolation
nf-ephys install-plugins
```

### 方案 B — Conda / Mamba 双环境拆分（长期维护推荐）

将现代计算环境（`ephys-core`：NumPy 2.x、SpikeInterface ≥ 0.106、Kilosort 4、NWB、Pynapple、DataJoint）与受 PyQt5 约束的交互界面环境（`ephys-phy`：NumPy < 2.0、Phy 2.1、`phylib`、`umap-learn`、`hdbscan`）彻底隔离，避免 GUI 依赖拖累分选算法升级：

```bash
# 1. 计算与脉冲分选环境
conda env create -f env/env-core.yml   # 或 mamba env create -f env/env-core.yml
conda activate ephys-core
pip install -e . --no-deps --no-build-isolation

# 2. Phy 2.1 人工核验 GUI 环境
conda env create -f env/env-phy.yml
conda activate ephys-phy
python scripts/install_phy_plugins.py
```

跨环境标准协同流程：

```bash
# 在 ephys-core 中执行分选
conda activate ephys-core
nf-ephys run recipes/continuous_tetrode_ms5.yaml --set input.data_path=sub-M01/ses-01/rec.rhd --set export.output_dir=sub-M01/ses-01/ms5

# 在 ephys-phy 中打开 Phy 核验（自动读取 phy_export/params.py 中的便携相对路径 dat_path）
conda activate ephys-phy
python scripts/launch_phy.py "<EPHYS_OUTPUT_ROOT>/sub-M01/ses-01/ms5/phy_export/params.py"

# 核验完成后在 ephys-core 中回写 SQLModel 目录库
conda activate ephys-core
nf-ephys catalog sync-phy --run-id <RUN_ID> --phy-dir "<EPHYS_OUTPUT_ROOT>/sub-M01/ses-01/ms5/phy_export"
```

### 方案 C — `pip` / `uv` 轻量虚拟环境与离线 `conda-pack` 迁移

[`pyproject.toml`](pyproject.toml) 按功能拆分了可选依赖组：`[catalog]`、`[datajoint]`、`[ks4]`、`[nwb]`、`[bci]`、`[phy]` 与 `[dev]`。使用 [`uv`](https://docs.astral.sh/uv/) 可快速构建虚拟环境：

```bash
uv venv --python 3.11 .venv
# Linux/macOS: source .venv/bin/activate  |  Windows PowerShell: .venv\Scripts\Activate.ps1
uv pip install torch --index-url https://download.pytorch.org/whl/cu121
uv pip install -e ".[catalog,ks4,nwb,bci,phy]"
```

若实验室工作站**完全断网**，可在联网机器用 `conda-pack` 整包打包迁移：

```bash
conda install -c conda-forge conda-pack -y
conda pack -n ephys-core -o ephys-core.tar.gz
# 拷贝至离线实验室工作站后解压激活：
mkdir -p ephys-core && tar -xzf ephys-core.tar.gz -C ephys-core
./ephys-core/bin/conda-unpack
```

### 方案 D — Docker / Docker Compose 与集群 Apptainer/Singularity

[`docker/Dockerfile`](docker/Dockerfile) 用于构建无头（Headless）CPU/GPU 批处理分选镜像（`nf-ephys`），[`docker/docker-compose.yml`](docker/docker-compose.yml) 提供 DataJoint MySQL 8.0 服务（`db`）以及可选 `runner` 服务。

> [!NOTE]
> Phy 2.1 Qt5 图形界面仍在宿主机（`ephys-phy`）运行；容器导出的 `phy_export/params.py` 使用便携相对路径 `dat_path`，宿主机可直接打开。`docker/Dockerfile` 已完成本地语法核验，因当前开发机未安装 Docker，待在已安装 Docker 的主机上执行首次 `docker build` 实测。

```bash
# 1. 仅启动 DataJoint MySQL 8.0（默认服务）
docker compose -f docker/docker-compose.yml up -d

# 2. 构建并运行 CPU 无头分选容器
docker build -t neuroflow-ephys:cpu -f docker/Dockerfile .
docker run --rm \
  -v /mnt/nas/raw_ephys:/data/raw:ro \
  -v /mnt/nas/sorted_ephys:/data/sorted \
  -v /nvme/scratch:/data/scratch \
  -v /local/nf_catalog:/data/catalog \
  neuroflow-ephys:cpu run recipes/continuous_tetrode_ms5.yaml \
  --set input.data_path=sub-M01/ses-01/rec.rhd \
  --set export.output_dir=sub-M01/ses-01/ms5

# 3. 构建并运行 NVIDIA GPU 镜像（支持 Kilosort 4）
docker build -t neuroflow-ephys:gpu -f docker/Dockerfile \
  --build-arg BASE_IMAGE=pytorch/pytorch:2.4.1-cuda12.4-cudnn9-runtime \
  --build-arg INSTALL_EXTRAS=catalog,ks4,nwb,bci .
docker run --rm --gpus all \
  -v /mnt/nas/raw_ephys:/data/raw:ro \
  -v /mnt/nas/sorted_ephys:/data/sorted \
  -v /nvme/scratch:/data/scratch \
  -v /local/nf_catalog:/data/catalog \
  neuroflow-ephys:gpu run recipes/continuous_silicon_ks4.yaml \
  --set input.data_path=sub-M01/ses-01/ap.bin \
  --set export.output_dir=sub-M01/ses-01/ks4

# 4. 或通过 Compose runner profile 联动 MySQL 8.0 运行
docker compose -f docker/docker-compose.yml --profile runner run --rm runner \
  run recipes/continuous_tetrode_ms5.yaml \
  --set input.data_path=sub-M01/ses-01/rec.rhd \
  --set export.output_dir=sub-M01/ses-01/ms5

# 5. 超算 / 课题组集群（无 Docker 守护进程时转 Apptainer / Singularity）
apptainer build neuroflow_ephys.sif docker-daemon://neuroflow-ephys:gpu
apptainer exec --nv \
  --bind /mnt/nas/raw:/data/raw:ro,/mnt/nas/sorted:/data/sorted,/nvme/scratch:/data/scratch \
  neuroflow_ephys.sif nf-ephys run recipes/continuous_silicon_ks4.yaml
```

### NAS 四根目录存储、离线远程工作流与回实验室验收清单

将 [`.env.example`](.env.example) 复制为 `.env`（已被 `.gitignore` 忽略），按主机路径配置四根目录：

| 变量名 | 职责 | 推荐落盘位置 |
| :--- | :--- | :--- |
| `EPHYS_DATA_ROOT` | 只读原始记录目录 | 实验室 NAS SMB/NFS（Windows：`Z:\raw_ephys` 或 `\\NAS\share\raw_ephys`；Linux：`/mnt/nas/raw_ephys`） |
| `EPHYS_OUTPUT_ROOT` | 归档 `phy_export/`、`sorting_analyzer/`、`run_manifest.json` | 实验室 NAS 或工作站归档盘（`Y:\sorted_ephys` / `/mnt/nas/sorted_ephys`） |
| `EPHYS_SCRATCH_ROOT` | 高 IOPS `preprocessed_cache/` 与分选临时目录 | **必须放在本地 NVMe SSD**（严禁跨网 SMB 读写内存映射） |
| `EPHYS_CATALOG_DB` | 本地 SQLite 元数据目录库 | **必须放在本地 SSD**（严禁放 SMB/NAS，防止文件锁损坏） |
| `DJ_HOST`, `DJ_PORT`, `DJ_USER`, `DJ_PASS`, `DATABASE_PREFIX` | 可选 DataJoint MySQL 8.0 连接参数 | 默认 `127.0.0.1:3306`、前缀 `nf_` |

- **离线 / 不在实验室时的本地工作流**：将 `.env` 指向本地目录（`./data_raw`、`./data_sorted`、`./data_scratch`、`./catalog.sqlite`）。因为 `run_manifest.json` 中仅保存相对路径（`raw_rel_path`、`output_rel_path`），回到实验室将结果同步至 NAS 后，只需修改 `.env` 中的 `EPHYS_OUTPUT_ROOT` 并执行 `nf-ephys catalog rebuild`，即可在任意工作站零损重建完整目录库。
- **`.env` 加载说明**：`nf-ephys run` 支持 `--env-file <路径>` 显式指定配置文件；`nf-ephys catalog ...` 默认从当前工作目录 `.env` 或进程环境变量读取配置。
- **回实验室真实数据验收清单**：
  1. 连续四极管：`nf-ephys run recipes/continuous_tetrode_ms5.yaml --set input.data_path=<相对路径> --set sorter.detect_sign=0` 与 `recipes/continuous_tetrode_lupin.yaml`。
  2. 硅探针：`recipes/continuous_silicon_ks4.yaml` 与 `recipes/continuous_silicon_sc2.yaml`。
  3. 在线 `.plx` 切片与 MClust 4.4：`recipes/snippet_tetrode_ms5_aligned.yaml` 与 `recipes/mclust_import.yaml`。
  4. 目录库完整闭环：`nf-ephys catalog list` → `python scripts/launch_phy.py <phy_export>/params.py` → `nf-ephys catalog sync-phy --run-id <RUN_ID>` → `nf-ephys catalog rebuild`。
  5. 长时程实测质控复核：在多分钟真实记录上检查 `amplitude_scalings`、`amplitude_cutoff` 与 `presence_ratio`（60 s 统计窗；短于 60 s 的合成测试出现窗长告警属正常现象）。
  6. 下游生态互通：通过相对路径 `run_manifest.json` 与 `phy_export/` 向流形分析、空间解码及行为学插件包提供标准化输出。

### 环境自检

```bash
python -c "import torch, spikeinterface as si, mountainsort5, phylib; print('CUDA:', torch.cuda.is_available(), '| SI:', si.__version__, '| NumPy:', __import__('numpy').__version__)"
```

### 依赖锁定与上游冲突规避说明

- `numpy>=1.24.0,<2.0.0`（单环境与 `env-phy.yml`）：`numba` 与 `spikeinterface==0.105.x` 的 `np.argsort(..., stable=True)` 存在 NumPy 1.x/2.x 边界差异；`neuroflow_ephys.core.compat.si_numpy1_from_samples_compat()` 以懒加载上下文垫片方式兼容 `NumpySorting.from_samples_and_labels` 与 `NpzSortingExtractor.write_sorting`，确保 `mountainsort5` 与 `tridesclous2` 在 NumPy 1.26.x 上零报错运行。
- `zarr>=2.16.0,<3.0.0`：SpikeInterface `0.105` 在 `zarr>=3.0` 环境下写入 `templates.zarr` 会触发 `NotImplementedError`；本套件调用 `tridesclous2` 时默认设置 `"save_array": False`，即使环境中安装了 `zarr 3.x` 也能稳定完成分选与最终导出。

---

## 4. 刚性硅微针连续宽频分选 (`sort_silicon_probe.py`)

标准 7 阶段流程：`load_raw_recording` → `create_silicon_probe` → 带通滤波 (300–6000 Hz) + `detect_bad_channels` + 全局 CMR → **Kilosort 4 / MountainSort 5 / Tridesclous 2** → `SortingAnalyzer` (`binary_folder`) → 生理学自动质控 → `export_to_phy` + `sorting_metadata.json`。

### 三大引擎完整运行命令

#### 1. Kilosort 4（GPU，支持刚体/非刚体漂移校正）
```powershell
python scripts/sort_silicon_probe.py `
  --data-path "D:\data\silicon_probe.bin" `
  --output-dir "D:\data\phy_silicon_ks4" `
  --data-format binary `
  --n-channels 64 `
  --probe-type linear `
  --probe-pitch 20.0 `
  --sorter kilosort4 `
  --nblocks 1 `
  --sampling-frequency 30000.0
```

#### 2. MountainSort 5（CPU，支持 Scheme 1 / 2 / 3）
```powershell
python scripts/sort_silicon_probe.py `
  --data-path "D:\data\spikeglx_ap_folder" `
  --output-dir "D:\data\phy_silicon_ms5" `
  --data-format spikeglx `
  --probe-type staggered `
  --probe-pitch 20.0 `
  --sorter mountainsort5 `
  --ms5-scheme 2 `
  --detect-threshold 5.5
```

#### 3. Tridesclous 2（CPU SVD + Peeler，支持可选 DREDge 漂移校正）
```powershell
python scripts/sort_silicon_probe.py `
  --data-path "D:\data\silicon_probe.bin" `
  --output-dir "D:\data\phy_silicon_tdc2" `
  --data-format binary `
  --n-channels 64 `
  --probe-type linear `
  --probe-pitch 20.0 `
  --sorter tridesclous2 `
  --detect-threshold 5.0 `
  --tdc2-peak-sign neg `
  --tdc2-motion-correction `
  --tdc2-motion-preset dredge_fast `
  --tdc2-n-peaks-per-channel 5000 `
  --tdc2-min-firing-rate 0.1 `
  --sampling-frequency 30000.0
```

### 全量参数详解 (`sort_silicon_probe.py`)

#### 数据读取、并行运行时与探针几何
| 参数 | 默认值 | 可选值 / 类型 | 参数含义与物理作用 |
| :--- | :--- | :--- | :--- |
| `--data-path` | 必填 | `str` | 连续宽频原始文件或文件夹路径。 |
| `--output-dir` | `./silicon_sorted_results` | `str` | 输出目录（含 `phy_export/`、`sorting_analyzer/`、`sorting_summary_table.tsv`、`sorting_metadata.json`）。 |
| `--data-format` | `auto` | `str` | 数据格式：`auto`, `spikeglx`, `openephys`, `intan_rhd`, `intan_rhs`, `plexon`, `plexon2`, `neuralynx`, `binary`, `binary_folder`。 |
| `--n-channels` | `None` | `int` | 通道总数（仅 `--data-format binary` 时必需）。 |
| `--sampling-frequency` | `None` | `float` | 采样率 Hz（仅 `--data-format binary` 时必需）。 |
| `--stream-id` | `None` | `str` | 多流数据流的 `stream_id`（如 Intan `'0'`、SpikeGLX `'imec0.ap'`）。 |
| `--binary-dtype` | `int16` | `str` | 二进制文件采样数据类型（如 `int16`、`uint16`、`float32`）。 |
| `--gain-to-uv` | `None` | `float` | 二进制文件微伏缩放系数（自动配置 `offset_to_uV=0.0`，使 `template_metrics` 以 $\mu\text{V}$ 计算）。 |
| `--start-sec` / `--end-sec` | `None` | `float` | 可选截取时间区间（秒），通过 `rec.frame_slice(...)` 快速测试长时程片段。 |
| `--n-jobs` | `1` | `int` | SpikeInterface 全局并行进程数（`si.set_global_job_kwargs`，`-1` 表示使用全部核心）。 |
| `--chunk-duration` | `1s` | `str` | 并行分块大小。 |
| `--probe-type` | `linear` | `linear`, `staggered` | 内置硅探针几何布局（单列线性或双列交错）。 |
| `--probe-pitch` | `20.0` | `float` | 垂直相邻触点物理间距（$\mu\text{m}$）。 |
| `--probe-file` | `None` | `str` | 可选自定义 ProbeInterface `.json` 或 `.prb` 探针文件（覆盖 `--probe-type`）。 |

#### 预处理与分选引擎参数
| 参数 | 默认值 | 可选值 / 类型 | 参数含义与物理作用 |
| :--- | :--- | :--- | :--- |
| `--freq-min` / `--freq-max` | `300.0` / `6000.0` | `float` | `si.bandpass_filter` 带通滤波截止频率（Hz）。 |
| `--notch-freq` / `--notch-q` | `None` / `30.0` | `float` | 可选工频陷波频率（如 `50` 或 `60` Hz）及品质因数 Q（`si.notch_filter`）。 |
| `--apply-phase-shift` | `False` | flag | 当记录含 `inter_sample_shift` 属性时执行 `si.phase_shift` 采样时间偏斜校正。 |
| `--skip-bad-channel-detection` | `False` | flag | 跳过自动 `si.detect_bad_channels` 坏通道筛查。 |
| `--remove-channels` | `None` | `str` | 逗号分隔的通道 ID 或 0-based 序号，在参考前手动剔除已知坏通道。 |
| `--car-mode` | `global` | `global`, `local`, `none` | 公共参考模式（`si.common_reference`）。 |
| `--car-operator` | `median` | `median`, `average` | 公共参考算子。 |
| `--cache-preprocessed` | `False` | flag | 分选前将预处理信号缓存至 `preprocessed_cache/`（3 小时以上多段 RHD 强烈推荐）。 |
| `--sorter` | `kilosort4` | `kilosort4`, `mountainsort5`, `tridesclous2` | 分选算法引擎。 |
| `--nblocks` | `1` | `int` | Kilosort 4 漂移校正块数（`1` = 刚体漂移，`5` = 非刚体漂移）。 |
| `--ks4-th-universal` / `--ks4-th-learned` | `9.0` / `8.0` | `float` | Kilosort 4 通用模板与学习模板检测阈值。 |
| `--ks4-batch-size` | `60000` | `int` | Kilosort 4 每批处理采样点数。 |
| `--ks4-dmin` / `--ks4-artifact-threshold` | `None` | `float` | 可选 Kilosort 4 垂直模板间距（$\mu\text{m}$）与伪迹截幅阈值。 |
| `--ks4-templates-from-data` | `True` | `--ks4-templates-from-data` / `--no-ks4-templates-from-data` | 是否从数据中估计通用模板（硅探针默认 `True`）。 |
| `--ms5-scheme` | `2` | `1`, `2`, `3` | MountainSort 5 方案（`1` 全量，`2` 分类器训练，`3` 时间块漂移追踪）。 |
| `--detect-sign` | `-1` | `-1`, `0`, `1` | MS5/TDC2 检测极性（`-1` 仅负向波谷，`0` 正负双向/含倒置波形，`1` 仅正向波峰）。 |
| `--detect-threshold` | `None` | `float` | 阈值倍数（MAD $\sigma$）；留空时 MS5 默认 `5.5`，TDC2 默认 `5.0`。 |
| `--ms5-detect-time-radius-ms` | `0.5` | `float` | MountainSort 5 时间去重半径（ms）。 |
| `--ms5-npca-per-channel` / `--ms5-npca-per-subdivision` | `3` / `10` | `int` | MountainSort 5 单通道 PCA 维数与 IsoSplit 子空间维数。 |
| `--ms5-scheme3-block-duration-sec` | `1800` | `int` | MountainSort 5 Scheme 3 时间分块时长（秒）。 |
| `--tdc2-peak-sign` | `None` | `neg`, `pos`, `both` | 显式覆盖 Tridesclous 2 检测极性（留空时由 `--detect-sign` 自动映射）。 |
| `--tdc2-motion-correction` | `False` | flag | 启用 Tridesclous 2 内置 DREDge 组织漂移校正（自动改用未全局 CMR 的干净通道流并由 TDC2 内部预处理）。 |
| `--tdc2-motion-preset` | `dredge_fast` | `str` | 启用 `--tdc2-motion-correction` 时使用的 DREDge 预设。 |
| `--tdc2-n-peaks-per-channel` | `5000` | `int` | Tridesclous 2 每通道用于 SVD 聚类的最大峰值抽样数。 |
| `--tdc2-min-firing-rate` | `0.1` | `float` | Tridesclous 2 保留单元的最低平均放电率（Hz）。 |

#### 后处理、质量筛选与 Phy 导出控制
| 参数 | 默认值 | 可选值 / 类型 | 参数含义与物理作用 |
| :--- | :--- | :--- | :--- |
| `--remove-duplicated-spikes` | `False` | flag | 分选后执行官方 `si.remove_duplicated_spikes(..., method="keep_first")`。 |
| `--duplicate-censored-ms` | `0.3` | `float` | `--remove-duplicated-spikes` 的不应期去重窗口（ms）。 |
| `--max-spikes-per-unit` | `300` | `int` | `random_spikes` / 波形 / PCA 每单元最大抽样数。 |
| `--qc-max-isi` / `--qc-max-amp-cutoff` | `0.5` / `0.1` | `float` | 自动判定 `good` 单单元的 ISI 违例率上限与幅值截断上限。 |
| `--qc-min-presence` / `--qc-min-snr` | `0.8` / `2.0` | `float` | 自动判定 `good` 单单元的存在率下限与信噪比下限。 |
| `--no-apply-auto-groups` | `False` | flag | 将 Phy `cluster_group.tsv` 保持为 `unsorted`（仍会在 `curation_report.csv` 与 `sorting_summary_table.tsv` 保存自动质控结果）。 |
| `--no-copy-binary` | `False` | flag | 不复制 `recording.dat` 至 `phy_export/`（大幅节省长时程录音磁盘空间）。 |
| `--no-waveforms` | `False` | flag | 不导出 `_phy_spikes_subset.*` 单次波形叠加缓存。 |

> **正相/倒置波形提示**：若记录中存在正相或倒置脉冲，推荐使用 **MountainSort 5（`--detect-sign 0`）** 或 **Kilosort 4**；SpikeInterface `0.105.4` 的 `tridesclous2` 内部 `MatchedFilteringPeakDetector` 会断言模板原型为负向峰值（`prototype[nbefore] < 0`），建议配合默认 `--detect-sign -1` 使用。

---

## 5. 离散微丝四极管连续宽频分选 (`sort_continuous_tetrode.py`)

自动按每 4 通道构建独立 `shank_id`（束内 `--probe-pitch` 默认 $25\,\mu\text{m}$，束间 `--inter-tetrode-spacing` 默认 $300\,\mu\text{m}$），Kilosort 4 强制锁定 `nblocks=0`、`do_CAR=False` 与 `templates_from_data=False`（`wTEMP.npz`），MountainSort 5 与 Tridesclous 2 通过 `si.run_sorter_by_property(..., grouping_property="group")` 严格按四极管物理隔离运行。

### 三大引擎完整运行命令

```powershell
# Kilosort 4 (nblocks=0, wTEMP.npz)
python scripts/sort_continuous_tetrode.py `
  --data-path "E:\data\continuous_tetrode.plx" `
  --output-dir "E:\data\phy_cont_ks4" `
  --data-format plexon `
  --n-channels 64 `
  --probe-pitch 25.0 `
  --inter-tetrode-spacing 300.0 `
  --sorter kilosort4 `
  --sampling-frequency 40000.0

# MountainSort 5 (按组隔离运行, 双向极性检测 + 预处理缓存)
python scripts/sort_continuous_tetrode.py `
  --data-path "E:\data\continuous_tetrode.plx" `
  --output-dir "E:\data\phy_cont_ms5" `
  --data-format plexon `
  --sorter mountainsort5 `
  --ms5-scheme 1 `
  --detect-sign 0 `
  --cache-preprocessed

# Tridesclous 2 (按组隔离运行, CPU SVD + Peeler)
python scripts/sort_continuous_tetrode.py `
  --data-path "E:\data\continuous_tetrode.plx" `
  --output-dir "E:\data\phy_cont_tdc2" `
  --data-format plexon `
  --sorter tridesclous2
```

### 全量参数详解 (`sort_continuous_tetrode.py`)

`sort_continuous_tetrode.py` 完整支持第 4 节中列出的数据读取/并行、预处理（`--freq-min`/`--freq-max`、`--notch-freq`、`--apply-phase-shift`、`--skip-bad-channel-detection`、`--remove-channels`、`--car-mode`/`--car-operator`、`--cache-preprocessed`）、KS4/MS5/TDC2 引擎参数与后处理/质控/Phy 导出参数，以下为四极管专属几何与默认值差异：

| 参数 | 默认值 | 可选值 / 类型 | 参数含义与物理作用 |
| :--- | :--- | :--- | :--- |
| `--output-dir` | `./continuous_tetrode_results` | `str` | 输出目录（含 `phy_export/`、`sorting_analyzer/`、`sorting_summary_table.tsv`、`sorting_metadata.json`）。 |
| `--n-channels` | `None` | `int` | 总通道数（未传 `--probe-file` 时必须为 4 的倍数；`binary` 格式必需）。 |
| `--probe-pitch` | `25.0` | `float` | 同一四极管束内 4 根微丝的物理间距（$\mu\text{m}$）。 |
| `--inter-tetrode-spacing` | `300.0` | `float` | 不同四极管束之间的物理间距（$\mu\text{m}$）。 |
| `--probe-file` | `None` | `str` | 可选自定义 ProbeInterface `.json` 或 `.prb` 探针文件（用于非标准通道映射转接板）。 |
| `--ms5-scheme` | `1` | `1`, `2`, `3` | MountainSort 5 方案（`1` 无抽样精确聚类，四极管推荐；`2` 分类器训练；`3` 分块漂移追踪）。 |
| `--ks4-templates-from-data` | `False` | `--ks4-templates-from-data` / `--no-ks4-templates-from-data` | 是否从数据中估计模板（四极管默认 `False` 使用内置 `wTEMP.npz`，避免跨独立四极管间距的二维卷积崩溃）。 |
| `--tdc2-peak-sign` | `None` | `neg`, `pos`, `both` | 显式覆盖 Tridesclous 2 检测极性（默认由 `--detect-sign` 自动映射）。 |
| `--tdc2-n-peaks-per-channel` | `5000` | `int` | Tridesclous 2 每通道用于 SVD 聚类的最大峰值抽样数。 |
| `--tdc2-min-firing-rate` | `0.1` | `float` | Tridesclous 2 保留单元的最低平均放电率（Hz）。 |

> **Phy `sh` 列、0-based ID 对齐与 `ch` 排序提示**：`sort_continuous_tetrode.py` 与 `sort_silicon_probe.py` 均通过 `cluster_si_unit_ids.tsv` 严格对齐 0-based `cluster_id` 写出 `cluster_group.tsv`，自动导出 `channel_shanks.npy` 使 `sh` 列正确显示 `0..N-1`，计算 `template_similarity` + `template_metrics` + `correlograms`，在 `copy_binary=True` 时使用相对路径 `recording.dat`，并在导出后调用 `phylib.io.model.load_model` 自动验真；另外 Phy 的 `ch` 列按字符串字典序排序（`'60'` 会排在 `'7'` 前），建议点击 **`depth`** 列按电极物理顺序排序。

---

## 6. 在线截断四极管切片分选（四大脚本变体全解）

### 6.1 核心物理机制与零失真保障
1. **Plan A 时窗容差并集融合 (`--tolerance-samples`, 默认 `6` ticks = $150\,\mu\text{s}$ @ 40 kHz)**：对四根微丝异步触发事件做时窗并集对齐，100% 保留所有原始触发切片；
2. **预触发基线归零 (`--subtract-baseline`, 默认 `True`)**：扣除触发前静息段基线，消除慢直流漂移；
3. **零白化红线**：离散切片不计算伪白化矩阵，`whitening_mat.npy` 严格为单位阵 $I$；
4. **可选组内 CMR (`--apply-car`, 默认 `False`)**：默认关闭以保护四丝真实物理幅值。

---

### 6.2 `sort_tetrode_snippets_ms5_aligned.py`（默认推荐主线）

集成了 5 倍 `CubicSpline` 亚采样波谷对齐（`taper` 边界平滑衰减）、**4 大零 MATLAB 官方聚类后端**（`--cluster-engine`：`isosplit6` / `klustakwik` / `hdbscan` / `waveclus3_spc`）、核心时窗 PCA（`--feature-window-ms "-0.25,0.65"`）、死丝屏蔽、极端幅度/削顶与可选跨四极管同步伪影隔离（100% 保留原始事件至各四极管 Cluster 0 `noise`）、官方 `find_duplicated_spikes` 去重、MS5 Scheme 3 跨块漂移追踪、完整官方无连续流稀疏 `SortingAnalyzer`（全套 `quality_metrics` + 10× `template_metrics` + `noise_levels` + `spike_amplitudes`）、官方 `auto_merge`（导出 `auto_merge_suggestions.tsv` 并直通 Phy `Alt+P`）以及官方 Bombcell/Threshold/UnitRefine 自动 QC（`--curation-method`）。

```powershell
python scripts/sort_tetrode_snippets_ms5_aligned.py `
  --data-path "E:\data\recording.plx" `
  --output-dir "E:\data\phy_ms5_aligned" `
  --n-channels 64 `
  --block-duration-sec 1800 `
  --scheme3-memory-blocks 2 `
  --large-cluster-classifier knn `
  --max-threads 4
```

<details>
<summary><strong>点击展开：<code>sort_tetrode_snippets_ms5_aligned.py</code> CLI 参数表</strong></summary>

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--data-path` | 必填 | Plexon `.plx` 切片文件路径。 |
| `--output-dir` | `./tetrode_ms5_aligned_results` | Phy 输出目录。 |
| `--n-channels` | `64` | 总通道数（4 的倍数）。 |
| `--tetrodes` | `None` | 可选 1-based 四极管子集（如 `'1,2'` 或 `'1-4'`）。 |
| `--probe-pitch` | `25.0` | ProbeInterface/Phy 布局的束内微丝间距（$\mu\text{m}$）。 |
| `--npca-per-channel` | `3` | 每根微丝保留 PCA 维数（$3\times 4 = 12\text{D}$）。 |
| `--npca-per-subdivision` | `10` | MS5 `isosplit6` 每次二分使用的 PCA 维数。 |
| `--detect-threshold-sigma` | `0.0` | 基线 MAD 噪声倍数门控（`>0` 时亚阈值脉冲路由至各四极管 `noise`）。 |
| `--min-amplitude-uv` | `None` | 显式峰峰值 $\mu\text{V}$ 门限（若设置则覆盖 `--detect-threshold-sigma`）。 |
| `--detect-sign` | `-1` | 检测极性（`-1` 负向波谷，`0` 双向 `|v|`，`1` 正向波峰）。 |
| `--waveform-samples-per-cluster` | `500` | 供 `SortingAnalyzer`/Phy 使用的每簇抽样波形数（`<=0` 导出全量）。 |
| `--all-waveforms` | `False` | 向 `_phy_spikes_subset.*` 导出 100% 全量波形云。 |
| `--align-target-sample` | `None` | 对齐目标波谷点索引（默认自动 `PreThr + 1`，56 点 PLX 为 `17`）。 |
| `--align-search-left` | `4` | 围绕 `PreThr` 向左搜索主波谷点数。 |
| `--align-search-right` | `8` | 围绕 `PreThr` 向右搜索主波谷点数（防晚期爆发劫持）。 |
| `--align-oversample` | `5` | `CubicSpline` 亚采样倍频因子（5 倍 = 0.2 样本精度）。 |
| `--edge-pad-mode` | `taper` | 平移边缘补齐策略：`taper`（余弦回归 0 基线）、`edge`、`roll`、`zero`。 |
| `--max-template-shift` | `6` | Stage 2 MS5 模板/波峰对齐最大允许移位帧数。 |
| `--skip-alignment` | `False` | 同时禁用 Stage 1 样条对齐与 Stage 2 MS5 对齐。 |
| `--skip-stage1-alignment` | `False` | 仅跳过 Stage 1 样条对齐（保留 Stage 2 MS5 对齐）。 |
| `--save-full-waveforms` | `False` | 额外保存 100% 物理 $\mu\text{V}$ 波形至 `raw_waveforms.npy`。 |
| `--apply-auto-groups` / `--no-apply-auto-groups` | `True` | 自动写入 `good`/`mua`/`noise` 至 `cluster_group.tsv`。 |
| `--subtract-baseline` / `--no-subtract-baseline` | `True` | 逐脉冲扣除触发前基线中位数（`0..PreThr`）。 |
| `--recording-duration-sec` | `None` | 显式指定记录总时长（秒）。 |
| `--tolerance-samples` | `6` | Plan A 四丝并集时窗容差（ticks）。 |
| `--apply-car` / `--no-apply-car` | `False` | 可选四极管内 4 丝 SpikeInterface CAR/CMR（默认关闭）。 |
| `--car-operator` | `median` | 启用 `--apply-car` 时的算子（`median`, `average`）。 |
| `--online-car-groups` | `None` | 声明采集前硬件在线 CAR 通道分组（如 `'1-32;33-64'`）。 |
| `--block-duration-sec` | `1800.0` | MS5 Scheme 3 漂移追踪分块时长（秒，`0` 表示单块）。 |
| `--classifier-max-snippets` | `200` | 送入官方 `SnippetClassifier` 的每单元最大代表波形原型数。 |
| `--scheme3-memory-blocks` | `1` | Scheme 3 历史活跃原型记忆块数（`1` 严格官方上一块；`>1` 跨块续接；`0` 全记录记忆）。 |
| `--large-cluster-classifier` | `knn` | 块内超过 `--max-cluster-samples` 时的扩展分类器：`knn` 或 `ms5`。 |
| `--normalize-wires` / `--no-normalize-wires` | `True` | 仅在聚类特征空间按各丝 MAD 归一化（Phy 导出保持真实 $\mu\text{V}$）。 |
| `--max-cluster-samples` | `300000` | 原生 `isosplit6` 直接聚类的最大脉冲数上限。 |
| `--max-threads` | `None` | 限制 BLAS/OpenMP/KNN 最大线程数。 |
| `--random-seed` | `42` | 可复现随机种子。 |
| `--cluster-engine` | `isosplit6` | 零 MATLAB 聚类后端：`isosplit6`、`klustakwik`、`hdbscan`、`waveclus3_spc`。 |
| `--feature-window-ms` | `-0.25,0.65` | 围绕对齐波谷的聚类核心时窗（ms，`none` 使用全长波形）。 |
| `--artifact-mad-sigma` | `12.0` | 极端高幅伪影 MAD 倍数阈值（带 >=500 uV 保护下限，PCA 前路由至 Cluster 0 `noise`）。 |
| `--artifact-max-uv` | `None` | 显式峰值 uV 硬上限（超出部分在 PCA 前路由至 Cluster 0 `noise`）。 |
| `--remove-sync-artifacts` | `False` | 跨四极管同步咀嚼/运动伪影隔离（默认关闭以保护海马 SWR 爆发）。 |
| `--remove-duplicated-spikes` | `False` | 通过官方 `find_duplicated_spikes` 将 `<0.3 ms` 重复脉冲路由至 Cluster 0 `noise`。 |
| `--auto-merge-mode` | `suggest` | 官方 SI `compute_merge_unit_groups` 模式（`suggest`、`none`、`temporal_splits`、`similarity_correlograms`、`x_contaminations`、`both`）。 |
| `--curation-method` | `bombcell` | 官方 SI 自动质控标签器（`bombcell`、`threshold`、`unitrefine`、`none`）。 |
| `--qc-preset` | `allen` | 当 `--curation-method threshold` 时的预设（`allen`、`ibl`、`custom`）。 |

</details>

---

### 6.3 `sort_tetrode_snippets_ms5_scheme1.py`（原生 MS5 Scheme 1）

```powershell
python scripts/sort_tetrode_snippets_ms5_scheme1.py `
  --data-path "E:\data\recording.plx" `
  --output-dir "E:\data\phy_ms5_scheme1" `
  --n-channels 64 `
  --tolerance-samples 6 `
  --max-threads 4
```

<details>
<summary><strong>点击展开：<code>sort_tetrode_snippets_ms5_scheme1.py</code> 全部 21 项 CLI 参数表</strong></summary>

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--data-path` | 必填 | Plexon `.plx` 文件路径。 |
| `--output-dir` | `./tetrode_sorted_results` | 输出 Phy 目录。 |
| `--n-channels` | `64` | 总通道数。 |
| `--probe-pitch` | `25.0` | Phy 2D 布局四极管触点间距（$\mu\text{m}$）。 |
| `--npca-per-channel` | `3` | 每丝 PCA 维数（$3\times 4 = 12\text{D}$）。 |
| `--npca-per-subdivision` | `10` | MS5 `isosplit6` 递归细分 PCA 维数。 |
| `--detect-threshold-sigma` | `0.0` | 基线噪声 MAD 倍数阈值（`>0` -> Cluster 0 Noise）。 |
| `--min-amplitude-uv` | `None` | 显式峰峰值 $\mu\text{V}$ 阈值（覆盖 `--detect-threshold-sigma`）。 |
| `--detect-sign` | `-1` | 检测极性（`-1` 负向，`1` 正向）。 |
| `--waveform-samples-per-cluster` | `500` | Phy `WaveformView` 每簇抽样波形数（`0` 或 `-1` 导出全量）。 |
| `--all-waveforms` | `False` | 向 `_phy_spikes_subset.*` 导出 100% 原始波形。 |
| `--skip-alignment` | `False` | 跳过 MS5 模板对齐步骤。 |
| `--save-full-waveforms` | `False` | 保存全部 4 通道微伏波形至 `raw_waveforms.npy`。 |
| `--apply-auto-groups` / `--no-apply-auto-groups` | `True` | 写入 `good`/`mua`/`noise` 至 `cluster_group.tsv`。 |
| `--subtract-baseline` / `--no-subtract-baseline` | `True` | 扣除每波形触发前均值（`0..15`）。 |
| `--recording-duration-sec` | `None` | 显式记录总时长（秒）。 |
| `--tolerance-samples` | `6` | Plan A 四丝并集时窗容差（ticks）。 |
| `--apply-car` / `--no-apply-car` | `False` | 可选组内 4 丝 CAR/CMR（默认关闭）。 |
| `--car-operator` | `median` | CAR 算子（`median`, `average`）。 |
| `--max-cluster-samples` | `300000` | 送入原生 `isosplit6` 的最大抽样数，超限自动启用 12D KNN 扩展。 |
| `--max-threads` | `None` | 最大 BLAS/OpenMP 线程数。 |
| `--random-seed` | `42` | 随机种子。 |

</details>

---

### 6.4 `sort_tetrode_snippets_waveclus3.py`（Wave_clus 3.0 + SPC）

按四极管沙箱调用官方 MATLAB Wave_clus 3.0.3（4 层 Haar 小波分解 + KS/Lilliefors 特征筛选 + 官方 `cluster_64.exe` 超顺磁聚类），导出 Phy 2.1 与原生 `waveclus_native_outputs/`。需本机安装 MATLAB（或在 `--matlab-exe` 指定路径）。

```powershell
python scripts/sort_tetrode_snippets_waveclus3.py `
  --data-path "E:\data\recording.plx" `
  --output-dir "E:\data\phy_waveclus3" `
  --n-channels 64 `
  --matlab-workers 4 `
  --features wav `
  --template-type center
```

<details>
<summary><strong>点击展开：<code>sort_tetrode_snippets_waveclus3.py</code> 全部 42 项 CLI 参数表</strong></summary>

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--data-path` | 必填 | Plexon `.plx` 文件路径。 |
| `--output-dir` | `./phy_waveclus3_results` | 输出 Phy 目录。 |
| `--n-channels` | `64` | 总通道数（4 的倍数）。 |
| `--tetrodes` | `None` | 可选 1-based 四极管子集（如 `'1,2'` 或 `'1-4'`）。 |
| `--probe-pitch` | `25.0` | 束内微丝间距（$\mu\text{m}$）。 |
| `--tolerance-samples` | `6` | Plan A 四丝并集时窗容差（ticks）。 |
| `--subtract-baseline` / `--no-subtract-baseline` | `True` | 扣除前 16 点基线均值。 |
| `--apply-car` / `--no-apply-car` | `False` | 可选 4 丝组内 CAR/CMR。 |
| `--car-operator` | `median` | CAR 算子（`median`, `average`）。 |
| `--detect-threshold-sigma` | `0.0` | 基线 MAD 倍数门控（`>0` -> Cluster 0 Noise）。 |
| `--min-amplitude-uv` | `None` | 显式峰峰值 $\mu\text{V}$ 阈值。 |
| `--detect-sign` | `-1` | 极性（`-1` 负向，`1` 正向）。 |
| `--npca-per-channel` | `3` | Phy `FeatureView` 每丝 PCA 维数。 |
| `--waveform-samples-per-cluster` | `500` | Phy `WaveformView` 每簇抽样数（`<=0` 导出全量）。 |
| `--all-waveforms` | `False` | 导出 100% 原始波形至 `_phy_spikes_subset.*`。 |
| `--save-full-waveforms` | `False` | 保存 100% 波形至 `raw_waveforms.npy`。 |
| `--apply-auto-groups` / `--no-apply-auto-groups` | `True` | 写入 `good`/`mua`/`noise` 至 `cluster_group.tsv`。 |
| `--recording-duration-sec` | `None` | 显式记录时长（秒）。 |
| `--max-threads` | `None` | BLAS/OpenMP 线程上限。 |
| `--random-seed` | `42` | 随机种子。 |
| `--waveclus-path` | `None` | 官方 `wave_clus` 目录路径（默认自动发现）。 |
| `--matlab-exe` | `None` | `matlab.exe` 路径（默认自动发现）。 |
| `--matlab-workers` | `1` | 并行隔离 MATLAB Worker 进程数（建议 2–4）。 |
| `--legacy-matlab-cli` | `False` | 为 MATLAB < R2019a 启用旧版 `-nosplash -nodesktop -wait -r` 启动方式。 |
| `--features` | `wav` | 特征类型：`wav`（Haar 小波）或 `pca`。 |
| `--scales` | `4` | 小波分解层数（`par.scales`）。 |
| `--min-inputs` | `10` | 最少筛选特征数（`par.min_inputs`）。 |
| `--max-inputs` | `0.75` | 最大特征比例（`<1`）或数量（`>=1`）（`par.max_inputs`）。 |
| `--mintemp` | `0.0` | SPC 最低温度（`par.mintemp`）。 |
| `--maxtemp` | `0.251` | SPC 最高温度（`par.maxtemp`）。 |
| `--tempstep` | `0.01` | SPC 温度步长（`par.tempstep`）。 |
| `--sw-cycles` | `100` | 每温度 Swendsen-Wang 蒙特卡洛步数（`par.SWCycles`）。 |
| `--k-near-neighb` | `11` | SPC 相互作用图近邻数（`par.KNearNeighb`）。 |
| `--min-clus` | `20` | SPC 最小成簇脉冲数（`par.min_clus`）。 |
| `--c-ov` | `0.7` | 跨温度包含重叠率阈值（`par.c_ov`）。 |
| `--elbow-min` | `0.4` | 顺磁-铁磁相变拐点阈值（`par.elbow_min`）。 |
| `--max-spk` | `40000` | 直接送入 `cluster_64.exe` 的最大随机抽样数。 |
| `--template-sdnum` | `3.0` | 模板匹配最大标准差半径（`par.template_sdnum`）。 |
| `--template-type` | `center` | 官方模板匹配器（`center`, `nn`, `ml`, `mahal`）。 |
| `--force-feature` | `spk` | 模板匹配特征空间（`spk`, `wav`）。 |
| `--force-auto` / `--no-force-auto` | `True` | 自动通过模板匹配归并边缘/未归类脉冲（`par.force_auto`）。 |
| `--max-matlab-spikes` | `500000` | 单次序列化给 MATLAB `.mat` 的安全上限。 |
| `--make-waveclus-plots` / `--no-make-waveclus-plots` | `True` | 生成官方 `fig2print_*.png` 温度/ISI 诊断图。 |
| `--save-waveclus-outputs` / `--no-save-waveclus-outputs` | `True` | 在 `waveclus_native_outputs/` 保留原生 `times_*.mat`、`.dg_01` 与日志。 |

</details>

---

### 6.5 `sort_tetrode_snippets.py`（严格四丝交集基线）

原始基线管线：对四根微丝执行严格同时戳交集（`np.intersect1d`）+ MS5 核心聚类。支持标准 17 项参数（`--data-path`, `--output-dir`, `--n-channels`, `--probe-pitch`, `--npca-per-channel`, `--npca-per-subdivision`, `--detect-threshold-sigma`, `--min-amplitude-uv`, `--detect-sign`, `--waveform-samples-per-cluster`, `--all-waveforms`, `--skip-alignment`, `--save-full-waveforms`, `--apply-auto-groups`/`--no-apply-auto-groups`, `--subtract-baseline`/`--no-subtract-baseline`, `--recording-duration-sec`, `--max-threads`, `--random-seed`）。

```powershell
python scripts/sort_tetrode_snippets.py `
  --data-path "E:\data\recording.plx" `
  --output-dir "E:\data\phy_baseline" `
  --n-channels 64
```

---

## 7. MClust 4.4 → Phy 2.1.0 官方格式转换器 (`convert_mclust_to_phy.py`)

将 MATLAB **MClust 4.4**（`RunClustBatch` KlustaKwik 与/或 MClust GUI 人工核验）输出目录无损转换为完整 Phy 2.1.0 工程，基于官方 `probeinterface` + 无连续流稀疏 `SortingAnalyzer`（全 9 项扩展）+ `export_to_phy` 构建：

- **按四极管自动混合识别 (`--mode auto`)**：若某个四极管存在人工核验 T 文件（`.t64`, `.t32`, `.t`, `.raw64`, `.raw32` 及 MUA 下划线变体 `._t64`），优先读取并导出 `good`/`mua` 以及来自 `*-CluQual.mat` 的 `L_Ratio` / `IsolationDistance` 自定义列；其余未核验四极管自动回退读取 `FD/<stem>.KKmat.<k>` + `FD/<stem>.clu.<k>`（`unsorted`）。
- **兼容标准头与无头 `.ntt` + 毫秒级同源 `.plx` 定标**：同时识别 16,384 字节 Neuralynx ASCII 头与无头 `Mat2NlxTT`（`FieldSelection=[1 1 0 0 1 0]`），并在 $< 2\,\text{ms}$ 内直接解析同目录 `.plx` 的 `GlobalHeader` + `DspChannelHeader` 恢复物理 $\mu\text{V}$ 增益、采样率与会话时长。

```powershell
python scripts/convert_mclust_to_phy.py `
  --input-dir "E:\1_56 test" `
  --output-dir "E:\1_56 test\phy_mclust_converted" `
  --mode auto `
  --overlap-policy duplicate
```

### 全量参数详解 (`convert_mclust_to_phy.py`)

| 参数 | 默认值 | 可选值 / 类型 | 参数含义与物理作用 |
| :--- | :--- | :--- | :--- |
| `--input-dir` | 必填 | `str` | MClust 4.4 目录（含 `.ntt`、`FD/*.clu` 与/或 `.t64`/`.t`）。 |
| `--output-dir` | 必填 | `str` | 目标 Phy 2.1.0 输出目录。 |
| `--mode` | `auto` | `auto`, `curated`, `kkwik` | 按四极管识别模式（`auto` 优先人工核验并回退 `FD/*.clu`）。 |
| `--overlap-policy` | `duplicate` | `duplicate`, `smallest-wins`, `last-wins`, `first-wins` | 人工核验多簇重叠脉冲处理策略：`duplicate`（完整保留各 `.t64` 脉冲数）、`smallest-wins`（最小簇优先一对一划分）。 |
| `--curated-only` | `False` | flag | 仅导出人工核验入选脉冲（不将未入选 `.ntt` 脉冲放入 `noise` 簇）。 |
| `--n-channels` | `None` | `int` | 总通道数（留空自动从 `.ntt`/`.plx` 推断）。 |
| `--tetrodes` | `None` | `str` | 可选 1-based 四极管编号筛选（如 `'1,2'` 或 `'1-4'`）。 |
| `--ntt-stems` | `None` | `str` | 可选逗号分隔 `.ntt` 文件前缀筛选（如 `'TETSPK01U,TETSPK05U'`）。 |
| `--plx-path` | `None` | `str` | 显式指定同源 `.plx` 文件用于头定标。 |
| `--no-plx-calibration` | `False` | flag | 禁用 `.plx` 头定标（纯 `.ntt` 模式）。 |
| `--uv-per-bit` | `None` | `float` | 手动指定 ADC→$\mu\text{V}$ 倍率（覆盖 `.ntt`/`.plx` 头）。 |
| `--sampling-rate` | `None` | `float` | 采样率 Hz（默认自动从 `.plx`/`.ntt` 读取，否则 `40000.0`）。 |
| `--recording-duration-sec` | `None` | `float` | 会话总时长（秒，默认自动从 `.plx` 或最大 `.ntt` 时间戳获取）。 |
| `--no-subtract-baseline` | `False` | flag | 关闭 32 点波形前 5 点静息基线中位数归零。 |
| `--t-match-tolerance-us` | `150.0` | `float` | T 文件（`0.1 ms` 量化）与 `.ntt` 微秒时间戳 `searchsorted` 匹配容差（$\mu\text{s}$）。 |
| `--npca-per-channel` | `3` | `int` | 每丝提取 PCA 维数（$3\times 4 = 12\text{D}$）。 |
| `--waveform-samples-per-cluster` | `500` | `int` | 供 `SortingAnalyzer` 使用的每簇抽样波形数。 |
| `--all-waveforms` | `False` | flag | 向 Phy `_phy_spikes_subset.*` 导出 100% 全量波形。 |
| `--save-full-waveforms` | `False` | flag | 额外保存 `raw_waveforms.npy` 以支持 Phy `Alt+W` 小波模式。 |
| `--probe-pitch` | `25.0` | `float` | 束内微丝间距（$\mu\text{m}$）。 |
| `--max-threads` | `None` | `int` | 限制 BLAS/OpenMP/Numba 工作线程数。 |
| `--random-seed` | `42` | `int` | 可复现随机种子。 |

---

## 8. 辅助诊断与部署工具脚本

| 脚本 | 运行命令 | 参数与功能说明 |
| :--- | :--- | :--- |
| **`install_phy_plugins.py`** | `python scripts/install_phy_plugins.py` | 自动部署 `invivo_tetrode_plugins.py`、`invivo_curation_plugins.py`、`invivo_export_plugins.py`、`bin/klustakwik.exe`、`wave_clus/SPC/cluster_64.exe` 至 `~/.phy/`，完成 C++ 二进制冒烟测试并配置 `~/.phy/phy_config.py`。 |
| **`launch_phy.py`** / **`nf-ephys phy`** | `python scripts/launch_phy.py "path/to/params.py" --n-spikes-waveforms 5000` | 绕过 Windows WDAC/Device Guard 拦截，长路径（`>=100` 字符）自动启用 `PHY_DISABLE_CACHE=1` 规避 260 字符 `MAX_PATH`（可用 `--keep-phy-cache` 关闭），自动注入 Traitlets 5.x 补丁并设置 `--n-spikes-waveforms`（默认 `5000`）。 |
| **`cache_phy_waveforms.py`** | `python scripts/cache_phy_waveforms.py --result-dir "path/to/output"` | 必填 `--result-dir`：为已有 `sorting_analyzer/` + `phy_export/` 补算 `_phy_spikes_subset.*.npy`，消除 Phy 磁盘寻道卡顿。 |
| **`check_plx_duration.py`** | `python scripts/check_plx_duration.py "path/to/file.plx"` | 位置参数 `plx_path`：快速检查 Plexon `.plx` 时钟频率、总脉冲数、Stop 事件与连续 LFP 时长。 |

---

## 9. Phy 2.1 交互式核验与九大全参数再分选插件 (`invivo_tetrode_plugins.py`)

全部 9 个快捷键引擎均支持**单簇**或**多簇联合**再分选（兼容四极管与稀疏硅探针）。触发任意快捷键后会弹出可滚动 **PyQt5 参数配置框**：顶部设 **`全部使用默认参数 (Use All Defaults)`** 主复选框与 **`恢复默认 (Reset Defaults)`** 按钮（默认全勾选，直接按 `Enter` 秒跑官方默认；取消主开关或任意单行左侧 **`[默认]`** 即可仅修改所需参数并在当前 Phy 会话内记忆）。

| 快捷键 | 引擎名称 | 全量可调参数及默认值 |
| :--- | :--- | :--- |
| **`Alt + K`** | **KlustaKwik Auto BIC** (`MaskedKlustaKwik` C++) | `min_clusters=2`, `max_clusters=12`, `max_possible_clusters=20`, `n_starts=1`, `penalty_k=0.0`, `penalty_k_log_n=1.0`, `split_first=20`, `split_every=40`, `full_step_every=20`, `max_iter=10000`, `changed_thresh=0.05`, `subset=1`, `random_seed=42`, `timeout_sec=300` |
| **`Alt + T`** | **KlustaKwik Custom K** (*Nat Neurosci* 2026) | 与 `Alt+K` 相同 14 项参数，默认预设 `min_clusters=20`, `max_clusters=20`, `max_possible_clusters=20` |
| **`Alt + W`** | **纯官方 Wave_clus 3.0 SPC** (`cluster_64.exe`) | 21 项参数：`features='auto'` (`auto`/`pca`/`wav`), `mintemp=0.0`, `maxtemp=0.251`, `tempstep=0.01`, `SWCycles=100`, `KNearNeighb=11`, `min_clus=20`, `c_ov=0.7`, `elbow_min=0.4`, `max_spk=15000`, `permut='y'`, `randomseed=0`, `force_auto=True`, `template_type='center'` (`center`/`nn`/`mahal`/`ml`), `template_sdnum=3.0`, `template_k=10`, `template_k_min=10`, `scales=4`, `min_inputs=10`, `max_inputs=0.75`, `timeout_sec=300` |
| **`Alt + Q`** | **标准化 K-Means** | `n_clusters=2`, `init='k-means++'`, `n_init=10`, `max_iter=300`, `tol=0.0001`, `standardize=True`, `random_state=42` |
| **`U`** | **UMAP + HDBSCAN** | `n_neighbors=15`, `min_dist=0.1`, `n_components=2`, `umap_metric='euclidean'`, `min_cluster_size=0`, `min_samples=0`, `cluster_selection_epsilon=0.0`, `cluster_selection_method='eom'`, `max_output_clusters=3`, `max_umap_samples=50000`, `random_state=42` |
| **`I`** | **生理不应期剥离器** | `refr_ms=1.5`, `distance_metric='euclidean'` (`euclidean`/`mahalanobis`), `centroid_method='median'` (`median`/`mean`) |
| **`X`** | **马氏距离光晕剥离器** | `percentile_threshold=99.0`, `estimator='auto'` (`auto`/`mcd`/`ledoit_wolf`/`empirical`), `support_fraction=0.0`, `use_chi2_floor=True`, `random_state=42` |
| **`B`** | **贝叶斯 BIC-GMM** | `max_components=2` (`2..12`), `delta_bic_threshold=-10.0`, `covariance_type='full'`, `reg_covar=0.001`, `n_init=1`, `max_iter=100`, `min_cluster_fraction=0.05`, `min_cluster_spikes=5`, `random_state=42` |
| **`Y`** | **MS5 ISO-SPLIT 6** | `mode='subdivision'` (`subdivision`/`direct`), `npca_per_subdivision=3`, `max_output_clusters=3`, `max_isosplit_samples=300000` |
| **`Ctrl + Z`** | **原子级无损撤销** | 通过 `controller.supervisor.actions` 瞬时回退任意切分或合簇操作。 |

**ClusterView 动态实时生理指标列 (`InVivoTetrodeMetricsPlugin`)**：`isi_viol`（$< 1.5\,\text{ms}$）、`fr`（Hz）、`t2p_ms`（谷峰间期 ms）、`burst_idx`（$\text{mean}(\text{ACG}_{3\text{–}5\,\text{ms}}) / \text{mean}(\text{ACG}_{200\text{–}300\,\text{ms}})$）、`cell_type`（`Pyr` / `Int` / `SUA` / `MUA`）。
- **UMAP + HDBSCAN `scikit-learn >= 1.8` 兼容修复**：`_recluster_umap_hdbscan` 通过 `_sklearn_force_all_finite_compat()` 自动桥接 `force_all_finite` → `ensure_all_finite`，并优先使用 `scikit-learn` 原生内置 `sklearn.cluster.HDBSCAN`（`n_jobs=1`）。

### 9.1 模块化人工核验去噪、官方质控与 UX 护盾 (`invivo_curation_plugins.py`)

| 快捷键 | 功能模块 (`InVivoCurationPlugin` / `InVivoPhyUXGuardPlugin`) | 核心算法与官方后端 |
| :--- | :--- | :--- |
| **`Alt + A`** | **全量幅度精准截断器** | 支持 `mad` / `iqr` / `percentile` / `manual` / `use_abs`，直接对 100% 全量脉冲执行截断，彻底绕过 `AmplitudeView` 的 1 万点抽样限制。 |
| **`Alt + R`** | **波形模板相关性与 L2 残差剥离** | 按 `raw_waveforms.npy` → `_phy_spikes_subset` → `model.traces` 提取多通道波形，剔除低 Pearson $r$、高归一化 L2 残差及异常峰峰值杂波。 |
| **`Alt + I`** | **孤立森林非参数离群点剥离** | `sklearn.ensemble.IsolationForest`（`n_jobs=1`），专为偏态、爆簇幅度衰减（burst attenuation）等非高斯簇设计。 |
| **`Alt + L`** | **局部离群因子 (LOF) 剥离** | `sklearn.neighbors.LocalOutlierFactor`（`n_jobs=1`，超 5 万点自动 `novelty=True` + KNN 扩展），精准削掉弯曲流形外围与簇间稀疏桥杂点。 |
| **`Alt + D`** | **重复检测与跨通道同步伪影剥离** | 清理 `< 0.3 ms` 重复检测脉冲（支持特征最近中心及官方 `spikeinterface.curation.find_duplicated_spikes`），并基于全记录时间戳识别多 Shank 同步运动/咀嚼伪影。 |
| **`Alt + O`** | **直通 HDBSCAN / OPTICS 密度聚类** | 直接在标准化高维 PC 空间调用 `sklearn.cluster.HDBSCAN` / `OPTICS`（无 UMAP 降维失真，分簇 + `-1` 光晕分离二合一）。 |
| **`Alt + S`** | **时间漂移与时段窗口拆分器** | 支持 `epoch_window`（剔除伪影时段）、`time_cut` 与 `time_feature_cluster`（时间+特征联合 GMM/KMeans 漂移拆分）。 |
| **`Alt + P`** | **多簇合并体检诊断器** | 量化展示模板余弦/L1 相似度、官方 `phylib.stats.ccg.correlograms` 不应期凹陷比、SpikeInterface `auto_merge` 质量增益分 $Q_{\text{gain}}$ 与 Wasserstein 存在距离，支持一键 `Merge`。 |
| **`Alt + J`** | **官方多标准 QC 质控面板** | 按需计算官方 `spikeinterface.metrics.template.metrics`（10× 上采样全波形形态学指标）+ `bombcell_label_units`、IBL `brainbox` 双条件判据、Allen OpenScope 判据以及 CellExplorer（`fit_ACG.m` 三指数拟合），支持一键写回 `group` 与导出 `.tsv`。 |
| **`Ctrl + Shift + C`** | **ClusterView 列管理器与现场热修复** | `InVivoPhyUXGuardPlugin`：恢复可见 `group` 列，提供 `Minimal`/`Standard`/`All` 列预设（`~/.phy/invivo_column_prefs.json`），拦截 `AmplitudeView` 在 split/merge/undo 后的 `KeyError`，并解锁 `panzoom` Y 轴缩放边界 `(-2, -1e4, +2, +1e4)`。 |

### 9.2 可拔插自定义导出插件与无头命令行 (`InVivoCustomExportPlugin`, `Ctrl + Shift + E`)

在 Phy 2.1 中按 **`Ctrl + Shift + E`**（或点击 **File → Export Curated Results...**），或在终端运行 `nf-ephys export` / `python scripts/export_phy_results.py`，即可将人工核验后的脉冲、波形、ACG/ISI、四极管 4 通道 Clusterless Mark 以及可选外部 DLC/试次/TTL 行为学文件导出为 11 种官方下游格式：

| 导出器 ID | 格式名称 | 采用官方库 |
| :--- | :--- | :--- |
| `nwb` | NWB 2.x (`.nwb`) | `pynwb`（`NWBFile`、`units`、可选 `behavior`/`ecephys`） |
| `pynapple` | Pynapple `TsGroup` (`.npz` + TSV) | `pynapple` |
| `ibl_alf` | IBL ALF / ONE 目录 | `phylib.io.alf.EphysAlfCreator`（非破坏性；支持稀疏/子集回退） |
| `matlab` | 通用 MATLAB 结构体 (`.mat`) | `scipy.io.savemat`（含 1.8 GB v5 体积保护） |
| `cellexplorer` | Buzsáki CellExplorer (`*.spikes.cellinfo.mat`) | `scipy.io.savemat` |
| `hdf5` | 层级 HDF5 (`.h5`, gzip) | `h5py` |
| `tabular` | Parquet / CSV / TSV / Excel QC | `pandas` + `pyarrow` + `openpyxl` |
| `xarray_netcdf` | 分箱 `[time × unit]` 发放率张量 (`.nc`) | `xarray` + `netCDF4` |
| `spikeinterface` | 核验后 `NpzSortingExtractor` + 可选 `SortingAnalyzer` | `spikeinterface` |
| `neo` | `NeoMatlabIO` (`.mat`，装有 `nixio` 时同步输出 `.nix`) | `neo` |
| `clusterless` | 四极管 4 通道峰幅值 Mark (`.npz` + JSON) | `numpy` + `phylib`（Deng et al. 2015） |

- **用户自定义导出扩展**：将继承 `BaseExporter` 的 `*.py` 文件放入 `~/.phy/invivo_exporters/custom/`（或 `plugins/invivo_exporters/custom/`）即可自动被 Phy 弹窗与 CLI 发现。
- **预设与保存钩子**：偏好配置保存在 `~/.phy/invivo_export_presets.json`；支持在弹窗内按需开启 `Ctrl+S`（`save_clustering`）自动导出与 `catalog.sqlite` 自动同步。
- **旧版扁平分发同步**：已同步维护 `v1.x` 分支（并可生成传统 `invivo_ephys_preprocessing.zip`）。

---

## 10. 输出数据结构与文件规格说明

```text
output_phy_dir/
├── spike_times.npy                   # (N,) 脉冲整数采样时间戳
├── spike_clusters.npy                # (N,) 聚类 ID (0..K-1)
├── spike_templates.npy               # (N,) 模板 ID
├── templates.npy                     # (K, T, C) 平均波形模板 (μV)
├── amplitudes.npy                    # (N, 1) 真实物理峰峰值 μV (aligned/mclust) 或模板缩放比
├── whitening_mat.npy                 # (C, C) 离散切片下严格为单位阵 I
├── pc_features.npy                   # (N, n_pca, 4) 每丝主成分特征
├── pc_feature_ind.npy                # (K, 4) 模板对应通道索引
├── channel_map.npy / channel_positions.npy / channel_shanks.npy
├── params.py                         # Phy 核心入口配置
├── cluster_group.tsv                 # good / mua / noise / unsorted
├── cluster_l_ratio.tsv               # [convert_mclust_to_phy] MClust CluSep L_Ratio
├── cluster_isolation_distance.tsv    # [convert_mclust_to_phy] MClust IsolationDistance
├── _phy_spikes_subset.*.npy          # WaveformView 预缓存波形云
├── spikeinterface_analyzer/          # 持久化 SortingAnalyzer（全 9 项官方扩展）
├── spikeinterface_sorting/           # 原生 SpikeInterface NumpySorting
└── sorting_metadata.json / conversion_metadata.json
```

---

## 11. 质控指标与生理学自动化分类标准

- **绝对不应期违例率 ($\text{ISI} < 1.5\,\text{ms}$)**：$< 1.5\%$（连续流程 SpikeInterface `isi_violation` 比值 $< 0.5$）
- **物理信噪比 ($\text{SNR}$)**：$> 2.5$（切片）/ $> 2.0$（连续）
- **振幅截断率 (`amplitude_cutoff`)**：$< 0.1$
- **存在时间比例 (`presence_ratio`)**：$> 0.8$

---

## 12. 学术引用、GitHub PR 协作与故障排查

### 核心文献引用
- **SpikeInterface**: Buccino et al., *eLife* 9:e61834 (2020)
- **MountainSort 5**: Chung, Magland et al., *Neuron* 95(6):1381–1394 (2017)
- **Kilosort 4**: Pachitariu et al., *Nature Methods* (2024)
- **Wave_clus 3**: Chaure, Rey & Quian Quiroga, *J. Neurophysiol.* 120(4):1859–1871 (2018)
- **Phy**: Rossant et al., *Nature Neuroscience* 19(4):634–641 (2016)

### GitHub 协作与依赖冲突更新 PR
当上游 `spikeinterface`、`numpy`、`zarr`、`kilosort` 或 `phylib` 发布更新需要同步兼容或升级分发包版本时，请按 [`CONTRIBUTING.md`](CONTRIBUTING.md) 与 [`.github/PULL_REQUEST_TEMPLATE.md`](.github/PULL_REQUEST_TEMPLATE.md) 流程同步更新 `pyproject.toml`、`requirements.txt`、`environment.yml`、双语 README 与 `invivo_ephys_preprocessing.zip` 后提交 Pull Request。

### 常见故障排查
1. **Phy 报错 `PermissionError: [WinError 32]`**：Windows 上残留 Phy 进程占用 `.npy` 内存映射锁；结束残留 Python 进程后改用 `python scripts/launch_phy.py "path/to/params.py"` 启动。
2. **Phy 快捷键（`G`/`M`/`N`/`W`）无响应**：切换 Windows 输入法为纯英文（`ENG`）、关闭 `Caps Lock`，并点击 `ClusterView` 表格获取焦点。
3. **`tridesclous2` 在 NumPy 1.x / Zarr 3.x 下报错**：`sort_silicon_probe.py` 与 `sort_continuous_tetrode.py` 已内置 `_si_numpy1_from_samples_compat()` 与 `save_array=False`，可直接规避。
