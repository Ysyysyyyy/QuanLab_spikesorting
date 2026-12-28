# Changelog

All notable changes to the **In-Vivo Electrophysiology Suite (`neuroflow_ephys`)** are documented in this file.
For detailed engineering notes, mathematical proofs, and real-data benchmark logs, see [`docs/SCRIPT_ITERATION_HISTORY.md`](docs/SCRIPT_ITERATION_HISTORY.md).

## [Unreleased]

### Added
- **Live Official `auto_merge_suggestions.tsv` Updater in Phy (`plugins/invivo_curation_plugins.py` & `Alt+P`)**:
  - Added `_LiveAutoMergeManager` (`QTimer` 1.5s debounce + `QThread` background worker) wired to Phy's `cluster` and `save_clustering` (`Ctrl+S`) events, plus automatic background generation on legacy sessions lacking `auto_merge_suggestions.tsv`.
  - Recomputes live per-cluster mean templates incrementally (cached by deterministic spike-membership signatures) from `raw_waveforms.npy` (snippet), `recording.dat` (continuous), or `_phy_spikes_subset.waveforms.npy`, and runs official `spikeinterface.curation.compute_merge_unit_groups` on a recordingless `SortingAnalyzer` with `noise`/`mua` filtering and same-shank isolation.
  - Upgraded `Alt+P` Merge Inspector dialog with live update-mode (`realtime`/`on_save`/`manual`), official preset (`both`/`all`/`similarity_correlograms`/`temporal_splits`/`x_contaminations`), `exclude_noise`/`exclude_mua` toggles persisted to `~/.phy/invivo_automerge_prefs.json`, and instant `Recompute Official` button.
- **Continuous Sorting Official-Native Upgrade & `neuroflow_ephys` Adapter Alignment**:
  - **Preprocess (`preprocess/pipeline.py`)**: Added `bad_channel_method="auto"` (`mad` on tetrodes / `<12` channels, `coherence+psd` on `>=12`-ch silicon probes) and optional DREDge `si.correct_motion` (`--motion-preset`) for silicon probes (explicitly guarded against tetrodes).
  - **Tetrode KS4 Isolation (`sort/continuous.py`)**: Defaulted `group_by_shank=True` on tetrodes for KS4 and locked per-tetrode parameters (`whitening_range=4`, `nearest_chans=4`, `max_channel_distance=max(50, 2*pitch)`, `dmin=dminx=pitch`, `nblocks=0`, `do_CAR=False`, `do_correction=False`, `invert_sign=(detect_sign==1)`, `<2`-channel group filtering).
  - **Postprocess & Phy Export (`postprocess/analyzer.py`, `export/phy.py`)**: Added 10x single-channel `template_metrics` (`get_single_channel_template_metric_names()`), full `quality_metrics` (`amplitude_median`, `noise_cutoff`, `sliding_rp_violation`, `isolation_distance`, `l_ratio`), official `compute_merge_unit_groups` + `MergeUnitsSorting` (`--auto-merge-mode` default `"suggest"`, exporting `auto_merge_suggestions.tsv` & `auto_merge_log.json`), and defaulted `curation_method` to `"bombcell"` (`non_soma -> mua`, `sliding_rp_violation -> rp_contamination` fallback).
  - **CLI, GUI & Recipes (`scripts/sort_continuous_tetrode.py`, `scripts/sort_silicon_probe.py`, `cli.py`, `invivo_gui/spec_loader.py`, `recipes/*.yaml`)**: Exposed all new continuous flags and updated all YAML recipes.
- **Official-Native Flagship `.plx` Tetrode Snippet Pipeline Upgrade (`sort_tetrode_snippets_ms5_aligned.py` & Phy `Alt+P`)**:
  - Added 4 zero-MATLAB official clustering backends (`--cluster-engine`: `isosplit6`, `klustakwik` via `klustakwik.exe`, `hdbscan` via `sklearn.cluster.HDBSCAN`, and `waveclus3_spc` via `cluster_64.exe` + Haar DWT/KS + `find_temp` + `force_membership`), all sharing Stage 1/2 alignment & Scheme 3 drift tracking.
  - Added Core-Window PCA (`--feature-window-ms "-0.25,0.65"`), dead/flat wire masking in clustering space, extreme amplitude/rail saturation artifact isolation (`--artifact-mad-sigma 12.0` with >=500 µV hippocampal floor, `--artifact-max-uv`), optional Pass 0 cross-tetrode synchronous artifact isolation (`--remove-sync-artifacts`, OFF by default to protect SWR bursts), and bidirectional polarity (`--detect-sign {-1, 0, 1}`).
  - Added optional official duplicate spike peeling (`--remove-duplicated-spikes` via `spikeinterface.curation.find_duplicated_spikes` routing duplicates to per-tetrode Cluster 0 `noise` with 100% PLX event retention).
  - Upgraded recordingless `SortingAnalyzer` to inject `noise_levels` & `spike_amplitudes` and compute full official `quality_metrics` (`num_spikes`, `firing_rate`, `presence_ratio`, `snr`, `isi_violation`, `rp_violation`, `sliding_rp_violation`, `amplitude_cutoff`, `amplitude_median`, `noise_cutoff`) + 10x-upsampled single-channel `template_metrics` (with snippet-safe `waveform_baseline_flatness` `baseline_window_ms`).
  - Added official `auto_merge` (`--auto-merge-mode`: `suggest` [default] / `none` / `temporal_splits` / `similarity_correlograms` / `x_contaminations` / `both`) via `spikeinterface.curation.compute_merge_unit_groups`, exporting `auto_merge_suggestions.tsv` and integrating interactive pair selection & atomic `Ctrl+Z` merging directly into Phy's `Alt+P` Merge Inspector (`plugins/invivo_curation_plugins.py`).
  - Replaced manual 3-rule QC with official `--curation-method {bombcell, threshold, unitrefine, none}` (`bombcell` default).
- **Modular Phy 2.1 Curation, Denoising, Official QC & UX Guard Plugins (`plugins/invivo_curation_plugins.py`)**:
  - Added `InVivoCurationPlugin` with 9 zero-conflict shortcuts (`Alt+A` Full-Spike Amplitude Cutoff, `Alt+R` Waveform Match & L2 Residual Stripper, `Alt+I` Isolation Forest, `Alt+L` Local Outlier Factor, `Alt+D` Duplicate & Multi-Shank Sync Artifact Peeler, `Alt+O` Direct `sklearn` HDBSCAN/OPTICS Density Split, `Alt+S` Time-Drift/Epoch Splitter, `Alt+P` Pairwise Merge Readiness Inspector, and `Alt+J` On-Demand Official QC Suite using `spikeinterface.curation.bombcell_label_units`, IBL & Allen OpenScope `threshold_metrics_label_units`, and CellExplorer rules).
  - Added `InVivoPhyUXGuardPlugin`: restores visible `group` column in `ClusterView`, adds `Ctrl+Shift+C` Column Manager (`Minimal`/`Standard`/`All` presets in `~/.phy/invivo_column_prefs.json`), guards `AmplitudeView.plot` against stale `cluster_id` `KeyError` after split/merge/undo, and widens `panzoom` Y-bounds to `(-2, -1e4, +2, +1e4)` while preserving `quantile=0.99`.
  - Added `nf-ephys phy` CLI subcommand (`src/neuroflow_ephys/cli.py`) and Windows `MAX_PATH` (`PHY_DISABLE_CACHE=1`) auto-guard in `scripts/launch_phy.py` (with `--keep-phy-cache` override).

### Fixed
- **Legacy Snippet Engine Bug Fixes (`sort_tetrode_snippets_*.py`)**:
  - Fixed `NameError` in `sort_tetrode_snippets_ms5_aligned.py`, `sort_tetrode_snippets_ms5_scheme1.py`, and `sort_tetrode_snippets.py` where `tetrode_groups`, `layout`, `tetrode_slots`, and `n_channels_eff` were not forwarded to `_execute_*`, and fixed `whitening_eye` shape (`n_channels_eff`) in `ms5_aligned`.
  - Fixed `properties` key (`channel_properties` -> `properties`) and added NumPy 1.26 `NumpySorting.from_samples_and_labels` compatibility guard in `sort_tetrode_snippets_waveclus3.py`.
  - Fixed `waveform_baseline_flatness` `baseline_window_ms` on 40 kHz Plexon snippets in `InVivoCurationPlugin` (`Alt+J`).
- **UMAP + HDBSCAN `scikit-learn >= 1.8` Compatibility (`plugins/invivo_tetrode_plugins.py`)**:
  - Added `_sklearn_force_all_finite_compat()` bridging `force_all_finite` → `ensure_all_finite` for `umap-learn` / `hdbscan`, and switched `_recluster_umap_hdbscan()` to prefer built-in `sklearn.cluster.HDBSCAN` (`n_jobs=1`).

### Changed
- **Official-Native Upgrade for `InVivoCurationPlugin` (`plugins/invivo_curation_plugins.py`)**:
  - Replaced custom CCG binning with official `phylib.stats.ccg.correlograms()` (zero spike truncation).
  - Added live 10x-upsampled official `spikeinterface.metrics.template.metrics` computation (`get_trough_and_peak_idx`, `get_number_of_peaks`, `get_waveform_ratios`, `get_waveform_widths`, `get_waveform_baseline_flatness`, `get_exp_decay`) feeding full Bombcell `noise`/`mua`/`non-somatic` checks.
  - Replaced CellExplorer `argmax` heuristic with exact `fit_ACG.m` triple-exponential `curve_fit` (`acg_tau_rise_ms`, `acg_fit_r2`), aligned IBL criteria to dual-condition `brainbox` (`noise_cutoff <= 5.0 or noise_cutoff_ratio <= 0.1`), added SpikeInterface `auto_merge` $Q = f(1 - 2.5C)$ gain & Wasserstein `presence_dist_s` to `Alt+P`, and added `spikeinterface.curation.find_duplicated_spikes` option (`dup_method`) to `Alt+D`.

### Added (Earlier Unreleased)
- **Official ProbeInterface Custom Tetrode Channel Grouping (`scripts/tetrode_grouping.py` & `probes/tetrode_grouping.py`)**:
  - Added `--channel-groups` (0-based or 1-based via `--channel-index-base`), `--probe-file` (`.json`/`.prb`), and 2–4 wire variable group size support across continuous tetrode sorting (`ProbeConfig`, `builders.py`, `sort_continuous_tetrode.py`), all 4 `.plx` snippet engines (`ms5_aligned`, `waveclus3`, `ms5_scheme1`, `sort_tetrode_snippets`), and the PyQt5 GUI (`TetrodeGroupEditorWidget`).
  - Fixed `attach_probe` / `builders.py` so multi-probe `ProbeGroup` files preserve all probes and `set_probegroup` maps `group`/`shank_id` in device-channel order rather than unmapped contact order.
- **Standalone PyQt5 Desktop Workbench GUI (`scripts/launch_gui.py`, `scripts/launch_gui.bat`, `scripts/invivo_gui/`, `nf-ephys gui`)**:
  - Exposes 100% of CLI parameters across all 12 tools, drag-and-drop batch multi-file concurrent execution, live streaming logs, Matplotlib QC/unit inspector, 2D probe preview, and `.plx` diagnostics.
- **Pluggable Phy 2.1 Custom Export Plugin (`InVivoCustomExportPlugin`) & Headless CLI (`nf-ephys export` / `scripts/export_phy_results.py`)**:
  - Added standalone `plugins/invivo_exporters/` package with 11 built-in official exporters (`nwb`, `pynapple`, `ibl_alf`, `matlab`, `cellexplorer`, `hdf5`, `tabular`, `xarray_netcdf`, `spikeinterface`, `neo`, `clusterless`) plus dynamic `custom/*.py` discovery.
  - Added 3-tab PyQt5 export dialog (`Ctrl+Shift+E`), optional `save_clustering` (`Ctrl+S`) auto-export hook, Tetrode 4-ch Clusterless Mark extraction, and optional external DLC / Trial Events / TTL attachments.
  - Updated `install_phy_plugins.py` and `launch_phy.py`, wired `export/hooks.py` & `nf-ephys export`, and synced the flat-script `v1.x` branch.

### Changed
- **Official `spikeinterface.curation` Unit Labeling**: Replaced the manual 4-term QC boolean mask in `postprocess/analyzer.py` with official `spikeinterface.curation.threshold_metrics_label_units` (default) plus optional `bombcell_label_units` and `unitrefine_label_units` modes via `PostprocessConfig.curation_method`.

## [2.0.0] - 2026-12-06

### Added
- **`neuroflow_ephys` Modular Package & `nf-ephys` CLI**: Refactored the suite into a `src/neuroflow_ephys/` PEP 621 package (`core/`, `config/`, `io/`, `probes/`, `preprocess/`, `sort/`, `postprocess/`, `export/`, `pipeline/`, `catalog/`, `engines/`) with `nf-ephys` subcommands (`run`, `schema`, `catalog`, `sort-continuous`, `sort-snippets`, `convert-mclust`, `install-plugins`) and standard `recipes/*.yaml` configurations (`PipelineConfig`).
- **4-Layer NAS-Portable Storage & Relational Catalog**:
  - Added `.env.example` and `core/paths.py` supporting `EPHYS_DATA_ROOT`, `EPHYS_OUTPUT_ROOT`, `EPHYS_SCRATCH_ROOT`, and `EPHYS_CATALOG_DB` with portable relative-path recording in `run_manifest.json`.
  - Added 10-table SQLModel SQLite `CatalogStore` (`Lab`, `Subject`, `Session`, `ProbeInsertion`, `Recording`, `ParamSet`, `PreprocessingRun`, `SortingRun`, `Curation`, `UnitMetric`) with `sync_phy_curation()` and `rebuild_from_root()`.
  - Added optional DataJoint + Elements (`element-lab`, `element-animal`, `element-session`, plus `ProbeInsertion`, `Recording`, `ParamSet`, `SortingRun` via `activate_pipeline()`) MySQL 8.0 integration (`catalog/dj_pipeline.py` and `docker/docker-compose.yml`).
- **Continuous Preprocessing, Sorter & Post-Processing Upgrades**:
  - Added `highpass`/`bandpass` selection, `destripe` (IBL spatial destriping), `detect_and_remove_artifacts` (`saturation`/`envelope` + `artifact_method_kwargs`), and `max_bad_channel_fraction` circuit breaker (`allow_high_bad_fraction`).
  - Added official `spykingcircus2` and `lupin` continuous sorters, `amplitude_scalings`, `l1` template similarity, and `remove_redundant_units` post-processing.
- **Agent-Agnostic Documentation & Split Envs**: Added `AGENTS.md`, `CLAUDE.md`, `docs/adr/0001..0004.md`, `env/env-core.yml`, `env/env-phy.yml`, `docker/Dockerfile` (headless CPU/GPU compute image + Compose `runner` profile), comprehensive multi-env / `uv` / `conda-pack` / Apptainer / NAS 4-root deployment guides in `README.md` & `README_CN.md`, and `tests/` (`pytest`).
- **SHA-1 Git Migration & Lightweight CI**: Migrated repository object format from SHA-256 to SHA-1, restored `actions/checkout@v4` in `.github/workflows/ci.yml`, and made `spikeinterface` imports lazy across `neuroflow_ephys.__init__` and `core/compat.py`.

### Changed
- Preserved all 5 legacy snippet/MClust engines (`src/neuroflow_ephys/engines/*.py`) and Phy plugin (`plugins/invivo_tetrode_plugins.py`) bit-for-bit via Strangler-Fig adapters and thin `scripts/` CLI wrappers.
- Retired manual `invivo_ephys_preprocessing.zip` bundling in favor of `pip install -e .` and GitHub Releases (`v1.0.0` and `v1.1.0` tags preserved).

## [1.1.0] - 2026-12-02

### Added
- **Official Continuous Pipeline CLI Expansion (`sort_continuous_tetrode.py` & `sort_silicon_probe.py`)**:
  - **Data Input & Runtime**: Added `--stream-id`, `--binary-dtype`, `--gain-to-uv` (with `offset_to_uV=0.0`), `--start-sec`, `--end-sec`, `--n-jobs`, `--chunk-duration` (`si.set_global_job_kwargs`), and `--probe-file` on `sort_continuous_tetrode.py`.
  - **Preprocessing**: Added `--freq-min`, `--freq-max`, `--notch-freq`, `--notch-q`, `--apply-phase-shift`, `--skip-bad-channel-detection`, `--remove-channels`, `--car-mode`, `--car-operator`, and `--cache-preprocessed`.
  - **Sorter Controls**: Exposed KS4 (`--ks4-th-universal`, `--ks4-th-learned`, `--ks4-batch-size`, `--ks4-dmin`, `--ks4-artifact-threshold`, `--ks4-templates-from-data`), MS5 (`--ms5-detect-time-radius-ms`, `--ms5-npca-per-channel`, `--ms5-npca-per-subdivision`, `--ms5-scheme3-block-duration-sec`), and unified TDC2 (`--tdc2-peak-sign` auto-mapped from `--detect-sign`, `--tdc2-n-peaks-per-channel`, `--tdc2-min-firing-rate`).
  - **Post-Processing, QC & Phy Export**: Added `template_similarity`, `template_metrics`, `correlograms`, `sorting_summary_table.tsv`, `--remove-duplicated-spikes`, `--duplicate-censored-ms`, `--max-spikes-per-unit`, `--qc-max-isi`, `--qc-max-amp-cutoff`, `--qc-min-presence`, `--qc-min-snr`, `--no-apply-auto-groups`, `--no-copy-binary`, `--no-waveforms`, portable `use_relative_path` in `params.py`, and automatic `phylib.io.model.load_model` verification.

### Fixed
- **0-Based Phy `cluster_group.tsv` Alignment**: Both continuous scripts now resolve `cluster_si_unit_ids.tsv` written by `export_to_phy` so `cluster_group.tsv` uses exact 0-based Phy `cluster_id`s (`0..K-1`) even when sorters emit 1-based or non-contiguous unit IDs.
- **Double-CAR & NumPy 1.x Guard for Kilosort 4**: Added `"do_CAR": False` to `sort_continuous_tetrode.py` KS4 parameters (preventing double common referencing after Stage 3) and wrapped `si.run_sorter("kilosort4", ...)` in `_si_numpy1_from_samples_compat()`.
- **Spike Bounds & Zero-Unit Safety**: Added `si.remove_excess_spikes(sorting, rec_pre)` and clean early return with `sorting_metadata.json` when 0 units are detected.

## [1.0.1] - 2026-12-02

### Added
- **Bidirectional Polarity (`--detect-sign`) & Threshold Controls**: Added `--detect-sign` (`-1`, `0` bidirectional including inverted waveforms, `1`), `--detect-threshold`, and `--tdc2-peak-sign` to `sort_continuous_tetrode.py`, and `--detect-sign` to `sort_silicon_probe.py`.
- **Official Phy `channel_shanks.npy` Export**: Both `sort_continuous_tetrode.py` and `sort_silicon_probe.py` now explicitly write `phy_export/channel_shanks.npy` after `export_to_phy` so Phy `ClusterView` displays `sh = 0..N-1` instead of `0`.

### Fixed
- Extended `_si_numpy1_from_samples_compat()` in both continuous pipelines to also guard `NpzSortingExtractor.write_sorting` (`np.argsort(..., stable=True)`) when running MountainSort 5 under SpikeInterface `0.105+` on NumPy `1.26.x`.

## [1.0.0] - 2026-12-02

### Added
- **GitHub Repository Standardization**: Added `pyproject.toml`, `LICENSE` (MIT + third-party GPL notices), `.gitignore`, `CONTRIBUTING.md`, `CHANGELOG.md`, `.github/PULL_REQUEST_TEMPLATE.md`, and `.github/workflows/ci.yml`.
- **Pure Bilingual Documentation**: Consolidated documentation into pure English [`README.md`](README.md) and pure Chinese [`README_CN.md`](README_CN.md) with 100% parameter-complete CLI references for all 12 scripts and all 9 Phy plugin engines.
- **Tridesclous 2 (`tridesclous2`) in `sort_silicon_probe.py`**: Added full CLI controls (`--ms5-scheme`, `--detect-threshold`, `--tdc2-peak-sign`, `--tdc2-motion-correction`, `--tdc2-motion-preset`, `--tdc2-n-peaks-per-channel`, `--tdc2-min-firing-rate`), `sorting_metadata.json` export, and NumPy 1.x / Zarr 3.x compatibility guards.
- **MClust 4.4 → Phy 2.1.0 Converter (`convert_mclust_to_phy.py`)**: Added official `probeinterface` + recordingless sparse `SortingAnalyzer` + `export_to_phy` pipeline supporting mixed per-tetrode `auto` ingestion (curated `.t64`/`.t` + `L_Ratio`/`IsolationDistance` and uncurated `FD/*.KKmat.*` + `FD/*.clu.*`), headered/headerless `.ntt`, and `<2 ms` sibling `.plx` gain calibration.
- **Pure Official Wave_clus 3.0 SPC Plugin (`Alt+W`) & Full-Parameter Qt5 Dialogs**: Added native `cluster_64.exe` integration and scrollable Qt5 parameter dialogs with master/per-row default checkboxes across all 9 Phy re-clustering engines in `invivo_tetrode_plugins.py`.

### Fixed
- Fixed missing `import shutil` in `sort_continuous_tetrode.py` (`wTEMP.npz` auto-cache fallback) and added `tridesclous2` NumPy 1.x / Zarr 3.x compatibility guards + `sorting_metadata.json` export.
- Cleaned unused imports and variables across `sort_silicon_probe.py`, `sort_continuous_tetrode.py`, `check_plx_duration.py`, `cache_phy_waveforms.py`, `sort_tetrode_snippets_ms5_scheme1.py`, and `sort_tetrode_snippets_waveclus3.py`.
- Added `--help` CLI handling to `check_plx_duration.py`, `install_phy_plugins.py`, and `launch_phy.py`.
