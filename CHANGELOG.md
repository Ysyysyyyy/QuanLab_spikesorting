# Changelog

All notable changes to the **In-Vivo Electrophysiology Suite** are documented in this file.
For detailed engineering notes, mathematical proofs, and real-data benchmark logs, see [`SCRIPT_ITERATION_HISTORY.md`](SCRIPT_ITERATION_HISTORY.md).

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
