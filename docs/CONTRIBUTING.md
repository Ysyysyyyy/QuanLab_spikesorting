# Contributing & Dependency-Upgrade PR Workflow

Thank you for contributing to the **In-Vivo Electrophysiology Suite**!

## 1. Branch & Pull Request Workflow

1. Fork or create a feature/dependency branch from `main`:
   ```bash
   git checkout -b fix/spikeinterface-0.106-compat
   ```
2. Make focused, self-contained changes without modifying unrelated sibling sorting scripts.
3. Update both [`README.md`](README.md) and [`README_CN.md`](README_CN.md) whenever CLI flags, defaults, or dependencies change, and add an entry to [`CHANGELOG.md`](CHANGELOG.md).
4. Open a Pull Request using [`.github/PULL_REQUEST_TEMPLATE.md`](.github/PULL_REQUEST_TEMPLATE.md).

## 2. Dependency Upgrade & Conflict Resolution Checklist

When upstream packages (`spikeinterface`, `kilosort`, `mountainsort5`, `numpy`, `zarr`, `phylib`, `phy`) release breaking updates:

1. Update version bounds in **all three** dependency manifests:
   - [`pyproject.toml`](pyproject.toml)
   - [`requirements.txt`](requirements.txt)
   - [`environment.yml`](environment.yml)
2. Run the full verification suite in the target environment:
   ```bash
   python -m py_compile *.py
   for f in sort_silicon_probe.py sort_continuous_tetrode.py sort_tetrode_snippets_ms5_aligned.py sort_tetrode_snippets_ms5_scheme1.py sort_tetrode_snippets_waveclus3.py sort_tetrode_snippets.py convert_mclust_to_phy.py cache_phy_waveforms.py install_phy_plugins.py; do
     python "$f" --help > /dev/null
   done
   ```
3. Run synthetic end-to-end sorter tests (`tridesclous2`, `mountainsort5`) and validate the exported Phy directory with `phylib.io.model.load_model`.
4. Rebuild and verify the portable distribution archive (`invivo_ephys_preprocessing.zip`, confirming `zipfile.ZipFile(...).testzip() is None`).
