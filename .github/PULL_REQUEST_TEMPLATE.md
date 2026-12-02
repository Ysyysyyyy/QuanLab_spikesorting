## Summary
<!-- Briefly describe what this PR changes or fixes (e.g., dependency upgrade, bug fix, new CLI flag). -->

## Change Type
- [ ] Bug fix / compatibility patch
- [ ] Dependency version upgrade (`pyproject.toml` / `requirements.txt` / `environment.yml`)
- [ ] New feature / sorter parameter
- [ ] Documentation update (`README.md` / `README_CN.md` / `CHANGELOG.md`)

## Dependency Compatibility Matrix (if applicable)
| Package | Previous Tested | New Tested | Notes |
| :--- | :--- | :--- | :--- |
| `spikeinterface` | `0.105.4` | | |
| `numpy` | `1.26.4` | | |
| `zarr` | `2.x` | | |
| `phylib` / `phy` | `2.7.1` / `2.1.0` | | |

## Verification Checklist
- [ ] `python -m py_compile *.py` passes with zero warnings/errors
- [ ] All CLI scripts return exit code `0` on `--help`
- [ ] Synthetic / real-data sorting & `phylib.io.model.load_model` validation passed
- [ ] `README.md`, `README_CN.md`, and `CHANGELOG.md` are synchronized
- [ ] Portable bundle `invivo_ephys_preprocessing.zip` rebuilt and verified (`testzip() is None`)
