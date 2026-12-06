"""Comprehensive tests for standalone `invivo_exporters`, `InVivoCustomExportPlugin`, and CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

PLUGINS_DIR = Path(__file__).resolve().parents[1] / "plugins"
SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(PLUGINS_DIR) not in sys.path:
    sys.path.insert(0, str(PLUGINS_DIR))

from invivo_exporters import (  # noqa: E402
    BehaviorAttachments,
    ExportOptions,
    SessionMetadata,
    build_default_registry,
    load_from_controller,
    load_from_phy_dir,
    load_preset,
    run_export,
    save_preset,
)


def _create_synthetic_phy_dir(base_dir: Path, sparse_templates: bool = False) -> tuple[Path, Path, Path, Path]:
    """Create a realistic 2-tetrode (8ch) synthetic Phy export + DLC + 10-col trials + TTL."""
    phy_dir = base_dir / "phy_export"
    phy_dir.mkdir(parents=True, exist_ok=True)
    sr = 20000.0
    n_ch = 8
    n_samples_total = 40000  # 2.0 s

    # Recording binary
    rng = np.random.default_rng(7)
    raw = rng.normal(0, 10.0, size=(n_samples_total, n_ch)).astype(np.float32)

    # Spike trains: unit 0 (good, sh0), unit 1 (mua, sh1), unit 2 (noise, sh1)
    s0 = np.arange(1000, 38000, 800, dtype=np.int64)
    s1 = np.arange(1200, 38000, 1000, dtype=np.int64)
    s2 = np.arange(1400, 38000, 2000, dtype=np.int64)
    spike_samples = np.concatenate([s0, s1, s2])
    spike_clusters = np.concatenate([
        np.zeros(len(s0), dtype=np.int32),
        np.ones(len(s1), dtype=np.int32),
        np.full(len(s2), 2, dtype=np.int32),
    ])
    order = np.argsort(spike_samples)
    spike_samples = spike_samples[order]
    spike_clusters = spike_clusters[order]
    spike_templates = spike_clusters.copy()
    amplitudes = np.full(len(spike_samples), 15.0, dtype=np.float32)

    # Inject clear negative waveforms on ch0 (unit 0) and ch4 (unit 1/2)
    t_wf = np.arange(-20, 40) / sr
    wf_neg = -120.0 * np.exp(-((t_wf) / 0.00025) ** 2)
    for s, c in zip(spike_samples, spike_clusters):
        ch = 0 if c == 0 else 4
        raw[s - 20 : s + 40, ch] += wf_neg
        raw[s - 20 : s + 40, ch + 1] += 0.5 * wf_neg

    dat_path = phy_dir / "recording.dat"
    np.clip(np.round(raw / 0.195), -32768, 32767).astype(np.int16).tofile(dat_path)

    (phy_dir / "params.py").write_text(
        "\n".join([
            "dat_path = r'recording.dat'",
            "n_channels_dat = 8",
            "dtype = 'int16'",
            "offset = 0",
            "sample_rate = 20000.0",
            "hp_filtered = True",
            "gain_to_uV = 0.195",
        ]) + "\n",
        encoding="utf-8",
    )
    # Sentinel temp_wh.dat to verify ALF non-destructive hook never deletes source files
    (phy_dir / "temp_wh.dat").write_bytes(b"SENTINEL")

    np.save(phy_dir / "spike_times.npy", spike_samples[:, None])
    np.save(phy_dir / "spike_clusters.npy", spike_clusters)
    np.save(phy_dir / "spike_templates.npy", spike_templates)
    np.save(phy_dir / "amplitudes.npy", amplitudes)
    np.save(phy_dir / "channel_map.npy", np.arange(n_ch, dtype=np.int32))
    np.save(phy_dir / "channel_groups.npy", np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int32))
    np.save(phy_dir / "channel_shanks.npy", np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int32))
    pos = np.array([[0, i * 25.0] for i in range(n_ch)], dtype=np.float32)
    np.save(phy_dir / "channel_positions.npy", pos)
    np.save(phy_dir / "whitening_mat.npy", np.eye(n_ch, dtype=np.float64))
    np.save(phy_dir / "whitening_mat_inv.npy", np.eye(n_ch, dtype=np.float64))

    templates = np.zeros((3, 60, n_ch), dtype=np.float32)
    templates[0, :, 0] = wf_neg
    templates[1, :, 4] = wf_neg
    templates[2, :, 5] = 0.5 * wf_neg
    if sparse_templates:
        np.save(phy_dir / "templates.npy", templates[:, :, :4])
        np.save(phy_dir / "template_ind.npy", np.array([[0, 1, 2, 3], [4, 5, 6, 7], [4, 5, 6, 7]], dtype=np.int32))
    else:
        np.save(phy_dir / "templates.npy", templates)

    np.save(phy_dir / "pc_features.npy", rng.normal(size=(len(spike_samples), 3, 4)).astype(np.float32))
    np.save(phy_dir / "pc_feature_ind.npy", np.array([[0, 1, 2, 3], [4, 5, 6, 7], [4, 5, 6, 7]], dtype=np.int32))

    pd.DataFrame({"cluster_id": [0, 1, 2], "group": ["good", "mua", "noise"]}).to_csv(
        phy_dir / "cluster_group.tsv", sep="\t", index=False
    )
    pd.DataFrame({
        "cluster_id": [0, 1, 2],
        "group": ["good", "mua", "noise"],
        "sh": [0, 1, 1],
        "ch": [0, 4, 5],
        "snr": [9.5, 4.2, 1.1],
    }).to_csv(phy_dir / "cluster_info.tsv", sep="\t", index=False)

    (base_dir / "run_manifest.json").write_text(
        json.dumps({
            "run_id": "ses-test01_ms5_abc123",
            "subject_id": "sub-Test01",
            "session_id": "ses-Test01",
            "brain_region": "CA3",
            "lab_name": "QuanLab",
        }),
        encoding="utf-8",
    )

    # DLC 3-row MultiIndex CSV
    dlc_csv = base_dir / "dlc_pose.csv"
    cols = pd.MultiIndex.from_tuples([
        ("DLC_scorer", "NOSE", "x"),
        ("DLC_scorer", "NOSE", "y"),
        ("DLC_scorer", "NOSE", "likelihood"),
        ("DLC_scorer", "BODY", "x"),
        ("DLC_scorer", "BODY", "y"),
        ("DLC_scorer", "BODY", "likelihood"),
    ])
    dlc_df = pd.DataFrame(np.tile([100.0, 200.0, 0.99, 110.0, 210.0, 0.98], (60, 1)), columns=cols)
    dlc_df.to_csv(dlc_csv)

    # 10-col headerless lab Dat_data_m.csv
    events_csv = base_dir / "Dat_data_m.csv"
    events_csv.write_text(
        "\n".join([
            "1,26,1,10,0.1,0.3,0.5,0.6,0.8,0.9",
            "2,62,1,10,1.0,1.2,1.3,1.4,1.5,1.6",
            "3,17,0,10,1.65,1.7,1.8,1.85,1.9,1.95",
        ]) + "\n",
        encoding="utf-8",
    )

    # Generic TTL CSV
    ttl_csv = base_dir / "ttl.csv"
    pd.DataFrame({"timestamp_sec": [0.1, 1.0, 1.65], "event_name": ["trial_1", "trial_2", "trial_3"]}).to_csv(
        ttl_csv, index=False
    )

    return phy_dir, dlc_csv, events_csv, ttl_csv


def test_registry_tabular_csv_preset_and_custom_plugin(tmp_path: Path) -> None:
    """Fast CI-safe test (no optional scientific libraries required)."""
    phy_dir, _, _, _ = _create_synthetic_phy_dir(tmp_path)

    # Custom drop-in exporter discovery
    custom_dir = tmp_path / "custom_exporters"
    custom_dir.mkdir()
    (custom_dir / "my_json.py").write_text(
        "from pathlib import Path\n"
        "from invivo_exporters.base import BaseExporter, ExportArtifact\n"
        "class MyJsonExporter(BaseExporter):\n"
        "    id = 'my_json'\n"
        "    display_name = 'My JSON'\n"
        "    category = 'Custom'\n"
        "    official_library = 'json'\n"
        "    def export(self, dataset, out_dir, options):\n"
        "        p = out_dir / 'my_json.json'\n"
        "        p.write_text(dataset.unit_table.to_json(orient='records'), encoding='utf-8')\n"
        "        return ExportArtifact(exporter_id=self.id, display_name=self.display_name, paths=[str(p)], message='ok')\n",
        encoding="utf-8",
    )

    reg = build_default_registry(extra_custom_dirs=[custom_dir])
    assert "nwb" in reg.ids() and "my_json" in reg.ids()

    # Preset save/load round-trip
    preset_path = tmp_path / "preset.json"
    opts = ExportOptions(
        formats=["tabular", "my_json"],
        output_dir=str(tmp_path / "out_fast"),
        groups=("good", "mua"),
        include_waveforms_mean=False,
        include_acg_isi=True,
        sync_catalog=False,
    )
    save_preset(opts, preset_path)
    loaded_opts = load_preset(preset_path)
    assert loaded_opts.formats == ["tabular", "my_json"]
    assert tuple(loaded_opts.groups) == ("good", "mua")

    ds = load_from_phy_dir(phy_dir, opts)
    assert ds.unit_ids == [0, 1]
    assert ds.is_zero_whitened is True
    assert 0 in ds.acg and 1 in ds.isi_hist

    manifest = run_export(ds, opts, registry=reg)
    assert (Path(manifest["output_dir"]) / "export_manifest.json").is_file()
    assert (Path(manifest["output_dir"]) / "tabular" / "units_summary.csv").is_file()
    assert (Path(manifest["output_dir"]) / "my_json.json").is_file()
    for art in manifest["artifacts"]:
        assert art["status"] == "ok"


def test_all_official_exporters_roundtrip(tmp_path: Path) -> None:
    """Round-trip readback test for all 11 built-in exporters on synthetic Phy + DLC + trials."""
    pytest.importorskip("pynwb")
    pytest.importorskip("pynapple")
    pytest.importorskip("phylib")
    pytest.importorskip("scipy")
    pytest.importorskip("h5py")
    pytest.importorskip("pyarrow")
    pytest.importorskip("openpyxl")
    pytest.importorskip("xarray")
    pytest.importorskip("netCDF4")
    pytest.importorskip("spikeinterface")
    pytest.importorskip("neo")

    import h5py
    import neo
    import pynapple as nap
    import xarray as xr
    from pynwb import NWBHDF5IO
    from scipy.io import loadmat
    from spikeinterface.core.npzsortingextractor import NpzSortingExtractor

    phy_dir, dlc_csv, events_csv, ttl_csv = _create_synthetic_phy_dir(tmp_path)
    out_dir = tmp_path / "exports_all"

    opts = ExportOptions(
        formats=[
            "nwb",
            "pynapple",
            "ibl_alf",
            "matlab",
            "cellexplorer",
            "hdf5",
            "tabular",
            "xarray_netcdf",
            "spikeinterface",
            "neo",
            "clusterless",
        ],
        output_dir=str(out_dir),
        groups=("good", "mua"),
        include_waveforms_mean=True,
        include_acg_isi=True,
        include_sampled_waveforms=True,
        max_spikes_per_unit=10,
        include_pc_features=True,
        include_clusterless_marks=True,
        clusterless_keep_all_events=True,
        export_si_analyzer=False,
        sync_catalog=False,
        session_meta=SessionMetadata(subject_id="sub-Test01", session_id="ses-Test01", brain_region="CA3"),
        behavior=BehaviorAttachments(
            dlc_csv=str(dlc_csv),
            dlc_fps=30.0,
            trial_events_csv=str(events_csv),
            ttl_events_csv=str(ttl_csv),
        ),
    )

    ds = load_from_phy_dir(phy_dir, opts)
    manifest = run_export(ds, opts)
    for art in manifest["artifacts"]:
        assert art["status"] == "ok", f"{art['exporter_id']} failed: {art['message']}"

    # 1. NWB readback
    with NWBHDF5IO(str(out_dir / "ses-Test01_curated.nwb"), "r") as io:
        nwb = io.read()
        assert len(nwb.units) == 2
        assert len(nwb.trials) == 3
        assert "DLC_Position" in nwb.processing["behavior"].data_interfaces
        assert "clusterless_marks_shank_0" in nwb.processing["ecephys"].data_interfaces

    # 2. Pynapple readback
    tsg = nap.load_file(str(out_dir / "pynapple" / "ses-Test01_tsgroup.npz"))
    assert len(tsg) == 2

    # 3. IBL ALF + non-destructive check
    assert (out_dir / "ibl_alf" / "spikes.times.npy").is_file()
    assert (phy_dir / "temp_wh.dat").is_file()

    # 4. MATLAB + CellExplorer readback
    mat_d = loadmat(str(out_dir / "ses-Test01_curated.mat"))
    assert list(mat_d["unit_ids"].ravel()) == [0, 1]
    ce_d = loadmat(str(out_dir / "ses-Test01.spikes.cellinfo.mat"), simplify_cells=True)
    assert ce_d["spikes"]["numcells"] == 2

    # 5. HDF5 readback
    with h5py.File(out_dir / "ses-Test01_curated.h5", "r") as hf:
        assert len(hf["spikes/times_sec"]) > 0
        assert "shank_0" in hf["clusterless"]
        assert "pose" in hf["behavior"]

    # 6. Tabular Parquet + Excel
    assert len(pd.read_parquet(out_dir / "tabular" / "units_summary.parquet")) == 2
    assert (out_dir / "tabular" / "qc_summary.xlsx").is_file()

    # 7. Xarray NetCDF readback
    ds_xr = xr.open_dataset(out_dir / "ses-Test01_binned_rates.nc")
    try:
        assert ds_xr["firing_rate_hz"].dims == ("time", "unit")
        assert ds_xr.sizes["unit"] == 2
    finally:
        ds_xr.close()

    # 8. SpikeInterface NpzSorting readback
    si_sort = NpzSortingExtractor(out_dir / "spikeinterface" / "curated_sorting.npz")
    assert list(si_sort.get_unit_ids()) == [0, 1]

    # 9. NeoMatlabIO readback
    blk = neo.io.NeoMatlabIO(filename=str(out_dir / "neo" / "ses-Test01_neo.mat")).read_block()
    assert len(blk.segments[0].spiketrains) == 2

    # 10. Clusterless keep_all_events=True includes noise unit 2 as well
    cl = np.load(out_dir / "clusterless" / "ses-Test01_clusterless_marks.npz")
    all_cl_ids = np.concatenate([cl["shank_0_cluster_ids"], cl["shank_1_cluster_ids"]])
    assert 2 in set(all_cl_ids.tolist())


def test_ibl_alf_sparse_template_fallback(tmp_path: Path) -> None:
    pytest.importorskip("phylib")
    phy_dir, _, _, _ = _create_synthetic_phy_dir(tmp_path, sparse_templates=True)
    opts = ExportOptions(
        formats=["ibl_alf"],
        output_dir=str(tmp_path / "alf_sparse"),
        groups=("good", "mua", "noise"),
        sync_catalog=False,
    )
    ds = load_from_phy_dir(phy_dir, opts)
    manifest = run_export(ds, opts)
    art = manifest["artifacts"][0]
    assert art["status"] == "ok"
    assert art["extra"]["alf_backend"] == "canonical_alf_subset_fallback"
    assert (tmp_path / "alf_sparse" / "ibl_alf" / "spikes.times.npy").is_file()


def test_live_controller_and_save_hook_reentrancy(tmp_path: Path, monkeypatch) -> None:
    """Verify `load_from_controller` and `InVivoCustomExportPlugin` `save_clustering` hook."""
    pytest.importorskip("phy")
    from phy import emit
    from invivo_export_plugins import InVivoCustomExportPlugin
    import invivo_exporters.base as base_mod

    phy_dir, _, _, _ = _create_synthetic_phy_dir(tmp_path)
    preset_path = tmp_path / "preset_hook.json"
    monkeypatch.setattr(base_mod, "DEFAULT_PRESET_PATH", preset_path)

    # Save preset with auto_export_on_save=True
    save_preset(
        ExportOptions(
            formats=["tabular"],
            output_dir=str(tmp_path / "hook_out"),
            auto_export_on_save=True,
            sync_catalog=False,
        ),
        preset_path,
    )

    class _DummySupervisor:
        def __init__(self):
            self.clustering = SimpleNamespace(spike_clusters=np.load(phy_dir / "spike_clusters.npy"))
            self.cluster_info = [
                {"id": 0, "group": "good"},
                {"id": 1, "group": "mua"},
                {"id": 2, "group": "noise"},
            ]
            self.selected = [0]

    dummy_model = SimpleNamespace(
        dir_path=phy_dir,
        spike_samples=np.load(phy_dir / "spike_times.npy").reshape(-1),
        spike_templates=np.load(phy_dir / "spike_templates.npy").reshape(-1),
        amplitudes=np.load(phy_dir / "amplitudes.npy").reshape(-1),
        sample_rate=20000.0,
        duration=2.0,
        channel_mapping=np.arange(8, dtype=np.int32),
        channel_positions=np.load(phy_dir / "channel_positions.npy"),
        channel_shanks=np.load(phy_dir / "channel_shanks.npy"),
    )
    dummy_ctrl = SimpleNamespace(model=dummy_model)

    # Phy 2.1.0 attaches plugins BEFORE setting controller.supervisor
    plugin = InVivoCustomExportPlugin()
    plugin.attach_to_controller(dummy_ctrl)
    assert not hasattr(dummy_ctrl, "supervisor")

    dummy_ctrl.supervisor = _DummySupervisor()
    emit("controller_ready", dummy_ctrl)
    # Emitting gui_ready afterwards must not double-bind on_save_clustering
    registered_actions = []
    dummy_gui = SimpleNamespace(
        file_actions=SimpleNamespace(add=lambda fn, **kw: registered_actions.append((fn, kw)))
    )
    emit("gui_ready", dummy_ctrl, dummy_gui)
    assert len(registered_actions) == 1
    assert registered_actions[0][1]["shortcut"] == "Ctrl+Shift+E"

    # Monkeypatch load_preset inside invivo_exporters to read our temp preset
    import invivo_exporters

    call_count = 0
    orig_run_export = invivo_exporters.run_export

    def _counting_run_export(dataset, options, **kwargs):
        nonlocal call_count
        call_count += 1
        return orig_run_export(dataset, options, **kwargs)

    monkeypatch.setattr(invivo_exporters, "load_preset", lambda p=None: load_preset(preset_path))
    monkeypatch.setattr(invivo_exporters, "run_export", _counting_run_export)

    emit("save_clustering", dummy_ctrl.supervisor, dummy_ctrl.supervisor.clustering.spike_clusters, {})
    assert call_count == 1
    assert (tmp_path / "hook_out" / "tabular" / "units_summary.csv").is_file()

    # Re-entrancy guard: when _is_exporting is True, save_clustering must be ignored
    plugin._is_exporting = True
    emit("save_clustering", dummy_ctrl.supervisor, dummy_ctrl.supervisor.clustering.spike_clusters, {})
    assert call_count == 1
    plugin._is_exporting = False

    # Test load_from_controller directly
    ds_live = load_from_controller(dummy_ctrl, ExportOptions(formats=["tabular"], sync_catalog=False))
    assert ds_live.unit_ids == [0, 1]


def test_real_phy_template_controller_attach_and_save_hook(tmp_path: Path, monkeypatch, caplog) -> None:
    """Verify real Phy 2.1.0 TemplateController attaches `InVivoCustomExportPlugin` with zero warnings."""
    import logging

    pytest.importorskip("phy")
    from phy.apps.template.gui import TemplateController
    import invivo_exporters
    import invivo_exporters.base as base_mod

    phy_dir, _, _, _ = _create_synthetic_phy_dir(tmp_path)
    preset_path = tmp_path / "preset_real_phy.json"
    out_dir = tmp_path / "real_phy_hook_out"
    monkeypatch.setattr(base_mod, "DEFAULT_PRESET_PATH", preset_path)
    save_preset(
        ExportOptions(
            formats=["tabular"],
            output_dir=str(out_dir),
            auto_export_on_save=True,
            sync_catalog=False,
        ),
        preset_path,
    )
    monkeypatch.setattr(invivo_exporters, "load_preset", lambda p=None: load_preset(preset_path))

    # Mirror ~/.phy/ layout: plugin file in phy_plugins/, sibling invivo_exporters/ outside it
    import shutil

    test_plugins_dir = tmp_path / "phy_plugins"
    test_plugins_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(PLUGINS_DIR / "invivo_export_plugins.py", test_plugins_dir / "invivo_export_plugins.py")
    shutil.copytree(PLUGINS_DIR / "invivo_exporters", tmp_path / "invivo_exporters")

    ctrl = None
    try:
        with caplog.at_level(logging.WARNING, logger="phy"):
            ctrl = TemplateController(
                dir_path=phy_dir,
                dat_path=phy_dir / "recording.dat",
                sample_rate=20000.0,
                n_channels_dat=8,
                dtype="int16",
                plugins=["InVivoCustomExportPlugin"],
                plugin_dirs=[str(test_plugins_dir)],
                clear_cache=True,
                clear_state=True,
                enable_threading=False,
            )

        attached = list(getattr(ctrl, "attached_plugins", []))
        assert "InVivoCustomExportPlugin" in attached
        bad_warnings = [
            rec.getMessage()
            for rec in caplog.records
            if "InVivoCustomExportPlugin" in rec.getMessage()
            or "An error occurred when attaching plugin" in rec.getMessage()
        ]
        assert bad_warnings == [], f"Unexpected Phy plugin warnings: {bad_warnings}"

        ds_live = load_from_controller(ctrl, ExportOptions(formats=["tabular"], sync_catalog=False))
        assert ds_live.unit_ids == [0, 1]

        ctrl.supervisor.save()
        assert (out_dir / "tabular" / "units_summary.csv").is_file()
    finally:
        if ctrl is not None:
            for h in getattr(ctrl, "_log_handlers", []):
                logging.getLogger("phy").removeHandler(h)
                try:
                    h.close()
                except OSError:
                    pass
            if getattr(ctrl, "model", None) is not None and hasattr(ctrl.model, "close"):
                ctrl.model.close()


def test_cli_export_list_and_headless_run(tmp_path: Path) -> None:
    phy_dir, _, _, _ = _create_synthetic_phy_dir(tmp_path)
    cli_script = SCRIPTS_DIR / "export_phy_results.py"
    r1 = subprocess.run([sys.executable, str(cli_script), "--list-formats"], capture_output=True, text=True, check=True)
    assert "nwb" in r1.stdout and "pynapple" in r1.stdout

    out_dir = tmp_path / "cli_out"
    r2 = subprocess.run(
        [sys.executable, str(cli_script), str(phy_dir), "--formats", "tabular", "--output-dir", str(out_dir), "--no-sync-catalog"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert (out_dir / "tabular" / "units_summary.csv").is_file()
    assert "cli_out" in r2.stdout
