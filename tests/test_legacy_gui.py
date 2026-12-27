"""Tests for standalone `invivo_gui` (pure-Python spec loader, CLI builder, QC math, and offscreen Qt GUI)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from invivo_gui.spec_loader import (  # noqa: E402
    build_batch_jobs,
    build_cli_args,
    discover_all_script_specs,
    resolve_scripts_root,
)


def _create_mini_phy_dir(base_dir: Path) -> Path:
    phy_dir = base_dir / "phy_export"
    phy_dir.mkdir(parents=True, exist_ok=True)
    sr = 20000.0
    n_ch = 8
    (phy_dir / "params.py").write_text(
        "dat_path = r'recording.dat'\n"
        "n_channels_dat = 8\n"
        "dtype = 'int16'\n"
        "offset = 0\n"
        "sample_rate = 20000.0\n"
        "hp_filtered = True\n"
        "gain_to_uV = 0.195\n",
        encoding="utf-8",
    )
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
    np.save(phy_dir / "spike_times.npy", spike_samples[:, None])
    np.save(phy_dir / "spike_clusters.npy", spike_clusters)
    np.save(phy_dir / "spike_templates.npy", spike_clusters)
    np.save(phy_dir / "channel_map.npy", np.arange(n_ch, dtype=np.int32))
    np.save(phy_dir / "channel_shanks.npy", np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int32))
    np.save(phy_dir / "channel_positions.npy", np.array([[0, i * 25.0] for i in range(n_ch)], dtype=np.float32))
    t_wf = np.arange(-20, 40) / sr
    wf = -120.0 * np.exp(-(t_wf / 0.00025) ** 2)
    templates = np.zeros((3, 60, n_ch), dtype=np.float32)
    templates[0, :, 0] = wf
    templates[1, :, 4] = wf
    templates[2, :, 5] = 0.5 * wf
    np.save(phy_dir / "templates.npy", templates)
    pd.DataFrame({"cluster_id": [0, 1, 2], "group": ["good", "mua", "noise"]}).to_csv(
        phy_dir / "cluster_group.tsv", sep="\t", index=False
    )
    pd.DataFrame({"cluster_id": [0, 1, 2], "group": ["good", "mua", "noise"], "sh": [0, 1, 1], "snr": [9.5, 4.2, 1.1]}).to_csv(
        phy_dir / "cluster_info.tsv", sep="\t", index=False
    )
    return phy_dir


def test_spec_loader_discovers_all_scripts_and_all_params() -> None:
    """Pure-Python CI-safe test verifying all 12 tools & AST parameter completeness."""
    root = resolve_scripts_root(SCRIPTS_DIR)
    specs = discover_all_script_specs(root)
    ids = {s.id: s for s in specs}
    assert len(specs) == 12
    for expected_id in (
        "sort_silicon_probe",
        "sort_continuous_tetrode",
        "sort_tetrode_snippets_ms5_aligned",
        "sort_tetrode_snippets_ms5_scheme1",
        "sort_tetrode_snippets_waveclus3",
        "sort_tetrode_snippets",
        "convert_mclust_to_phy",
        "launch_phy",
        "cache_phy_waveforms",
        "install_phy_plugins",
        "export_phy_results",
        "check_plx_duration",
    ):
        assert expected_id in ids

    # Check key flags across continuous, snippet, waveclus3, mclust, and export
    si_names = {p.name for p in ids["sort_silicon_probe"].params}
    assert {
        "--data-path", "--sorter", "--ms5-scheme", "--denoising", "--no-apply-auto-groups",
        "--curation-method", "--auto-merge-mode", "--bad-channel-method",
        "--ks4-whitening-range", "--motion-preset", "--group-by-shank",
    }.issubset(si_names)

    tet_cont_names = {p.name for p in ids["sort_continuous_tetrode"].params}
    assert {
        "--curation-method", "--auto-merge-mode", "--bad-channel-method",
        "--ks4-whitening-range", "--group-by-shank", "--ks4-nearest-chans",
    }.issubset(tet_cont_names)

    aligned_names = {p.name for p in ids["sort_tetrode_snippets_ms5_aligned"].params}
    assert {
        "--data-path", "--align-oversample", "--scheme3-memory-blocks", "--apply-car",
        "--normalize-wires", "--channel-groups", "--channel-index-base", "--probe-file",
        "--cluster-engine", "--feature-window-ms", "--artifact-mad-sigma",
        "--remove-sync-artifacts", "--auto-merge-mode", "--curation-method",
        "--remove-duplicated-spikes",
    }.issubset(aligned_names)
    assert len(aligned_names) >= 50

    for tet_sid in (
        "sort_continuous_tetrode",
        "sort_tetrode_snippets_waveclus3",
        "sort_tetrode_snippets_ms5_scheme1",
        "sort_tetrode_snippets",
    ):
        tnames = {p.name for p in ids[tet_sid].params}
        assert {"--probe-file", "--channel-groups", "--channel-index-base"}.issubset(tnames), f"{tet_sid} missing custom grouping flags"

    wc_names = {p.name for p in ids["sort_tetrode_snippets_waveclus3"].params}
    assert {"--mintemp", "--maxtemp", "--tempstep", "--sw-cycles", "--template-type", "--matlab-workers"}.issubset(wc_names)
    assert len(wc_names) >= 40

    mc_names = {p.name for p in ids["convert_mclust_to_phy"].params}
    assert {"--input-dir", "--output-dir", "--mode", "--overlap-policy", "--curated-only"}.issubset(mc_names)

    exp_names = {p.name for p in ids["export_phy_results"].params}
    assert {"phy_dir", "--formats", "--groups", "--clusterless", "--dlc-csv"}.issubset(exp_names)


def test_build_cli_args_and_batch_jobs(tmp_path: Path) -> None:
    """Verify BooleanOptionalAction, store_true, positional args, launch_phy, and batch disambiguation."""
    specs = {s.id: s for s in discover_all_script_specs(SCRIPTS_DIR)}

    aligned = specs["sort_tetrode_snippets_ms5_aligned"]
    args = build_cli_args(
        aligned,
        {
            "--data-path": str(tmp_path / "rec.plx"),
            "--output-dir": str(tmp_path / "out"),
            "--apply-auto-groups": False,  # default True -> emits --no-apply-auto-groups
            "--apply-car": True,  # default False -> emits --apply-car
            "--save-full-waveforms": True,
            "--detect-threshold-sigma": 4.5,
        },
        extra_args="--tetrodes 1,2",
    )
    assert "--data-path" in args and "--no-apply-auto-groups" in args and "--apply-car" in args
    assert "--save-full-waveforms" in args and "--detect-threshold-sigma" in args
    assert "--tetrodes" in args and "1,2" in args

    # launch_phy auto-resolves directory -> params.py
    phy_dir = tmp_path / "phy_export"
    phy_dir.mkdir()
    (phy_dir / "params.py").write_text("sample_rate = 20000.0\n", encoding="utf-8")
    l_args = build_cli_args(specs["launch_phy"], {"params_or_phy_dir": str(phy_dir), "--n-spikes-waveforms": 2000})
    assert l_args[0].endswith("params.py")
    assert "--n-spikes-waveforms" in l_args and "2000" in l_args

    # Batch jobs disambiguate duplicate stems
    f1 = tmp_path / "d1" / "sess.plx"
    f2 = tmp_path / "d2" / "sess.plx"
    jobs = build_batch_jobs(
        aligned,
        [str(f1), str(f2)],
        str(tmp_path / "batch_out"),
        {"--n-channels": 32},
    )
    assert len(jobs) == 2
    assert jobs[0][1]["--output-dir"] != jobs[1][1]["--output-dir"]
    assert "sess_sort_tetrode_snippets_ms5_aligned" in jobs[0][1]["--output-dir"]
    assert "sess_2_sort_tetrode_snippets_ms5_aligned" in jobs[1][1]["--output-dir"]


def test_pure_qc_summary_and_probe_preview_math(tmp_path: Path) -> None:
    """Verify QC data loading, single-unit diagnostics, and probe preview coordinates."""
    pytest.importorskip("PyQt5")
    from invivo_gui.visualizers import build_probe_preview_coords, compute_unit_diagnostics, load_phy_qc_summary

    phy_dir = _create_mini_phy_dir(tmp_path)
    summary = load_phy_qc_summary(tmp_path)  # auto-resolves parent -> phy_export/
    assert summary["phy_dir"] == phy_dir.resolve()
    assert len(summary["unit_df"]) == 3
    assert set(summary["unit_df"]["group"]) == {"good", "mua", "noise"}

    diag = compute_unit_diagnostics(summary, 0, acg_win_ms=50.0)
    assert diag["unit_id"] == 0
    assert diag["wf_matrix"] is not None and diag["wf_matrix"].shape[0] == 60
    assert len(diag["isi_counts"]) == 50
    assert len(diag["acg_counts"]) > 10
    assert len(diag["rate_hz"]) >= 1

    xy_tet, grps_tet, _ = build_probe_preview_coords("tetrode", 16, probe_pitch=25.0, inter_tetrode_spacing=300.0)
    assert xy_tet.shape == (16, 2) and len(set(grps_tet.tolist())) == 4
    xy_si, _, _ = build_probe_preview_coords("silicon", 32, probe_type="staggered", probe_pitch=20.0)
    assert xy_si.shape == (32, 2) and len(set(xy_si[:, 0].tolist())) == 2


def test_gui_main_window_forms_and_visualizers_offscreen(tmp_path: Path) -> None:
    """Offscreen PyQt5 + Matplotlib workbench & concurrent 2-job subprocess execution test."""
    pytest.importorskip("PyQt5")
    pytest.importorskip("matplotlib")
    from PyQt5.QtWidgets import QApplication
    from invivo_gui.job_manager import JOB_DONE
    from invivo_gui.main_window import InVivoWorkbenchWindow

    app = QApplication.instance() or QApplication([])
    phy_dir = _create_mini_phy_dir(tmp_path)
    win = InVivoWorkbenchWindow(scripts_root=SCRIPTS_DIR, initial_phy_dir=phy_dir)
    try:
        # 1. Cycle through forms + preset save/load + search filter
        for sid in ("sort_silicon_probe", "sort_tetrode_snippets_ms5_aligned", "sort_tetrode_snippets_waveclus3"):
            win.select_script(sid)
            frm = win._forms[sid]
            frm.search_edit.setText("threshold")
            frm.search_edit.clear()
            preset_file = tmp_path / f"{sid}.json"
            frm.save_preset_json(preset_file)
            assert json.loads(preset_file.read_text(encoding="utf-8"))["script_id"] == sid
            frm.load_preset_json(preset_file)

        # 2. QC Visualizer & Probe Preview tabs
        assert win.qc_widget.kpi_labels["total"].text() == "3"
        assert win.qc_widget.kpi_labels["good"].text() == "1"
        win.probe_widget.sync_from_form_values("sort_silicon_probe", {"--probe-type": "staggered", "--n-channels": 32})

        # 3. Run 2 concurrent subprocess jobs via JobQueueManager
        win.job_manager.set_max_concurrent(2)
        exp_script = SCRIPTS_DIR / "export_phy_results.py"
        j1 = win.job_manager.enqueue(title="conc_1", script_id="export_phy_results", script_path=exp_script, argv=["--list-formats"])
        j2 = win.job_manager.enqueue(title="conc_2", script_id="export_phy_results", script_path=exp_script, argv=["--list-formats"])

        import time

        deadline = time.time() + 20.0
        while time.time() < deadline:
            app.processEvents()
            r1 = win.job_manager.get_job(j1)
            r2 = win.job_manager.get_job(j2)
            if r1 and r2 and r1.status == JOB_DONE and r2.status == JOB_DONE:
                break
            time.sleep(0.05)

        r1 = win.job_manager.get_job(j1)
        r2 = win.job_manager.get_job(j2)
        assert r1 is not None and r1.status == JOB_DONE
        assert r2 is not None and r2.status == JOB_DONE
        assert any("nwb" in ln for ln in r1.log_lines)
        assert any("pynapple" in ln for ln in r2.log_lines)

        # 4. TetrodeGroupEditorWidget offscreen test (custom grouping, conflict check, JSON save/load, form apply)
        ed = win.group_editor
        ed.sp_nch.setValue(8)
        ed.rb_custom.setChecked(True)
        ed.text_edit.setText("1,2,4,5; 0,3,6,7")
        assert ed.get_groups_0based() == [[1, 2, 4, 5], [0, 3, 6, 7]]
        assert ed.grp_table.rowCount() == 2

        # Duplicate channel should show error banner
        ed.text_edit.setText("1,2,4,5; 1,3,6,7")
        assert "冲突" in ed.lbl_status.text()

        # Restore valid and roundtrip official ProbeInterface JSON
        ed.text_edit.setText("1,2,4,5; 0,3,6,7")
        probe_json = tmp_path / "mouse_custom.json"
        from tetrode_grouping import build_tetrode_probegroup, save_tetrode_probegroup

        save_tetrode_probegroup(build_tetrode_probegroup(ed.get_groups_0based()), probe_json)
        ed.load_probe_file(probe_json)
        assert ed.get_groups_0based() == [[1, 2, 4, 5], [0, 3, 6, 7]]

        # Apply to continuous tetrode form
        win.select_script("sort_continuous_tetrode")
        win._apply_channel_groups_to_form(ed.get_formatted_spec(), ed.index_base)
        assert win._forms["sort_continuous_tetrode"].get_values()["--channel-groups"] == "1,2,4,5; 0,3,6,7"
    finally:
        win.job_manager.shutdown_all()
        win.close()
        app.processEvents()
