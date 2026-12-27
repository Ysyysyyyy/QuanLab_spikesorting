"""Tests for UMAP+HDBSCAN sklearn>=1.8 fix, `InVivoCurationPlugin`, `InVivoPhyUXGuardPlugin`, and `nf-ephys phy`."""

from __future__ import annotations

from pathlib import Path
import re
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PLUGINS_DIR = REPO_ROOT / "plugins"
if str(PLUGINS_DIR) not in sys.path:
    sys.path.insert(0, str(PLUGINS_DIR))

import invivo_tetrode_plugins as itp  # noqa: E402
import invivo_curation_plugins as icp  # noqa: E402


def _make_mock_controller(sr: float = 20000.0, duration_s: float = 20.0):
    """Build a lightweight mock Phy controller for headless unit tests."""
    rng = np.random.default_rng(123)
    n0, n1, n2 = 200, 180, 150
    t0 = np.sort(rng.uniform(0.05, duration_s - 0.05, size=n0))
    t1 = np.sort(rng.uniform(0.05, duration_s - 0.05, size=n1))
    t2 = np.sort(rng.uniform(0.05, duration_s - 0.05, size=n2))
    # Enforce clean refractory on cluster 0 and 1, heavy violations on cluster 2
    t0 = t0[np.concatenate([[True], np.diff(t0) > 0.003])]
    t1 = t1[np.concatenate([[True], np.diff(t1) > 0.003])]
    t2_extra = t2[:40] + 0.0006
    t2 = np.sort(np.concatenate([t2, t2_extra]))

    samples = np.round(np.concatenate([t0, t1, t2]) * sr).astype(np.int64)
    clusters = np.concatenate([
        np.zeros(len(t0), dtype=np.int32),
        np.ones(len(t1), dtype=np.int32),
        np.full(len(t2), 2, dtype=np.int32),
    ])
    amps = np.concatenate([
        rng.normal(120.0, 10.0, len(t0)),
        rng.normal(90.0, 8.0, len(t1)),
        rng.normal(25.0, 5.0, len(t2)),
    ]).astype(np.float32)

    spc = {c: np.where(clusters == c)[0] for c in (0, 1, 2)}
    t_wf = np.arange(-20, 40) / sr
    # Pyramidal-like wide waveform (t2p ~ 0.65 ms) for c0, narrow interneuron (~0.25 ms) for c1, flat noise for c2
    wf_pyr = (-100.0 * np.exp(-(t_wf / 0.00022) ** 2) + 35.0 * np.exp(-((t_wf - 0.00065) / 0.0003) ** 2))
    wf_int = (-90.0 * np.exp(-(t_wf / 0.00010) ** 2) + 45.0 * np.exp(-((t_wf - 0.00025) / 0.00012) ** 2))
    wf_noise = np.zeros_like(t_wf)
    wf_map = {0: wf_pyr, 1: wf_int, 2: wf_noise}

    def _get_mean_waveforms(cid):
        w = np.zeros((1, len(t_wf), 4), dtype=np.float32)
        w[0, :, 0] = wf_map.get(int(cid), wf_noise)
        return SimpleNamespace(data=w)

    class _Meta:
        fields = ("group", "snr")

        def __init__(self):
            self._d = {"group": {0: "good", 1: "unsorted", 2: "noise"}, "snr": {0: 8.5, 1: 6.2, 2: 1.2}}

        def get(self, field, cid):
            return self._d.get(field, {}).get(int(cid))

    model = SimpleNamespace(
        sample_rate=sr,
        duration=duration_s,
        spike_samples=samples,
        amplitudes=amps,
        n_channels=8,
        channel_shanks=np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int32),
        dir_path=None,
    )
    clustering = SimpleNamespace(cluster_ids=[0, 1, 2], spikes_per_cluster=spc, spike_clusters=clusters)
    supervisor = SimpleNamespace(
        clustering=clustering,
        cluster_meta=_Meta(),
        selected=[0, 1],
        columns=["id", "n_spikes", "fr", "amp"],
    )
    return SimpleNamespace(
        model=model,
        supervisor=supervisor,
        _get_mean_waveforms=_get_mean_waveforms,
        get_best_channels=lambda cid: [0, 1, 2, 3] if int(cid) != 2 else [4, 5, 6, 7],
    )


# =============================================================================
# Fast Minimal-CI Safe Tests (Run in GitHub Actions without heavy dependencies)
# =============================================================================
def test_sklearn_force_all_finite_compat_shim(monkeypatch):
    """Verify `_sklearn_force_all_finite_compat` remaps `force_all_finite` -> `ensure_all_finite` cleanly."""
    calls = []

    def fake_check_array(X, *, ensure_all_finite=True, **kwargs):
        calls.append(ensure_all_finite)
        return X

    fake_val = ModuleType("sklearn.utils.validation")
    fake_val.check_array = fake_check_array
    fake_utils = ModuleType("sklearn.utils")
    fake_utils.validation = fake_val
    fake_utils.check_array = fake_check_array
    fake_sk = ModuleType("sklearn")
    fake_sk.utils = fake_utils
    fake_umap_sub = ModuleType("umap.umap_")
    fake_umap_sub.check_array = fake_check_array

    monkeypatch.setitem(sys.modules, "sklearn", fake_sk)
    monkeypatch.setitem(sys.modules, "sklearn.utils", fake_utils)
    monkeypatch.setitem(sys.modules, "sklearn.utils.validation", fake_val)
    monkeypatch.setitem(sys.modules, "umap.umap_", fake_umap_sub)

    with itp._sklearn_force_all_finite_compat():
        out = fake_umap_sub.check_array(np.ones((3, 2)), force_all_finite=False)
        assert out.shape == (3, 2)
        assert calls == [False]

    # Must restore original check_array on exit
    assert fake_umap_sub.check_array is fake_check_array
    assert fake_val.check_array is fake_check_array


def test_amplitude_outlier_stripper_modes():
    rng = np.random.default_rng(0)
    core = rng.normal(-100.0, 5.0, size=200)
    amps = np.concatenate([core, [-3500.0, 2800.0, -5.0]])

    lbl_mad = icp._strip_amplitude_outliers(amps, method="mad", lower_mult=4.0, upper_mult=4.0)
    assert set(np.unique(lbl_mad)) == {0, 1}
    assert lbl_mad[-3:].tolist() == [1, 1, 1]

    lbl_iqr = icp._strip_amplitude_outliers(amps, method="iqr", lower_mult=3.0, upper_mult=3.0)
    assert lbl_iqr[-3:].tolist() == [1, 1, 1]

    lbl_pct = icp._strip_amplitude_outliers(amps, method="percentile", lower_pct=1.0, upper_pct=99.0)
    assert np.sum(lbl_pct == 1) >= 2

    lbl_man = icp._strip_amplitude_outliers(amps, method="manual", manual_min=-150.0, manual_max=-50.0)
    assert lbl_man[-3:].tolist() == [1, 1, 1]

    lbl_abs = icp._strip_amplitude_outliers(amps, method="manual", manual_min=50.0, manual_max=150.0, use_abs=True)
    assert lbl_abs[-3:].tolist() == [1, 1, 1]


def test_waveform_template_residual_stripper():
    t = np.linspace(-1.0, 1.0, 60)
    tmpl = -100.0 * np.exp(-(t / 0.2) ** 2)
    rng = np.random.default_rng(1)
    good = tmpl[None, :, None] + rng.normal(0.0, 4.0, size=(80, 60, 4))
    outliers = np.vstack([
        rng.normal(0.0, 50.0, size=(3, 60, 4)),  # noise / artifact
        -400.0 * tmpl[None, :, None] / 100.0 + np.zeros((2, 60, 4)),  # inverted / huge
    ])
    wfs = np.concatenate([good, outliers], axis=0)
    lbl = icp._strip_waveform_residual_outliers(wfs, min_corr=0.65, max_rel_l2=0.85, mode="either")
    assert set(np.unique(lbl)) == {0, 1}
    assert np.all(lbl[-5:] == 1)
    assert np.sum(lbl[:80] == 1) <= 2


def test_duplicate_and_sync_artifact_peeler():
    sr = 20000.0
    # Selected cluster spikes: pair at 1.0000s and 1.00015s (0.15 ms duplicate), plus sync spike at 5.0000s
    samples = np.array([10000, 20000, 20003, 40000, 60000, 100000], dtype=np.int64)
    features = np.array([
        [0.0, 0.0],
        [0.1, 0.0],   # close to centroid
        [5.0, 5.0],   # duplicate further from centroid -> peeled!
        [0.0, 0.1],
        [-0.1, 0.0],
        [0.0, -0.1],
    ])
    # Global spikes at sample 100000 across 4 different shanks (within 0.5 ms)
    all_samples = np.array([10000, 20000, 20003, 40000, 60000, 100000, 100002, 100004, 100005], dtype=np.int64)
    all_shanks = np.array([0, 0, 0, 0, 0, 0, 1, 2, 3], dtype=np.int64)

    lbl = icp._peel_duplicate_and_sync_artifacts(
        samples,
        features,
        all_spike_samples=all_samples,
        all_spike_shanks=all_shanks,
        sr=sr,
        dup_ms=0.3,
        peel_duplicates=True,
        peel_sync=True,
        sync_ms=0.5,
        min_sync_shanks=3,
    )
    assert lbl.tolist() == [0, 0, 1, 0, 0, 1]


def test_time_epoch_window_and_cut_split():
    t = np.array([5.0, 15.0, 45.0, 75.0, 120.0])
    lbl_win = icp._split_time_drift_or_epoch(t, None, mode="epoch_window", t_start_sec=10.0, t_end_sec=60.0)
    assert lbl_win.tolist() == [0, 1, 1, 0, 0]

    lbl_cut = icp._split_time_drift_or_epoch(t, None, mode="time_cut", t_start_sec=50.0)
    assert lbl_cut.tolist() == [0, 0, 0, 1, 1]


def test_merge_diagnostics_same_vs_distinct_units():
    ctrl = _make_mock_controller()
    diag = icp._compute_merge_diagnostics(ctrl, [0, 1])
    assert diag["cluster_ids"] == [0, 1]
    assert len(diag["pairs"]) == 1
    assert "verdict" in diag
    assert "q_gain" in diag and "q_gain" in diag["pairs"][0]
    assert "merged_rp_contam" in diag
    assert diag["merged_spikes"] > 0


def test_duplicate_peeler_official_si_method():
    sr = 20000.0
    samples = np.array([1000, 1003, 5000, 5004, 10000], dtype=np.int64)
    lbl = icp._peel_duplicate_and_sync_artifacts(
        samples, None, sr=sr, dup_ms=0.3, dup_method="si_keep_first", peel_duplicates=True, peel_sync=False
    )
    assert lbl.tolist() == [0, 1, 0, 1, 0]


def test_shortcut_zero_collision_audit():
    """Verify zero shortcut collisions across Phy built-ins, Qt menus, and all 3 plugin files."""
    phy_reserved = {
        "g", "k", "l", "c", "f", "s", "m", "w", "o", "a", "r", "h", "?",
        "alt+n", "alt+m", "alt+g", "alt+u",
        "ctrl+n", "ctrl+m", "ctrl+g", "ctrl+u",
        "ctrl+alt+n", "ctrl+alt+m", "ctrl+alt+g", "ctrl+alt+u",
        "ctrl+z", "ctrl+y", "ctrl+shift+z", "ctrl+s",
        # Windows Qt top-bar menu mnemonics
        "alt+f", "alt+e", "alt+c", "alt+v", "alt+h",
    }
    found: dict[str, str] = {}
    for fname in ("invivo_tetrode_plugins.py", "invivo_curation_plugins.py", "invivo_export_plugins.py"):
        src = (PLUGINS_DIR / fname).read_text(encoding="utf-8")
        for m in re.finditer(r'shortcut\s*=\s*["\']([^"\']+)["\']', src):
            sc = m.group(1).strip().lower()
            assert sc not in phy_reserved, f"Shortcut {sc} in {fname} collides with Phy/Qt reserved shortcut!"
            assert sc not in found, f"Duplicate shortcut {sc} in {fname} and {found[sc]}!"
            found[sc] = fname
    assert len(found) >= 19


def test_ux_guard_group_column_column_prefs_and_amplitude_keyerror_guard(tmp_path):
    ctrl = _make_mock_controller()
    # Test column prefs round-trip
    prefs_file = tmp_path / "invivo_column_prefs.json"
    icp.save_column_prefs(["depth", "snr"], preset="custom", path=prefs_file)
    loaded = icp.load_column_prefs(prefs_file)
    assert loaded == {"preset": "custom", "hidden_columns": ["depth", "snr"]}

    # Test hidden set computation preserves id & similarity
    cols = ["id", "group", "sh", "ch", "depth", "n_spikes", "fr", "amp", "snr", "extra_col", "similarity"]
    hidden_min = icp._compute_hidden_set_for_preset(cols, "minimal")
    assert "extra_col" in hidden_min and "id" not in hidden_min and "similarity" not in hidden_min

    # Test UXGuard restores 'group' column + protects AmplitudeView from stale cluster_id KeyError
    guard = icp.InVivoPhyUXGuardPlugin()
    guard.attach_to_controller(ctrl)
    assert "group" in ctrl.supervisor.columns and ctrl.supervisor.columns.index("group") == 1

    class AmplitudeView:
        def __init__(self):
            self.cluster_ids = [0, 999]  # 999 deleted after split/merge!
            self.plotted_with = None
            self.canvas = SimpleNamespace(panzoom=SimpleNamespace(bounds=None, set_constrain_bounds=lambda b: setattr(self.canvas.panzoom, "bounds", b)))

        def plot(self):
            if any(c not in ctrl.supervisor.clustering.spikes_per_cluster for c in self.cluster_ids):
                raise KeyError(999)
            self.plotted_with = list(self.cluster_ids)

    amp_view = AmplitudeView()
    gui = SimpleNamespace(views=[amp_view], view_actions=SimpleNamespace(add=lambda *a, **kw: None))
    # Trigger registered listeners manually via phylib.utils.event when phylib is installed
    try:
        from phylib.utils.event import emit
    except ImportError:
        emit = None
    if emit is not None:
        emit("gui_ready", ctrl, gui)
        assert amp_view.canvas.panzoom.bounds == (-2, -1e4, +2, +1e4)
        amp_view.plot()  # Must NOT raise KeyError(999)!
        assert amp_view.plotted_with == [0]


def test_cli_nf_ephys_phy_registered():
    from neuroflow_ephys.cli import _build_parser

    parser = _build_parser()
    ns, unk = parser.parse_known_args(["phy", "demo/params.py", "--n-spikes-waveforms", "2000"])
    assert ns.command == "phy"
    assert "demo/params.py" in unk


# =============================================================================
# Full Scientific-Env Tests (Skipped cleanly in minimal GitHub Actions CI)
# =============================================================================
def test_umap_hdbscan_with_simulated_sklearn18_no_force_all_finite(monkeypatch):
    """Reproduce exact `TypeError: check_array() got ... force_all_finite` and verify fix."""
    pytest.importorskip("umap")
    pytest.importorskip("sklearn")
    import sklearn.utils.validation as sk_val
    import umap.umap_ as umap_mod

    orig_ca = sk_val.check_array

    def strict_sklearn18_check_array(array, *args, ensure_all_finite=True, **kwargs):
        if "force_all_finite" in kwargs:
            raise TypeError("check_array() got an unexpected keyword argument 'force_all_finite'")
        return orig_ca(array, *args, **kwargs)

    monkeypatch.setattr(sk_val, "check_array", strict_sklearn18_check_array)
    monkeypatch.setattr(umap_mod, "check_array", strict_sklearn18_check_array)

    rng = np.random.default_rng(7)
    X = np.vstack([rng.normal(-5.0, 0.4, (60, 6)), rng.normal(5.0, 0.4, (60, 6))])
    labels = itp._recluster_umap_hdbscan(X, n_neighbors=10, min_cluster_size=15, min_samples=5, random_state=42)
    assert len(labels) == 120
    assert len(np.unique(labels)) >= 2
    # High purity separation between the two halves
    acc = max(np.mean(labels[:60] == labels[0]), np.mean(labels[60:] == labels[60]))
    assert acc >= 0.95


def test_isolation_forest_and_lof_strip_halo():
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(11)
    core = rng.normal(0.0, 0.5, size=(180, 6))
    halo = rng.uniform(5.0, 8.0, size=(12, 6))
    X = np.vstack([core, halo])

    lbl_if = icp._strip_isolation_forest(X, contamination=0.06, random_state=42)
    assert np.sum(lbl_if[-12:] == 1) >= 10

    lbl_lof = icp._strip_local_outlier_factor(X, n_neighbors=15, contamination=0.06)
    assert np.sum(lbl_lof[-12:] == 1) >= 10


def test_direct_hdbscan_and_optics_split():
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(22)
    X = np.vstack([rng.normal(-4.0, 0.4, (60, 5)), rng.normal(4.0, 0.4, (60, 5))])

    lbl_h = icp._recluster_direct_density(X, algorithm="hdbscan", min_cluster_size=15, min_samples=5)
    assert len(np.unique(lbl_h)) >= 2

    lbl_o = icp._recluster_direct_density(X, algorithm="optics", min_cluster_size=15, min_samples=5)
    assert len(np.unique(lbl_o)) >= 2


def test_time_feature_drift_gmm_split():
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(33)
    t = np.concatenate([np.linspace(0.0, 40.0, 50), np.linspace(60.0, 100.0, 50)])
    X = np.vstack([rng.normal(-2.0, 0.3, (50, 4)), rng.normal(2.0, 0.3, (50, 4))])
    lbl = icp._split_time_drift_or_epoch(t, X, mode="time_feature_cluster", n_clusters=2, method="gmm")
    assert len(np.unique(lbl)) == 2
    assert np.mean(lbl[:50] == lbl[0]) == 1.0


def test_official_qc_suite_bombcell_ibl_allen_cellexplorer():
    pytest.importorskip("spikeinterface")
    ctrl = _make_mock_controller()
    df, meta = icp._compute_official_qc_table(ctrl, cluster_ids=[0, 1, 2])
    assert list(df.index) == [0, 1, 2]
    for col in (
        "bombcell_label", "ibl_label", "allen_label", "cellexplorer_type",
        "presence_ratio", "rp_contamination", "noise_cutoff_ratio",
        "num_positive_peaks", "num_negative_peaks", "waveform_baseline_flatness",
        "acg_tau_rise_ms", "acg_fit_r2",
    ):
        assert col in df.columns
    # Verify official template.metrics actually populated (non-NaN) on somatic cluster 0
    assert np.isfinite(df.loc[0, "waveform_baseline_flatness"])
    assert np.isfinite(df.loc[0, "peak_after_to_trough_ratio"])
    assert df.loc[0, "cellexplorer_type"] in ("Pyramidal Cell", "Wide Interneuron")
    assert df.loc[1, "cellexplorer_type"] == "Narrow Interneuron"
    assert df.loc[2, "bombcell_label"] in ("noise", "mua")
    assert "bombcell_active_metrics" in meta and "ibl" in meta and "allen" in meta


def test_phylib_ccg_and_cellexplorer_triple_exp_fit():
    pytest.importorskip("phylib")
    pytest.importorskip("scipy")
    sr = 20000.0
    # Generate 2000 spikes with refractory + rise around tau_rise ~ 3 ms
    rng = np.random.default_rng(42)
    isis = rng.exponential(0.03, size=2000) + 0.002
    samples = np.round(np.cumsum(isis) * sr).astype(np.int64)
    counts, edges = icp._compute_ccg_official(samples, samples, sr=sr, window_ms=50.0, bin_ms=0.5, same_cluster=True)
    assert len(counts) >= 199
    assert counts[len(counts) // 2] == 0  # central self-pair excluded
    tau_rise, r2 = icp._fit_cellexplorer_acg_triple_exp(samples, sr=sr)
    assert np.isfinite(tau_rise) and tau_rise > 0.0
    assert np.isfinite(r2)


def test_qt_curation_dialogs_offscreen(monkeypatch):
    pytest.importorskip("PyQt5")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PyQt5.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    assert app is not None
    # Verify ParamSpec defaults resolve cleanly
    for specs in (
        icp.AMP_CUTOFF_SPECS,
        icp.WAVEFORM_RESIDUAL_SPECS,
        icp.ISOLATION_FOREST_SPECS,
        icp.LOF_SPECS,
        icp.DUP_SYNC_PEEL_SPECS,
        icp.DIRECT_DENSITY_SPECS,
        icp.TIME_DRIFT_SPECS,
    ):
        defs = itp.get_default_params(specs)
        assert len(defs) == len(specs)


def test_load_auto_merge_suggestions_and_snippet_baseline_window(tmp_path: Path):
    """Verify Alt+P reads `auto_merge_suggestions.tsv` and 40kHz Plexon snippet flatness is accurate."""
    phy_dir = tmp_path / "phy_sugg"
    phy_dir.mkdir()
    (phy_dir / "auto_merge_suggestions.tsv").write_text(
        "cluster_a\tcluster_b\ttetrode\tpreset\tcos_sim\ttemplate_diff\tpresence_dist_s\tn_spikes_a\tn_spikes_b\tstatus\n"
        "0\t1\t1\ttemporal_splits\t0.98\t0.05\t12.0\t200\t210\tsuggested\n"
        "1\t2\t1\tsimilarity_correlograms\t0.92\t0.11\t5.0\t210\t180\tmerged\n"
        "0\t99\t1\ttemporal_splits\t0.90\t0.12\t10.0\t200\t150\tsuggested\n",
        encoding="utf-8",
    )
    ctrl = _make_mock_controller()
    ctrl.model.dir_path = phy_dir
    rows = icp._load_auto_merge_suggestions(ctrl)
    assert len(rows) == 1
    assert rows[0]["cluster_a"] == 0 and rows[0]["cluster_b"] == 1

    # 56-pt 40 kHz Plexon snippet (trough at sample 17 = 0.425 ms) must yield low baseline flatness
    pytest.importorskip("scipy")
    pytest.importorskip("spikeinterface")
    t_ax = np.arange(56, dtype=np.float64)
    wf_1d = -120.0 * np.exp(-0.5 * ((t_ax - 17.0) / 2.2) ** 2) + 45.0 * np.exp(-0.5 * ((t_ax - 32.0) / 4.5) ** 2)
    wf_2d = wf_1d[:, None] * np.array([1.0, 0.4, 0.2, 0.1])[None, :]
    tm = icp._compute_official_template_metrics_for_cluster(wf_2d, sr=40000.0)
    assert np.isfinite(tm["waveform_baseline_flatness"])
    assert tm["waveform_baseline_flatness"] < 0.1
