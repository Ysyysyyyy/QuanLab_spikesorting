"""Comprehensive unit and end-to-end tests for `sort_tetrode_snippets_ms5_aligned.py` and legacy snippet AST hygiene."""

from __future__ import annotations

import ast
import builtins
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
ENGINES_DIR = ROOT_DIR / "src" / "neuroflow_ephys" / "engines"
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def test_ast_no_undefined_names_across_all_4_snippet_engines() -> None:
    """CI-safe AST check guaranteeing zero undefined local/global names in all 4 snippet engines."""
    builtins_set = set(dir(builtins)) | {"__file__", "__name__", "__package__"}
    for fn in (
        "sort_tetrode_snippets_ms5_aligned.py",
        "sort_tetrode_snippets_ms5_scheme1.py",
        "sort_tetrode_snippets_waveclus3.py",
        "sort_tetrode_snippets.py",
    ):
        tree = ast.parse((ENGINES_DIR / fn).read_text(encoding="utf-8"), filename=fn)
        top_defs: set[str] = set()
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                top_defs.add(node.name)
            elif isinstance(node, ast.Import):
                for a in node.names:
                    top_defs.add(a.asname or a.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                for a in node.names:
                    top_defs.add(a.asname or a.name)
            elif isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        top_defs.add(t.id)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                top_defs.add(node.target.id)
            elif isinstance(node, (ast.Try, ast.If)):
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Import):
                        for a in sub.names:
                            top_defs.add(a.asname or a.name.split(".")[0])
                    elif isinstance(sub, ast.ImportFrom):
                        for a in sub.names:
                            top_defs.add(a.asname or a.name)
                    elif isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                        top_defs.add(sub.id)
                    elif isinstance(sub, (ast.FunctionDef, ast.ClassDef)):
                        top_defs.add(sub.name)

        issues = []
        for node in tree.body:
            if not isinstance(node, ast.FunctionDef):
                continue
            bound = set(top_defs) | builtins_set
            for a in list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs):
                bound.add(a.arg)
            if node.args.vararg:
                bound.add(node.args.vararg.arg)
            if node.args.kwarg:
                bound.add(node.args.kwarg.arg)
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                    bound.add(sub.id)
                elif isinstance(sub, ast.ExceptHandler) and sub.name:
                    bound.add(sub.name)
                elif isinstance(sub, (ast.FunctionDef, ast.ClassDef)):
                    bound.add(sub.name)
                elif isinstance(sub, ast.Import):
                    for al in sub.names:
                        bound.add(al.asname or al.name.split(".")[0])
                elif isinstance(sub, ast.ImportFrom):
                    for al in sub.names:
                        bound.add(al.asname or al.name)
                elif isinstance(sub, ast.arg):
                    bound.add(sub.arg)
            undef = [
                (sub.id, sub.lineno)
                for sub in ast.walk(node)
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load) and sub.id not in bound
            ]
            if undef:
                issues.append((node.name, undef))
        assert not issues, f"{fn} has undefined names: {issues}"


def _make_two_unit_waveforms(
    n_per_unit: int = 120,
    n_pts: int = 56,
    fs: float = 40000.0,
    seed: int = 0,
    bidirectional: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate clean 4-wire tetrode waveforms for 2 distinct units."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_pts, dtype=np.float32)
    wf_neg = -140.0 * np.exp(-0.5 * ((t - 17.0) / 2.2) ** 2) + 50.0 * np.exp(-0.5 * ((t - 31.0) / 4.5) ** 2)
    if bidirectional:
        wf_u2 = +135.0 * np.exp(-0.5 * ((t - 17.0) / 2.2) ** 2) - 45.0 * np.exp(-0.5 * ((t - 31.0) / 4.5) ** 2)
        g1 = np.array([1.0, 0.35, 0.15, 0.1], dtype=np.float32)
        g2 = np.array([0.2, 0.95, 0.4, 0.1], dtype=np.float32)
    else:
        wf_u2 = -130.0 * np.exp(-0.5 * ((t - 17.0) / 2.0) ** 2) + 40.0 * np.exp(-0.5 * ((t - 29.0) / 4.0) ** 2)
        g1 = np.array([1.0, 0.2, 0.1, 0.05], dtype=np.float32)
        g2 = np.array([0.1, 0.15, 1.0, 0.4], dtype=np.float32)

    w1 = wf_neg[None, :, None] * g1[None, None, :] + rng.normal(0.0, 6.0, size=(n_per_unit, n_pts, 4)).astype(np.float32)
    w2 = wf_u2[None, :, None] * g2[None, None, :] + rng.normal(0.0, 6.0, size=(n_per_unit, n_pts, 4)).astype(np.float32)
    wfs = np.concatenate([w1, w2], axis=0)
    truth = np.concatenate([np.ones(n_per_unit, dtype=np.int32), np.full(n_per_unit, 2, dtype=np.int32)])
    return wfs, truth


def test_core_window_pca_and_dead_wire_mask() -> None:
    pytest.importorskip("mountainsort5")
    pytest.importorskip("spikeinterface")
    from neuroflow_ephys.engines import sort_tetrode_snippets_ms5_aligned as mod

    assert mod.parse_feature_window_slice("-0.25,0.65", n_pts=56, sampling_rate=40000.0, anchor_sample=17) == (7, 43)
    assert mod.parse_feature_window_slice("none", n_pts=56, sampling_rate=40000.0, anchor_sample=17) == (0, 56)

    wfs, _ = _make_two_unit_waveforms(n_per_unit=60)
    wfs[:, :, 3] = 0.0  # Dead/zeroed 4th wire
    alive = mod.detect_dead_wires_mask(wfs)
    assert alive.tolist() == [True, True, True, False]

    weights = np.where(alive, 1.0, 0.0).astype(np.float32)
    feat = mod.compute_pca_features_normalized(
        wfs, wire_scales=None, npca=12, feat_slice=(7, 43), wire_weights=weights
    )
    assert feat.shape == (120, 12)
    assert np.isfinite(feat).all()


def test_extreme_amplitude_artifact_isolation_preserves_pyramidal_and_pca() -> None:
    pytest.importorskip("mountainsort5")
    pytest.importorskip("spikeinterface")
    from neuroflow_ephys.engines import sort_tetrode_snippets_ms5_aligned as mod

    wfs, _ = _make_two_unit_waveforms(n_per_unit=100)
    # Add realistic 400 uV pyramidal spikes (MUST NOT be flagged!)
    rng = np.random.default_rng(1)
    t = np.arange(56, dtype=np.float32)
    pyr = -390.0 * np.exp(-0.5 * ((t - 17.0) / 2.2) ** 2)
    wfs_pyr = pyr[None, :, None] * np.array([1.0, 0.5, 0.2, 0.1], dtype=np.float32)[None, None, :] + rng.normal(
        0.0, 5.0, size=(30, 56, 4)
    ).astype(np.float32)
    # Add +/- 4500 uV chewing/motion artifact clips (MUST be flagged!)
    wfs_art = rng.normal(0.0, 10.0, size=(10, 56, 4)).astype(np.float32)
    wfs_art[:, 15:25, :] = 4500.0
    all_wfs = np.concatenate([wfs, wfs_pyr, wfs_art], axis=0)

    art_mask, info = mod.detect_extreme_amplitude_artifacts(all_wfs, mad_sigma_mult=12.0)
    assert info["n_artifacts"] == 10
    assert not np.any(art_mask[:230])
    assert np.all(art_mask[230:])


def test_cross_tetrode_sync_artifact_isolation() -> None:
    pytest.importorskip("mountainsort5")
    pytest.importorskip("spikeinterface")
    from neuroflow_ephys.engines import sort_tetrode_snippets_ms5_aligned as mod

    # 4 tetrodes firing at tick 10_000 (+/- 5 ticks) -> sync artifact; plus independent events
    ts_dict = {
        0: np.array([1000, 10000, 50000], dtype=np.int64),
        1: np.array([2000, 10003, 50004], dtype=np.int64),  # 50000/50004 is only 2 tetrodes -> kept!
        2: np.array([3000, 10008, 80000], dtype=np.int64),
        3: np.array([4000, 10012, 90000], dtype=np.int64),
    }
    masks = mod.detect_cross_tetrode_sync_artifacts(ts_dict, sync_window_ticks=20, min_tetrodes=4)
    for t_i in range(4):
        assert masks[t_i].tolist() == [False, True, False]


def test_all_4_clustering_engines_and_bidirectional_polarity() -> None:
    pytest.importorskip("mountainsort5")
    pytest.importorskip("spikeinterface")
    pytest.importorskip("sklearn")
    from neuroflow_ephys.engines import sort_tetrode_snippets_ms5_aligned as mod

    wfs, truth = _make_two_unit_waveforms(n_per_unit=100, bidirectional=False)
    feat = mod.compute_pca_features_normalized(wfs, wire_scales=None, npca=12, feat_slice=(7, 43))

    # 1. isosplit6
    lbl_iso = mod.run_clustering_backend("isosplit6", feat, npca_per_subdivision=10)
    assert len(np.unique(lbl_iso[lbl_iso > 0])) == 2
    acc_iso = max(np.mean((lbl_iso[:100] == lbl_iso[0]) & (lbl_iso[100:] == lbl_iso[100])), 0.0)
    assert acc_iso >= 0.95

    # 2. hdbscan (with diffuse noise outliers -> label 0!)
    rng = np.random.default_rng(9)
    noise_pts = rng.uniform(-800.0, 800.0, size=(15, feat.shape[1])).astype(np.float32)
    feat_with_noise = np.vstack([feat, noise_pts])
    lbl_hdb = mod.run_clustering_backend(
        "hdbscan", feat_with_noise, npca_per_subdivision=10,
        engine_kwargs={"hdbscan_min_cluster_size": 25, "hdbscan_min_samples": 10},
    )
    assert len(np.unique(lbl_hdb[lbl_hdb > 0])) == 2
    assert np.sum(lbl_hdb[200:] == 0) >= 10

    # 3. klustakwik (if binary present)
    if mod._find_klustakwik_executable() is not None:
        wfs_kk, _ = _make_two_unit_waveforms(n_per_unit=250, bidirectional=False, seed=3)
        feat_kk = mod.compute_pca_features_normalized(wfs_kk, wire_scales=None, npca=8, feat_slice=(7, 43))
        lbl_kk = mod.run_clustering_backend(
            "klustakwik", feat_kk, npca_per_subdivision=10,
            engine_kwargs={"kk_min_clusters": 2, "kk_max_clusters": 4, "kk_penalty_k_log_n": 1.0},
        )
        assert len(np.unique(lbl_kk[lbl_kk > 0])) >= 2
        assert np.mean(lbl_kk[:250] == lbl_kk[0]) >= 0.95

    # 4. waveclus3_spc (if binary present)
    if mod._find_waveclus_spc_executable() is not None:
        lbl_wc_pca = mod.run_clustering_backend(
            "waveclus3_spc", feat, npca_per_subdivision=10,
            engine_kwargs={"wc_features": "pca", "wc_min_clus": 20},
        )
        assert len(np.unique(lbl_wc_pca[lbl_wc_pca > 0])) >= 2
        lbl_wc_wav = mod.run_clustering_backend(
            "waveclus3_spc", feat, npca_per_subdivision=10,
            t_waveforms_4ch=wfs, block_active_inds=np.arange(len(wfs), dtype=np.int64),
            feat_slice=(7, 43),
            engine_kwargs={"wc_features": "wav", "wc_min_clus": 20},
        )
        assert len(np.unique(lbl_wc_wav[lbl_wc_wav > 0])) >= 2

    # 5. Bidirectional negative + positive spikes
    wfs_bi, _ = _make_two_unit_waveforms(n_per_unit=80, bidirectional=True)
    feat_bi = mod.compute_pca_features_normalized(wfs_bi, wire_scales=None, npca=12, feat_slice=(7, 43))
    lbl_bi = mod.run_clustering_backend("isosplit6", feat_bi, npca_per_subdivision=10)
    assert len(np.unique(lbl_bi[lbl_bi > 0])) == 2


def test_official_duplicate_peeling_keeps_100pct_events() -> None:
    pytest.importorskip("spikeinterface")
    from spikeinterface.curation.curation_tools import find_duplicated_spikes

    ts = np.array([1000, 1004, 2000, 3000, 3005, 4000], dtype=np.int64)
    dup_idx = find_duplicated_spikes(ts, censored_period=12, method="keep_first_iterative")
    assert dup_idx.tolist() == [1, 4]


def test_official_analyzer_bombcell_and_auto_merge(tmp_path: Path) -> None:
    pytest.importorskip("mountainsort5")
    pytest.importorskip("spikeinterface")
    import probeinterface as pi
    from neuroflow_ephys.engines import sort_tetrode_snippets_ms5_aligned as mod

    fs = 40000.0
    rng = np.random.default_rng(123)
    # Unit 0 & Unit 1 are the SAME neuron split in time (0..170s vs 190..355s -> presence_dist > 100s!) -> temporal_splits!
    # Unit 2 is flat/noise waveform -> Bombcell 'noise'!
    # Unit 3 is a full-session clean neuron (>500 spikes, presence=1.0) -> Bombcell 'good'!
    t0 = np.sort(rng.integers(200, int(170 * fs), size=250))
    t0 = t0[np.concatenate([[True], np.diff(t0) > int(0.004 * fs)])]
    t1 = np.sort(rng.integers(int(190 * fs), int(355 * fs), size=250))
    t1 = t1[np.concatenate([[True], np.diff(t1) > int(0.004 * fs)])]
    t2 = np.sort(rng.integers(200, int(355 * fs), size=100))
    t3 = np.sort(rng.integers(200, int(355 * fs), size=1500))
    t3 = t3[np.concatenate([[True], np.diff(t3) > int(0.004 * fs)])]

    st = np.concatenate([t0, t1, t2, t3])
    cl = np.concatenate([
        np.zeros(len(t0), dtype=np.int32),
        np.ones(len(t1), dtype=np.int32),
        np.full(len(t2), 2, dtype=np.int32),
        np.full(len(t3), 3, dtype=np.int32),
    ])
    order = np.argsort(st, kind="mergesort")
    st, cl = st[order], cl[order]
    n_tot = len(st)

    t_ax = np.arange(56, dtype=np.float32)
    base_wf = -140.0 * np.exp(-0.5 * ((t_ax - 17.0) / 2.2) ** 2) + 50.0 * np.exp(-0.5 * ((t_ax - 32.0) / 4.5) ** 2)
    wf_arr = np.zeros((n_tot, 56, 4), dtype=np.float32)
    for i, c in enumerate(cl):
        if c in (0, 1):
            wf_arr[i] = base_wf[:, None] * np.array([1.0, 0.4, 0.2, 0.1], dtype=np.float32)[None, :] + rng.normal(
                0.0, 5.0, size=(56, 4)
            ).astype(np.float32)
        elif c == 3:
            wf_arr[i] = base_wf[:, None] * np.array([0.1, 0.2, 1.0, 0.4], dtype=np.float32)[None, :] + rng.normal(
                0.0, 5.0, size=(56, 4)
            ).astype(np.float32)
        else:
            wf_arr[i] = rng.normal(0.0, 8.0, size=(56, 4)).astype(np.float32)

    tmp_buf = tmp_path / "buf"
    tmp_buf.mkdir()
    np.save(tmp_buf / "tetrode_00_wf.npy", wf_arr)

    p = pi.Probe(ndim=2, si_units="um")
    p.set_contacts(positions=np.array([[0, 0], [25, 0], [0, 25], [25, 25]], dtype=float))
    p.set_device_channel_indices([0, 1, 2, 3])
    pg = pi.ProbeGroup()
    pg.add_probe(p)

    unit_records = [
        {"phy_cid": 0, "tetrode": 1, "local_label": 1, "phy_chans": [0, 1, 2, 3], "primary_ch": 0, "n_spikes": len(t0), "p2p_uv": 190.0, "snr": 20.0, "isi_violation_rate": 0.0, "auto_qc": "mua", "group": "mua"},
        {"phy_cid": 1, "tetrode": 1, "local_label": 2, "phy_chans": [0, 1, 2, 3], "primary_ch": 0, "n_spikes": len(t1), "p2p_uv": 190.0, "snr": 20.0, "isi_violation_rate": 0.0, "auto_qc": "mua", "group": "mua"},
        {"phy_cid": 2, "tetrode": 1, "local_label": 0, "phy_chans": [0, 1, 2, 3], "primary_ch": 0, "n_spikes": len(t2), "p2p_uv": 15.0, "snr": 1.0, "isi_violation_rate": 0.0, "auto_qc": "artifact_or_noise", "group": "noise"},
        {"phy_cid": 3, "tetrode": 1, "local_label": 3, "phy_chans": [0, 1, 2, 3], "primary_ch": 2, "n_spikes": len(t3), "p2p_uv": 190.0, "snr": 20.0, "isi_violation_rate": 0.0, "auto_qc": "mua", "group": "mua"},
    ]
    signed_amps = np.where(cl == 3, np.min(wf_arr[:, :, 2], axis=1), np.min(wf_arr[:, :, 0], axis=1)).astype(np.float32)

    sa = mod.build_official_sorting_analyzer(
        spike_times=st,
        phy_spike_clusters=cl,
        sorted_tetrode_ids=np.zeros(n_tot, dtype=np.int16),
        sorted_local_indices=order.astype(np.int32),
        unit_records=unit_records,
        temp_buffer_dir=tmp_buf,
        n_channels=4,
        n_pts=56,
        effective_pre_thr=17,
        sampling_rate=fs,
        n_total_samples=int(360 * fs),
        probegroup=pg,
        channel_shanks=np.zeros(4, dtype=np.int32),
        sa_max_waveforms_per_unit=500,
        random_seed=42,
        staging_dir=tmp_path,
        channel_noise_levels_uv=np.full(4, 5.0, dtype=np.float32),
        spike_amplitudes_signed_uv=signed_amps,
        save_outputs=True,
    )

    qm = mod.apply_official_qc_labels(sa, unit_records, curation_method="bombcell", apply_auto_groups=True)
    assert {"num_spikes", "snr", "amplitude_median", "noise_cutoff", "sliding_rp_violation"}.issubset(qm.columns)
    assert unit_records[3]["group"] == "good"
    assert unit_records[2]["group"] == "noise"

    rows, groups = mod.evaluate_official_auto_merge(sa, unit_records, auto_merge_mode="temporal_splits")
    assert len(rows) >= 1 and (0, 1) in groups


def test_end_to_end_pipeline_with_mocked_neo_and_phylib(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("mountainsort5")
    pytest.importorskip("spikeinterface")
    pytest.importorskip("phylib")
    from neuroflow_ephys.engines import sort_tetrode_snippets_ms5_aligned as mod

    fs = 40000.0
    n_pts = 56
    pre_thr = 16
    rng = np.random.default_rng(77)

    # 8 channels (2 tetrodes): Tetrode 1 has 1 clean neuron (160 spikes) + 2 chewing artifacts + 1 duplicate spike,
    # Tetrode 2 has 1 clean neuron (120 spikes) with wire 4 (ch 7) dead!
    t1 = np.sort(rng.integers(500, int(60 * fs), size=160))
    t1 = t1[np.concatenate([[True], np.diff(t1) > int(0.004 * fs)])]
    # Add 1 duplicate <0.3 ms and 2 extreme chewing artifacts
    t1_all = np.concatenate([t1, [t1[10] + 4], [int(10 * fs), int(30 * fs)]])
    n1 = len(t1_all)

    t2 = np.sort(rng.integers(500, int(60 * fs), size=120))
    t2 = t2[np.concatenate([[True], np.diff(t2) > int(0.004 * fs)])]
    n2 = len(t2)

    t_ax = np.arange(n_pts, dtype=np.float32)
    tmpl = -150.0 * np.exp(-0.5 * ((t_ax - 17.0) / 2.2) ** 2) + 50.0 * np.exp(-0.5 * ((t_ax - 31.0) / 4.5) ** 2)

    wf1 = np.zeros((n1, n_pts, 4), dtype=np.int16)
    for i in range(n1):
        if i >= n1 - 2:
            wf1[i] = np.rint(rng.normal(0, 5, (n_pts, 4))).astype(np.int16)
            wf1[i, 15:30, :] = 4500  # extreme chewing artifact (keeps pre-trigger baseline realistic)
        else:
            jitter = rng.uniform(-0.8, 0.8)
            sh_t = -150.0 * np.exp(-0.5 * ((t_ax - (17.0 + jitter)) / 2.2) ** 2) + 50.0 * np.exp(-0.5 * ((t_ax - (31.0 + jitter)) / 4.5) ** 2)
            wf1[i] = np.rint(sh_t[:, None] * np.array([1.0, 0.45, 0.25, 0.15])[None, :] + rng.normal(0, 5, (n_pts, 4))).astype(np.int16)

    wf2 = np.zeros((n2, n_pts, 4), dtype=np.int16)
    for i in range(n2):
        wf2[i] = np.rint(tmpl[:, None] * np.array([0.9, 0.5, 0.2, 0.0])[None, :] + rng.normal(0, 5, (n_pts, 4))).astype(np.int16)
    wf2[:, :, 3] = 0  # dead wire on ch 7

    class FakePlexonRawIO:
        def __init__(self, filename: str):
            self.filename = filename
            self._global_ssampling_rate = fs
            self.internal_unit_ids = [(ch, 0) for ch in range(1, 9)]
            self.header = {
                "spike_channels": [{"wf_sampling_rate": fs, "gain": 1.0, "offset": 0.0} for _ in range(8)],
                "signal_channels": [],
            }

        def parse_header(self):
            return None

        def segment_t_stop(self, block_index=0, seg_index=0):
            return 65.0

        def spike_count(self, block_index, seg_index, spike_channel_index):
            return n1 if spike_channel_index < 4 else n2

        def get_spike_timestamps(self, block_index, seg_index, spike_channel_index):
            return t1_all if spike_channel_index < 4 else t2

        def get_spike_raw_waveforms(self, block_index, seg_index, spike_channel_index):
            if spike_channel_index < 4:
                return wf1[:, None, :, spike_channel_index]
            return wf2[:, None, :, spike_channel_index - 4]

    monkeypatch.setattr(mod.neo.rawio, "PlexonRawIO", FakePlexonRawIO)
    monkeypatch.setattr(
        mod,
        "read_plx_binary_header_info",
        lambda _p: {"version": 106, "n_pts_wave": n_pts, "n_pre_thr": pre_thr, "ad_freq": fs},
    )
    monkeypatch.setattr(mod, "get_channel_gain_to_uv", lambda _r, _idx, _ver: 1.0)

    plx_dummy = tmp_path / "demo.plx"
    plx_dummy.write_bytes(b"PLEX")
    out_dir = tmp_path / "phy_out"

    res_dir = mod.sort_tetrode_spikes_ms5_aligned(
        plx_path=plx_dummy,
        output_dir=out_dir,
        n_channels=8,
        cluster_engine="isosplit6",
        remove_duplicated_spikes=True,
        auto_merge_mode="suggest",
        curation_method="bombcell",
        recording_duration_sec=65.0,
    )
    assert (res_dir / "params.py").is_file()
    assert (res_dir / "cluster_group.tsv").is_file()
    assert (res_dir / "auto_merge_suggestions.tsv").is_file()
    assert (res_dir / "alignment_diagnostics.tsv").is_file()
    assert (res_dir / "sorting_metadata.json").is_file()
    assert (res_dir / "spikeinterface_quality_metrics.csv").is_file()
    assert (res_dir / "spikeinterface_template_metrics.csv").is_file()

    diag_df = pd.read_csv(res_dir / "alignment_diagnostics.tsv", sep="\t")
    assert int(diag_df.loc[diag_df["tetrode"] == 1, "n_amp_artifacts"].iloc[0]) == 2
    assert int(diag_df.loc[diag_df["tetrode"] == 1, "n_dup_peeled"].iloc[0]) == 1

    meta = json.loads((res_dir / "sorting_metadata.json").read_text(encoding="utf-8"))
    assert meta["sorting_summary"]["total_events"] == n1 + n2
    assert meta["parameters"]["cluster_engine"] == "isosplit6"
