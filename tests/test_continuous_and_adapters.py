"""Tests for snippet/MClust adapters, YAML recipes, continuous preprocessing guards, KS4 tetrode isolation, and full Bombcell + auto_merge postprocessing."""

from __future__ import annotations

import ast
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]


def test_snippet_and_mclust_adapters_cli_and_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """CI-safe test verifying adapter CLI flags (--data-path/--input-dir), RunManifest enrichment, and SQLite UnitMetric registration."""
    from neuroflow_ephys.catalog.store import CatalogStore
    from neuroflow_ephys.config.models import (
        ExportConfig,
        InputConfig,
        MetadataConfig,
        PipelineConfig,
        PostprocessConfig,
        ProbeConfig,
        RuntimeConfig,
    )
    from neuroflow_ephys.core.paths import PathResolver
    from neuroflow_ephys.pipeline.runner import run_recipe

    data_root = tmp_path / "raw"
    out_root = tmp_path / "out"
    db_path = tmp_path / "catalog.sqlite"
    data_root.mkdir()
    out_root.mkdir()
    (data_root / "rec.plx").write_bytes(b"PLEX")
    (data_root / "mclust_dir").mkdir()

    captured_cmds: list[list[str]] = []

    def fake_run(cmd, *args, **kwargs):
        captured_cmds.append(list(cmd))
        out_dir = Path(cmd[cmd.index("--output-dir") + 1])
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "params.py").write_text("sample_rate = 40000.0\n", encoding="utf-8")
        (out_dir / "spikeinterface_analyzer").mkdir(exist_ok=True)
        np.save(out_dir / "spike_times.npy", np.array([100, 500, 900], dtype=np.int64))
        pd.DataFrame({"cluster_id": [0, 1], "group": ["good", "noise"]}).to_csv(
            out_dir / "cluster_group.tsv", sep="\t", index=False
        )
        pd.DataFrame(
            {
                "cluster_id": [0, 1],
                "group": ["good", "noise"],
                "n_spikes": [2, 1],
                "snr": [8.5, 1.2],
                "isi_violation_rate": [0.0, 0.2],
            }
        ).to_csv(out_dir / "sorting_summary_table.tsv", sep="\t", index=False)
        (out_dir / "sorting_metadata.json").write_text(
            json.dumps(
                {
                    "pipeline_script": "sort_tetrode_snippets_ms5_aligned.py",
                    "sampling_frequency_hz": 40000.0,
                    "recording_duration_sec": 120.0,
                    "parameters": {"n_channels": 16},
                }
            ),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    resolver = PathResolver(data_root=data_root, output_root=out_root, catalog_db=db_path)

    cfg_snip = PipelineConfig(
        kind="snippet",
        snippet_variant="ms5_aligned",
        metadata=MetadataConfig(subject_id="sub-S1", session_id="ses-S1", brain_region="CA1"),
        input=InputConfig(data_path="rec.plx", n_channels=16),
        runtime=RuntimeConfig(skip_if_exists=False, register_catalog=True),
        probe=ProbeConfig(kind="tetrode", probe_pitch=25.0, channel_groups="0,1,2,3;4,5,6,7", channel_index_base=0),
        postprocess=PostprocessConfig(curation_method="bombcell", auto_merge_mode="suggest"),
        export=ExportConfig(output_dir="snip_out", apply_auto_groups=False),
        legacy_args={"cluster_engine": "isosplit6"},
    )
    res_s = run_recipe(cfg_snip, resolver=resolver)
    cmd_s = captured_cmds[0]
    assert "--data-path" in cmd_s and "--plx-file" not in cmd_s
    assert "--no-apply-auto-groups" in cmd_s
    assert "--cluster-engine" in cmd_s and "isosplit6" in cmd_s
    assert "--curation-method" in cmd_s and "bombcell" in cmd_s
    assert res_s.manifest.analyzer_rel_path is not None
    assert res_s.manifest.summary_rel_path is not None
    assert res_s.manifest.sampling_frequency_hz == 40000.0
    assert res_s.manifest.num_channels_raw == 16

    cfg_mc = PipelineConfig(
        kind="mclust",
        metadata=MetadataConfig(subject_id="sub-M1", session_id="ses-M1", brain_region="CA3"),
        input=InputConfig(data_path="mclust_dir"),
        runtime=RuntimeConfig(skip_if_exists=False, register_catalog=True),
        export=ExportConfig(output_dir="mc_out"),
    )
    run_recipe(cfg_mc, resolver=resolver)
    cmd_m = captured_cmds[1]
    assert "--input-dir" in cmd_m and "--mclust-dir" not in cmd_m

    store = CatalogStore(db_path)
    assert len(store.list_runs()) == 2
    units = store.query_units(subject_id="sub-S1")
    assert len(units) == 2
    assert float(units.iloc[0]["snr"]) == 8.5
    assert float(units.iloc[1]["isi_violations_ratio"]) == 0.2


def test_all_yaml_recipes_valid_and_snippet_flags_exist() -> None:
    """CI-safe test verifying every YAML recipe parses and snippet legacy_args match ms5_aligned CLI flags."""
    from neuroflow_ephys.config.io import load_config

    recipes = sorted((ROOT_DIR / "recipes").glob("*.yaml"))
    assert len(recipes) >= 6
    for rp in recipes:
        cfg = load_config(rp)
        if rp.name == "snippet_tetrode_ms5_aligned.yaml":
            eng_src = (ROOT_DIR / "src" / "neuroflow_ephys" / "engines" / "sort_tetrode_snippets_ms5_aligned.py").read_text(
                encoding="utf-8"
            )
            tree = ast.parse(eng_src)
            flags = set()
            for n in ast.walk(tree):
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "add_argument":
                    for a in n.args:
                        if isinstance(a, ast.Constant) and isinstance(a.value, str) and a.value.startswith("--"):
                            flags.add(a.value[2:].replace("-", "_"))
            for k in cfg.legacy_args:
                assert k in flags, f"Recipe {rp.name} legacy_arg {k!r} not found in ms5_aligned CLI"


def test_preprocess_bad_channel_auto_method_and_motion_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("spikeinterface")
    import spikeinterface.full as si
    from neuroflow_ephys.config.models import PreprocessConfig
    from neuroflow_ephys.preprocess.pipeline import preprocess_recording

    rng = np.random.default_rng(0)
    traces = rng.normal(0.0, 10.0, size=(20000, 12)).astype(np.float32)
    rec = si.NumpyRecording(traces_list=traces, sampling_frequency=20000.0)
    rec.set_dummy_probe_from_locations(np.array([[0, i * 20.0] for i in range(12)]))

    seen_methods: list[str] = []

    def fake_detect(rec_arg, method="coherence+psd", **kwargs):
        seen_methods.append(method)
        return [], {}

    monkeypatch.setattr(si, "detect_bad_channels", fake_detect)

    preprocess_recording(rec, PreprocessConfig(filter_type="none", denoising="none", bad_channel_method="auto"), probe_kind="tetrode")
    preprocess_recording(rec, PreprocessConfig(filter_type="none", denoising="none", bad_channel_method="auto"), probe_kind="silicon")
    assert seen_methods == ["mad", "coherence+psd"]

    with pytest.raises(ValueError, match="silicon probes"):
        preprocess_recording(
            rec,
            PreprocessConfig(filter_type="none", denoising="none", detect_bad_channels=False, motion_preset="dredge_fast"),
            probe_kind="tetrode",
        )


def test_ks4_tetrode_isolation_params(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("spikeinterface")
    import spikeinterface.full as si
    from neuroflow_ephys.config.models import ProbeConfig, SorterConfig
    from neuroflow_ephys.probes.builders import attach_probe, build_probe
    from neuroflow_ephys.sort import continuous as cont_mod

    rng = np.random.default_rng(5)
    traces = rng.normal(0.0, 10.0, size=(20000, 8)).astype(np.float32)
    rec = si.NumpyRecording(traces_list=traces, sampling_frequency=20000.0)
    probe_cfg = ProbeConfig(kind="tetrode", probe_pitch=25.0, inter_tetrode_spacing=300.0)
    rec = attach_probe(rec, build_probe(probe_cfg, 8))

    captured: dict = {}

    class FakeTorch:
        class cuda:
            @staticmethod
            def is_available() -> bool:
                return True

    def fake_run_by_prop(sorter_name, recording, folder, grouping_property="group", **kwargs):
        captured["sorter_name"] = sorter_name
        captured["grouping_property"] = grouping_property
        captured["kwargs"] = kwargs
        return si.NumpySorting.from_samples_and_labels(
            [np.array([1000, 2000], dtype=np.int64)],
            [np.array([0, 1], dtype=np.int32)],
            sampling_frequency=20000.0,
        )

    monkeypatch.setattr(cont_mod, "torch", FakeTorch)
    monkeypatch.setattr(si, "run_sorter_by_property", fake_run_by_prop)

    cont_mod.run_continuous_sorter(
        rec_pre=rec,
        rec_clean=rec,
        cfg=SorterConfig(name="kilosort4", detect_sign=1),
        probe_cfg=probe_cfg,
        work_dir=tmp_path / "ks4_work",
    )
    assert captured["sorter_name"] == "kilosort4"
    assert captured["grouping_property"] == "group"
    kw = captured["kwargs"]
    assert kw["nblocks"] == 0
    assert kw["do_CAR"] is False
    assert kw["do_correction"] is False
    assert kw["invert_sign"] is True
    assert kw["whitening_range"] == 4
    assert kw["nearest_chans"] == 4
    assert kw["max_channel_distance"] == 50.0
    assert kw["dmin"] == 25.0
    assert kw["dminx"] == 25.0


def test_continuous_postprocess_full_bombcell_and_auto_merge_tsv(tmp_path: Path) -> None:
    pytest.importorskip("spikeinterface")
    import spikeinterface.full as si
    from neuroflow_ephys.config.models import ExportConfig, PostprocessConfig, ProbeConfig
    from neuroflow_ephys.export.phy import export_to_phy_bundle
    from neuroflow_ephys.postprocess.analyzer import run_postprocessing
    from neuroflow_ephys.probes.builders import attach_probe, build_probe

    fs = 20000.0
    dur = 360.0
    n_samp = int(fs * dur)
    rng = np.random.default_rng(42)
    traces = rng.normal(0.0, 6.0, size=(n_samp, 8)).astype(np.float32)
    t_ax = np.arange(-15, 25) / fs
    wf = -140.0 * np.exp(-((t_ax - 0.0) / 0.00018) ** 2) + 45.0 * np.exp(-((t_ax - 0.00035) / 0.00028) ** 2)

    t0 = np.sort(rng.integers(500, int(170 * fs), size=250))
    t0 = t0[np.concatenate([[True], np.diff(t0) > int(0.004 * fs)])]
    t1 = np.sort(rng.integers(int(190 * fs), int(355 * fs), size=250))
    t1 = t1[np.concatenate([[True], np.diff(t1) > int(0.004 * fs)])]
    for s in np.concatenate([t0, t1]):
        traces[s - 15 : s + 25, 0] += wf
        traces[s - 15 : s + 25, 1] += 0.5 * wf

    rec = si.NumpyRecording(traces_list=traces, sampling_frequency=fs)
    rec = attach_probe(rec, build_probe(ProbeConfig(kind="tetrode"), 8))
    st = np.concatenate([t0, t1])
    cl = np.concatenate([np.zeros(len(t0), dtype=np.int32), np.ones(len(t1), dtype=np.int32)])
    from neuroflow_ephys.core.compat import si_numpy1_from_samples_compat

    order = np.argsort(st)
    with si_numpy1_from_samples_compat():
        sorting = si.NumpySorting.from_samples_and_labels([st[order]], [cl[order]], sampling_frequency=fs)

    post = run_postprocessing(
        sorting=sorting,
        rec_pre=rec,
        analyzer_dir=tmp_path / "analyzer",
        cfg=PostprocessConfig(curation_method="bombcell", auto_merge_mode="temporal_splits"),
        is_tetrode=True,
    )
    assert {"num_spikes", "firing_rate", "presence_ratio", "snr", "amplitude_median", "noise_cutoff", "sliding_rp_violation"}.issubset(
        post.qm_df.columns
    )
    assert post.tm_df is not None and {"num_positive_peaks", "waveform_baseline_flatness", "peak_after_to_trough_ratio"}.issubset(
        post.tm_df.columns
    )

    phy_dir, _, _ = export_to_phy_bundle(
        analyzer=post.analyzer,
        rec_pre=rec,
        output_dir=tmp_path,
        qm_df=post.qm_df,
        tm_df=post.tm_df,
        cfg=ExportConfig(output_dir=str(tmp_path), copy_binary=False, verify_phy=False),
        merge_suggestions=post.merge_suggestions,
    )
    assert (phy_dir / "auto_merge_suggestions.tsv").is_file()
    sug_df = pd.read_csv(phy_dir / "auto_merge_suggestions.tsv", sep="\t")
    assert len(sug_df) >= 1 and set(sug_df["status"]) == {"merged"}
