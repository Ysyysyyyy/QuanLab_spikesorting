"""Thin Strangler-Fig adapters wrapping byte-for-byte unchanged legacy snippet and MClust engines."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

from ..config.models import PipelineConfig
from ..core.manifest import RunManifest, SortingResult
from ..core.paths import PathResolver
from ..version import __version__

_SNIPPET_SCRIPTS = {
    "ms5_aligned": "sort_tetrode_snippets_ms5_aligned.py",
    "ms5_scheme1": "sort_tetrode_snippets_ms5_scheme1.py",
    "waveclus3": "sort_tetrode_snippets_waveclus3.py",
    "intersection": "sort_tetrode_snippets.py",
}


_SNIPPET_BOOL_OPTIONAL = {
    "apply_auto_groups",
    "subtract_baseline",
    "normalize_wires",
    "apply_car",
    "remove_sync_artifacts",
    "remove_duplicated_spikes",
}


def _dict_to_cli_flags(extra: dict[str, Any], boolean_optional_keys: set[str] | None = None) -> list[str]:
    flags: list[str] = []
    bool_opt = boolean_optional_keys or set()
    for k, v in extra.items():
        flag = f"--{k.replace('_', '-')}"
        if isinstance(v, bool):
            if v:
                flags.append(flag)
            elif k in bool_opt:
                flags.append(f"--no-{k.replace('_', '-')}")
        elif v is not None:
            flags.extend([flag, str(v)])
    return flags


def _format_channel_groups(groups: str | list[list[int]] | None) -> str | None:
    if groups is None:
        return None
    if isinstance(groups, str):
        return groups
    return ";".join(",".join(str(int(c)) for c in grp) for grp in groups)


def _read_legacy_metadata(phy_dir: Path | None, output_dir: Path) -> dict[str, Any]:
    for base in ([phy_dir] if phy_dir else []) + [output_dir]:
        mp = base / "sorting_metadata.json"
        if mp.is_file():
            try:
                data = json.loads(mp.read_text(encoding="utf-8"))
                return data if isinstance(data, dict) else {}
            except Exception:
                return {}
    return {}


def _locate_analyzer_dir(phy_dir: Path | None, output_dir: Path) -> Path | None:
    for cand in (
        (phy_dir / "spikeinterface_analyzer") if phy_dir else None,
        output_dir / "spikeinterface_analyzer",
        output_dir / "sorting_analyzer",
    ):
        if cand is not None and cand.is_dir():
            return cand
    return None


def _locate_summary_tsv(phy_dir: Path | None, output_dir: Path) -> Path | None:
    for cand in (
        (phy_dir / "sorting_summary_table.tsv") if phy_dir else None,
        output_dir / "sorting_summary_table.tsv",
    ):
        if cand is not None and cand.is_file():
            return cand
    return None


def _summarize_phy_counts(phy_dir: Path) -> tuple[int, int, int, int, int]:
    if not phy_dir.is_dir():
        return 0, 0, 0, 0, 0
    n_spikes = 0
    st_path = phy_dir / "spike_times.npy"
    if st_path.is_file():
        import numpy as np

        n_spikes = int(len(np.load(st_path, mmap_mode="r")))
    cg_path = phy_dir / "cluster_group.tsv"
    if not cg_path.is_file():
        return 0, 0, 0, 0, n_spikes
    df = pd.read_csv(cg_path, sep="\t")
    groups = df["group"].astype(str).str.lower() if "group" in df.columns else pd.Series([], dtype=str)
    return (
        len(df),
        int((groups == "good").sum()),
        int((groups == "mua").sum()),
        int((groups == "noise").sum()),
        n_spikes,
    )


def _locate_phy_dir(output_dir: Path) -> Path | None:
    for cand in (output_dir / "phy_export", output_dir):
        if (cand / "params.py").is_file():
            return cand
    return None


def run_snippet_adapter(
    cfg: PipelineConfig,
    resolver: PathResolver,
    logger: logging.Logger | None = None,
) -> SortingResult:
    """Invoke a protected snippet sorting engine under `engines/` and emit a standard RunManifest."""
    t0 = time.time()
    script_name = _SNIPPET_SCRIPTS[cfg.snippet_variant]
    engine_path = Path(__file__).resolve().parent.parent / "engines" / script_name
    data_path = resolver.resolve_data(cfg.input.data_path)
    output_dir = resolver.resolve_output(cfg.export.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    merged_args: dict[str, Any] = {}
    if cfg.input.n_channels is not None:
        merged_args["n_channels"] = cfg.input.n_channels
    if cfg.probe.probe_pitch is not None:
        merged_args["probe_pitch"] = cfg.probe.probe_pitch
    if cfg.probe.probe_file:
        merged_args["probe_file"] = cfg.probe.probe_file
    cg_str = _format_channel_groups(cfg.probe.channel_groups)
    if cg_str:
        merged_args["channel_groups"] = cg_str
        merged_args["channel_index_base"] = cfg.probe.channel_index_base
    merged_args["apply_auto_groups"] = cfg.export.apply_auto_groups
    if cfg.snippet_variant == "ms5_aligned":
        merged_args["curation_method"] = cfg.postprocess.curation_method
        merged_args["qc_preset"] = cfg.postprocess.qc_preset
        merged_args["auto_merge_mode"] = cfg.postprocess.auto_merge_mode
        merged_args["remove_duplicated_spikes"] = cfg.postprocess.remove_duplicated_spikes
        merged_args["duplicate_censored_ms"] = cfg.postprocess.duplicate_censored_ms
    merged_args.update(cfg.legacy_args)

    cmd = [
        sys.executable,
        str(engine_path),
        "--data-path",
        str(data_path),
        "--output-dir",
        str(output_dir),
        *_dict_to_cli_flags(merged_args, boolean_optional_keys=_SNIPPET_BOOL_OPTIONAL),
    ]
    env = os.environ.copy()
    if cfg.snippet_variant == "waveclus3":
        wc_dir = resolver.find_third_party("wave_clus")
        if wc_dir is not None and "WAVECLUS_PATH" not in env:
            env["WAVECLUS_PATH"] = str(wc_dir)

    if logger:
        logger.info(f"  Executing snippet engine via adapter: {script_name}")
    subprocess.run(cmd, env=env, check=True)

    phy_dir = _locate_phy_dir(output_dir)
    analyzer_dir = _locate_analyzer_dir(phy_dir, output_dir)
    summary_path = _locate_summary_tsv(phy_dir, output_dir)
    meta = _read_legacy_metadata(phy_dir, output_dir)
    n_units, good_u, mua_u, noise_u, n_spikes = _summarize_phy_counts(phy_dir) if phy_dir else (0, 0, 0, 0, 0)
    param_hash = cfg.param_hash()
    run_id = f"{cfg.metadata.session_id}_{cfg.snippet_variant}_{param_hash}"
    sr_hz = meta.get("sampling_frequency_hz") or (meta.get("clocks", {}) or {}).get("global_sampling_rate_hz")
    n_ch_raw = meta.get("num_channels") or (meta.get("parameters", {}) or {}).get("n_channels") or cfg.input.n_channels
    dur_sec = meta.get("recording_duration_sec")
    manifest = RunManifest(
        package_version=__version__,
        run_id=run_id,
        pipeline_kind="snippet",
        lab_name=cfg.metadata.lab_name,
        experimenter=cfg.metadata.experimenter,
        project=cfg.metadata.project,
        subject_id=cfg.metadata.subject_id,
        species=cfg.metadata.species,
        session_id=cfg.metadata.session_id,
        session_datetime=cfg.metadata.session_datetime,
        insertion_label=cfg.metadata.insertion_label,
        brain_region=cfg.metadata.brain_region,
        raw_rel_path=resolver.to_relative_data(data_path),
        output_rel_path=resolver.to_relative_output(output_dir),
        phy_rel_path=resolver.to_relative_output(phy_dir) if phy_dir else None,
        analyzer_rel_path=resolver.to_relative_output(analyzer_dir) if analyzer_dir else None,
        summary_rel_path=resolver.to_relative_output(summary_path) if summary_path else None,
        sorter=f"snippet_{cfg.snippet_variant}",
        sorter_version=str(meta.get("waveclus_version") or meta.get("pipeline_script") or "native"),
        param_hash=param_hash,
        params=cfg.algorithmic_dict(),
        data_format="plexon_snippets",
        sampling_frequency_hz=float(sr_hz) if sr_hz is not None else None,
        num_channels_raw=int(n_ch_raw) if n_ch_raw is not None else 0,
        num_channels=int(n_ch_raw) if n_ch_raw is not None else 0,
        duration_sec=float(dur_sec) if dur_sec is not None else None,
        n_units=n_units,
        good_units=good_u,
        mua_units=mua_u,
        noise_units=noise_u,
        n_spikes=n_spikes,
        elapsed_sec=round(time.time() - t0, 2),
    )
    manifest_path = manifest.save(output_dir / "run_manifest.json")
    return SortingResult(
        run_id=run_id,
        param_hash=param_hash,
        output_dir=output_dir,
        phy_dir=phy_dir,
        analyzer_dir=analyzer_dir,
        manifest_path=manifest_path,
        manifest=manifest,
    )


def run_mclust_adapter(
    cfg: PipelineConfig,
    resolver: PathResolver,
    logger: logging.Logger | None = None,
) -> SortingResult:
    """Invoke the protected MClust 4.4 -> Phy converter under `engines/` and emit RunManifest."""
    t0 = time.time()
    engine_path = Path(__file__).resolve().parent.parent / "engines" / "convert_mclust_to_phy.py"
    data_path = resolver.resolve_data(cfg.input.data_path)
    output_dir = resolver.resolve_output(cfg.export.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        str(engine_path),
        "--input-dir",
        str(data_path),
        "--output-dir",
        str(output_dir),
        *_dict_to_cli_flags(cfg.legacy_args),
    ]
    if logger:
        logger.info("  Executing MClust 4.4 -> Phy converter via adapter...")
    subprocess.run(cmd, check=True)

    phy_dir = _locate_phy_dir(output_dir)
    analyzer_dir = _locate_analyzer_dir(phy_dir, output_dir)
    summary_path = _locate_summary_tsv(phy_dir, output_dir)
    meta = _read_legacy_metadata(phy_dir, output_dir)
    n_units, good_u, mua_u, noise_u, n_spikes = _summarize_phy_counts(phy_dir) if phy_dir else (0, 0, 0, 0, 0)
    param_hash = cfg.param_hash()
    run_id = f"{cfg.metadata.session_id}_mclust_{param_hash}"
    sr_hz = meta.get("sampling_frequency_hz") or (meta.get("clocks", {}) or {}).get("global_sampling_rate_hz")
    n_ch_raw = meta.get("num_channels") or cfg.input.n_channels
    dur_sec = meta.get("recording_duration_sec")
    manifest = RunManifest(
        package_version=__version__,
        run_id=run_id,
        pipeline_kind="mclust",
        lab_name=cfg.metadata.lab_name,
        experimenter=cfg.metadata.experimenter,
        project=cfg.metadata.project,
        subject_id=cfg.metadata.subject_id,
        species=cfg.metadata.species,
        session_id=cfg.metadata.session_id,
        session_datetime=cfg.metadata.session_datetime,
        insertion_label=cfg.metadata.insertion_label,
        brain_region=cfg.metadata.brain_region,
        raw_rel_path=resolver.to_relative_data(data_path),
        output_rel_path=resolver.to_relative_output(output_dir),
        phy_rel_path=resolver.to_relative_output(phy_dir) if phy_dir else None,
        analyzer_rel_path=resolver.to_relative_output(analyzer_dir) if analyzer_dir else None,
        summary_rel_path=resolver.to_relative_output(summary_path) if summary_path else None,
        sorter="mclust4.4",
        sorter_version="4.4",
        param_hash=param_hash,
        params=cfg.algorithmic_dict(),
        data_format="mclust",
        sampling_frequency_hz=float(sr_hz) if sr_hz is not None else None,
        num_channels_raw=int(n_ch_raw) if n_ch_raw is not None else 0,
        num_channels=int(n_ch_raw) if n_ch_raw is not None else 0,
        duration_sec=float(dur_sec) if dur_sec is not None else None,
        n_units=n_units,
        good_units=good_u,
        mua_units=mua_u,
        noise_units=noise_u,
        n_spikes=n_spikes,
        elapsed_sec=round(time.time() - t0, 2),
    )
    manifest_path = manifest.save(output_dir / "run_manifest.json")
    return SortingResult(
        run_id=run_id,
        param_hash=param_hash,
        output_dir=output_dir,
        phy_dir=phy_dir,
        analyzer_dir=analyzer_dir,
        manifest_path=manifest_path,
        manifest=manifest,
    )
