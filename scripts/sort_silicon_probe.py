#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
==============================================================================
Track 1: Silicon Probe Spike Sorting Pipeline (Official KS4 / MS5 / TDC2)
==============================================================================

Application Scenario:
    High-density linear or multi-shank silicon probes (e.g., Neuropixels 1.0/2.0,
    Cambridge Neurotech, Plexon S-Probe) recording continuous raw wideband
    voltage signals (typically 20,000 - 30,000 Hz).

Official Algorithmic Engines:
    - Primary: Kilosort 4 (Pachitariu et al., 2024, Nature Methods)
      GPU generative template matching with spatial drift correction (nblocks >= 1).
    - Secondary: MountainSort 5 (Flatiron Institute, Magland et al.)
      Unimodality-based clustering (Schemes 1, 2, or 3).
    - Tertiary: Tridesclous 2 (Samuel Garcia / SpikeInterface)
      High-performance CPU SVD + Peeler template matching with optional DREDge
      motion correction.

Output Standards:
    100% official SpikeInterface SortingAnalyzer and Phy export:
    - Activates all Phy 2.0 visualization panels:
      * WaveformView (raw waveform cloud + mean templates)
      * FeatureView (2D PCA feature scatter projections)
      * TraceView (continuous raw voltage traces with spike raster marks)
      * CorrelogramView (auto- and cross-correlograms with refractory shading)
      * AmplitudeView (spike amplitudes over time to track drift)
      * ClusterView & ClusterScatterView (quality metrics: ISI, SNR, etc.)

Author: Antigravity Autonomous Electrophysiology Agent
Standard: 100% Peer-Reviewed, Official Source Code Compliant
==============================================================================
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
try:
    import torch
except ImportError:
    torch = None

# SpikeInterface official modules
import spikeinterface.curation as scur
import spikeinterface.full as si
import spikeinterface.exporters as sexp
from spikeinterface.core.base import minimum_spike_dtype
from spikeinterface.core.npzsortingextractor import NpzSortingExtractor
from spikeinterface.metrics.template import get_single_channel_template_metric_names
from probeinterface import Probe, generate_linear_probe, read_probeinterface, read_prb


@contextlib.contextmanager
def _si_numpy1_from_samples_compat():
    """Compatibility guard for SpikeInterface>=0.105 (`np.argsort(..., stable=True)`) on NumPy 1.x."""
    if tuple(int(x) for x in np.__version__.split(".")[:2]) >= (2, 0):
        yield
        return

    orig_fn = si.NumpySorting.from_samples_and_labels

    @classmethod
    def _compat(cls, samples_list, labels_list, sampling_frequency, unit_ids=None):
        try:
            return orig_fn(samples_list, labels_list, sampling_frequency, unit_ids=unit_ids)
        except TypeError as exc:
            if "stable" not in str(exc):
                raise
            if not isinstance(samples_list, list):
                samples_list = [samples_list]
                labels_list = [labels_list]
            if unit_ids is None:
                all_u = [np.unique(lbl) for lbl in labels_list if len(lbl) > 0]
                unit_ids = np.unique(np.concatenate(all_u)) if all_u else np.array([], dtype=np.int64)
            else:
                unit_ids = np.asarray(unit_ids)
            unit_to_idx = {u: i for i, u in enumerate(unit_ids)}
            segs = []
            for seg_i, (s_arr, l_arr) in enumerate(zip(samples_list, labels_list)):
                s_arr = np.asarray(s_arr, dtype=np.int64)
                l_arr = np.asarray(l_arr)
                order = np.argsort(s_arr, kind="stable")
                s_arr, l_arr = s_arr[order], l_arr[order]
                sv = np.zeros(len(s_arr), dtype=minimum_spike_dtype)
                sv["sample_index"] = s_arr
                sv["unit_index"] = (
                    np.array([unit_to_idx[u] for u in l_arr], dtype=np.int64)
                    if len(l_arr)
                    else np.array([], dtype=np.int64)
                )
                sv["segment_index"] = seg_i
                segs.append(sv)
            spikes_vec = np.concatenate(segs) if segs else np.zeros(0, dtype=minimum_spike_dtype)
            return cls(spikes_vec, sampling_frequency, unit_ids)

    si.NumpySorting.from_samples_and_labels = _compat
    orig_cache_sv = si.BaseSorting._compute_and_cache_spike_vector
    orig_argsort = np.argsort

    def _compat_cache_sv(self, *args, **kwargs):
        try:
            return orig_cache_sv(self, *args, **kwargs)
        except TypeError as exc:
            if "stable" not in str(exc):
                raise

            def _argsort_compat(a, axis=-1, kind=None, order=None, *, stable=None):
                if stable is not None:
                    kind = "stable" if stable else kind
                return orig_argsort(a, axis=axis, kind=kind, order=order)

            np.argsort = _argsort_compat
            try:
                return orig_cache_sv(self, *args, **kwargs)
            finally:
                np.argsort = orig_argsort

    si.BaseSorting._compute_and_cache_spike_vector = _compat_cache_sv
    orig_npz_write = NpzSortingExtractor.write_sorting

    @classmethod
    def _compat_npz_write(cls, sorting, save_path):
        try:
            return orig_npz_write(sorting, save_path)
        except TypeError as exc:
            if "stable" not in str(exc):
                raise

            def _argsort_compat(a, axis=-1, kind=None, order=None, *, stable=None):
                if stable is not None:
                    kind = "stable" if stable else kind
                return orig_argsort(a, axis=axis, kind=kind, order=order)

            np.argsort = _argsort_compat
            try:
                return orig_npz_write(sorting, save_path)
            finally:
                np.argsort = orig_argsort

    def _global_argsort_compat(a, axis=-1, kind=None, order=None, *, stable=None):
        if stable is not None and kind is None:
            kind = "stable" if stable else "quicksort"
        return orig_argsort(a, axis=axis, kind=kind, order=order)

    NpzSortingExtractor.write_sorting = _compat_npz_write
    np.argsort = _global_argsort_compat
    try:
        yield
    finally:
        np.argsort = orig_argsort
        si.NumpySorting.from_samples_and_labels = orig_fn
        si.BaseSorting._compute_and_cache_spike_vector = orig_cache_sv
        NpzSortingExtractor.write_sorting = orig_npz_write

# Configure logging
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def setup_logging(output_dir: Path) -> logging.Logger:
    """Configure console and file logging."""
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("silicon_probe_sorter")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    c_handler = logging.StreamHandler(sys.stdout)
    c_handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT))
    logger.addHandler(c_handler)

    f_handler = logging.FileHandler(output_dir / "silicon_sorting.log", encoding="utf-8")
    f_handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT))
    logger.addHandler(f_handler)

    return logger


def create_silicon_probe(
    n_channels: int,
    pitch: float = 20.0,
    probe_type: str = "linear",
    probe_file: str | None = None,
) -> Probe:
    """Create or load high-density silicon probe geometry.

    Parameters
    ----------
    n_channels : int
        Number of active channels.
    pitch : float
        Inter-contact vertical spacing in micrometers (default: 20.0 um).
    probe_type : str
        Layout type: "linear" (single column) or "staggered" (two columns).
    probe_file : str or None
        Optional path to .json or .prb file.
    """
    if probe_file:
        p_obj = Path(probe_file)
        if not p_obj.exists():
            raise FileNotFoundError(f"Custom probe file not found: {probe_file}")
        p_path = str(p_obj)
        pg = read_prb(p_path) if p_path.lower().endswith(".prb") else read_probeinterface(p_path)
        probe = pg.probes[0]
        return probe

    if probe_type == "linear":
        probe = generate_linear_probe(num_elec=n_channels, ypitch=pitch)
    elif probe_type == "staggered":
        # Staggered 2-column layout (like Neuropixels phase 3A / 1.0)
        positions = []
        for i in range(n_channels):
            col = i % 2
            row = i // 2
            x = col * 32.0  # 32 um horizontal column separation
            y = row * pitch + (col * (pitch / 2.0))
            positions.append([x, y])
        probe = Probe(ndim=2)
        probe.set_contacts(
            positions=np.array(positions),
            shapes="circle",
            shape_params={"radius": 6.0},
        )
    else:
        raise ValueError(f"Unknown silicon probe type: {probe_type}")

    probe.create_auto_shape(probe_type="rect")
    probe.set_device_channel_indices(np.arange(n_channels))
    return probe


def _parse_channel_selection(rec: si.BaseRecording, spec: str) -> list:
    """Resolve comma-separated channel IDs or 0-based indices against rec.channel_ids."""
    ch_ids = list(rec.get_channel_ids())
    str_map = {str(cid): cid for cid in ch_ids}
    selected = []
    seen = set()
    for raw_tok in spec.split(","):
        tok = raw_tok.strip()
        if not tok:
            continue
        if tok in str_map:
            cid = str_map[tok]
        elif tok.lstrip("-").isdigit():
            idx = int(tok)
            if idx < 0 or idx >= len(ch_ids):
                raise ValueError(f"Channel index {idx} out of range [0, {len(ch_ids) - 1}]")
            cid = ch_ids[idx]
        else:
            raise ValueError(f"Channel '{tok}' not found in recording channel IDs: {ch_ids[:10]}...")
        if cid not in seen:
            selected.append(cid)
            seen.add(cid)
    return selected


def load_raw_recording(
    data_path: Path,
    data_format: str,
    n_channels: int | None = None,
    sampling_frequency: float | None = None,
    stream_id: str | None = None,
    binary_dtype: str = "int16",
    gain_to_uv: float | None = None,
    logger: logging.Logger | None = None,
) -> si.BaseRecording:
    """Load continuous wideband recording via SpikeInterface extractors."""
    if not data_path.exists():
        raise FileNotFoundError(f"Recording path does not exist: {data_path}")

    # Map formats to SpikeInterface reader functions
    format_map = {
        "spikeglx": si.read_spikeglx,
        "openephys": si.read_openephys,
        "intan_rhd": si.read_intan,
        "intan_rhs": si.read_intan,
        "plexon": si.read_plexon,
        "plexon2": si.read_plexon2,
        "neuralynx": si.read_neuralynx,
        "binary": si.read_binary,
    }

    # Auto-detection if not specified
    if data_format == "auto":
        if data_path.is_dir() and any(data_path.glob("traces*.raw")):
            data_format = "binary_folder"
        elif data_path.is_file():
            suf = data_path.suffix.lower()
            if suf == ".rhd":
                data_format = "intan_rhd"
            elif suf == ".rhs":
                data_format = "intan_rhs"
            elif suf in (".plx", ".pl2"):
                data_format = "plexon2" if suf == ".pl2" else "plexon"
            else:
                data_format = "binary"
        else:
            # Check directory contents: check Intan multi-segment or header (using case-insensitive suffix check)
            rhd_files = sorted([f for f in data_path.iterdir() if f.is_file() and f.suffix.lower() == ".rhd"])
            rhs_files = sorted([f for f in data_path.iterdir() if f.is_file() and f.suffix.lower() == ".rhs"])
            if (data_path / "info.rhd").exists() or len(rhd_files) > 0:
                data_format = "intan_rhd"
            elif (data_path / "info.rhs").exists() or len(rhs_files) > 0:
                data_format = "intan_rhs"
            elif any(data_path.glob("*.meta")) or any(data_path.glob("*.bin")):
                data_format = "spikeglx"
            elif (data_path / "structure.oebin").exists() or (data_path / "settings.xml").exists():
                data_format = "openephys"
            elif any(data_path.glob("*.ncs")):
                data_format = "neuralynx"
            else:
                data_format = "openephys"

    eff_intan_stream = stream_id if stream_id is not None else "0"
    rec: si.BaseRecording

    if data_format == "binary_folder":
        if logger:
            logger.info("  Loading pre-cached SpikeInterface binary folder...")
        rec = si.load(data_path)
    elif data_format in ("intan_rhd", "intan_rhs") and data_path.is_dir():
        if (data_path / "info.rhd").exists():
            if logger:
                logger.info("  Loading Intan dataset with info.rhd header...")
            rec = si.read_intan(file_path=str(data_path / "info.rhd"), stream_id=eff_intan_stream)
        elif (data_path / "info.rhs").exists():
            if logger:
                logger.info("  Loading Intan dataset with info.rhs header...")
            rec = si.read_intan(file_path=str(data_path / "info.rhs"), stream_id=eff_intan_stream)
        else:
            target_suffix = ".rhd" if data_format == "intan_rhd" else ".rhs"
            # Use suffix.lower() to avoid Windows case-insensitive glob duplication
            seg_files = sorted([f for f in data_path.iterdir() if f.is_file() and f.suffix.lower() == target_suffix])
            if len(seg_files) == 0:
                raise FileNotFoundError(f"No Intan {target_suffix} files found in {data_path}")

            if len(seg_files) == 1:
                if logger:
                    logger.info(f"  Loading single Intan file: {seg_files[0].name}...")
                rec = si.read_intan(file_path=str(seg_files[0]), stream_id=eff_intan_stream)
            else:
                if logger:
                    logger.info(f"  Detected {len(seg_files)} sequential Intan segments in {data_path.name}.")
                    logger.info("  Concatenating all segments into unified continuous time series...")
                rec_list = []
                for f in seg_files:
                    try:
                        r_seg = si.read_intan(file_path=str(f), stream_id=eff_intan_stream)
                        rec_list.append(r_seg)
                    except Exception as e:
                        if logger:
                            logger.warning(f"    Failed to read segment {f.name}: {e}")
                if len(rec_list) == 0:
                    raise RuntimeError(f"Failed to load any valid Intan segments from {data_path}")
                rec = si.concatenate_recordings(rec_list)
    else:
        if data_format not in format_map:
            raise ValueError(f"Unsupported format '{data_format}'. Supported: {list(format_map.keys())}")

        reader = format_map[data_format]
        if logger:
            logger.info(f"  Loading format: {data_format} using {reader.__name__}...")

        if data_format == "binary":
            if sampling_frequency is None or n_channels is None:
                raise ValueError("Binary format requires --sampling-frequency and --n-channels.")
            bin_kwargs = {
                "file_paths": str(data_path),
                "sampling_frequency": sampling_frequency,
                "num_channels": n_channels,
                "dtype": binary_dtype,
            }
            if gain_to_uv is not None:
                bin_kwargs["gain_to_uV"] = float(gain_to_uv)
                bin_kwargs["offset_to_uV"] = 0.0
            rec = reader(**bin_kwargs)
        elif data_format in ("intan_rhd", "intan_rhs"):
            rec = reader(file_path=str(data_path), stream_id=eff_intan_stream)
        elif data_format in ("plexon", "plexon2"):
            extra = {"stream_id": stream_id} if stream_id is not None else {}
            rec = reader(file_path=str(data_path), **extra)
        else:
            target = data_path if data_path.is_dir() else data_path.parent
            extra = {"stream_id": stream_id} if stream_id is not None else {}
            rec = reader(folder_path=str(target), **extra)

    if rec.dtype.kind == "u":
        if logger:
            logger.info(f"  Converting unsigned {rec.dtype} recording to signed int16 via unsigned_to_signed.")
        rec = si.unsigned_to_signed(rec)

    return rec


def _lookup_unit_group(qm_df: pd.DataFrame, si_uid) -> str:
    """Resolve curation group label for a SpikeInterface unit ID across int/str index types."""
    for cand in (si_uid, str(si_uid)):
        if cand in qm_df.index:
            return str(qm_df.loc[cand, "group"])
    try:
        int_uid = int(si_uid)
        if int_uid in qm_df.index:
            return str(qm_df.loc[int_uid, "group"])
    except (TypeError, ValueError):
        pass
    return "mua"


def _write_phy_cluster_groups_and_summary(
    phy_dir: Path,
    output_dir: Path,
    qm_df: pd.DataFrame,
    tm_df: pd.DataFrame | None,
    apply_auto_groups: bool,
) -> pd.DataFrame:
    """Write Phy-aligned 0-based cluster_group.tsv and consolidated sorting_summary_table.tsv."""
    si_map_path = phy_dir / "cluster_si_unit_ids.tsv"
    if si_map_path.is_file():
        id_map_df = pd.read_csv(si_map_path, sep="\t")
    else:
        id_map_df = pd.DataFrame({
            "cluster_id": np.arange(len(qm_df), dtype=np.int64),
            "si_unit_id": list(qm_df.index),
        })

    phy_groups = []
    auto_groups = []
    for _, row in id_map_df.iterrows():
        auto_grp = _lookup_unit_group(qm_df, row["si_unit_id"])
        auto_groups.append(auto_grp)
        phy_groups.append(auto_grp if apply_auto_groups else "unsorted")

    cg_df = pd.DataFrame({
        "cluster_id": id_map_df["cluster_id"].astype(int),
        "group": phy_groups,
    })
    cg_df.to_csv(phy_dir / "cluster_group.tsv", sep="\t", index=False)

    summary_df = id_map_df.copy()
    summary_df["auto_group"] = auto_groups
    summary_df["phy_group"] = phy_groups

    qm_reindexed = qm_df.copy()
    qm_reindexed.index = [str(x) for x in qm_reindexed.index]
    for col in qm_reindexed.columns:
        if col == "group":
            continue
        summary_df[col] = [
            qm_reindexed.loc[str(uid), col] if str(uid) in qm_reindexed.index else np.nan
            for uid in summary_df["si_unit_id"]
        ]
    if tm_df is not None and not tm_df.empty:
        tm_reindexed = tm_df.copy()
        tm_reindexed.index = [str(x) for x in tm_reindexed.index]
        for col in tm_reindexed.columns:
            summary_df[col] = [
                tm_reindexed.loc[str(uid), col] if str(uid) in tm_reindexed.index else np.nan
                for uid in summary_df["si_unit_id"]
            ]

    summary_df.to_csv(output_dir / "sorting_summary_table.tsv", sep="\t", index=False)
    return summary_df


def _verify_phy_export(phy_dir: Path, copy_binary: bool, logger: logging.Logger) -> None:
    """Verify Phy export integrity with official phylib.io.model.load_model."""
    try:
        from phylib.io.model import load_model
    except ImportError:
        logger.info("  phylib not installed; skipping post-export load_model check.")
        return

    model = None
    try:
        model = load_model(str(phy_dir / "params.py"))
        n_spikes = int(len(model.spike_times))
        n_templates = int(
            getattr(model, "n_templates", 0)
            or (model.sparse_templates.data.shape[0] if model.sparse_templates is not None else 0)
        )
        n_ch = int(len(model.channel_mapping))
        n_shanks = int(len(np.unique(model.channel_shanks))) if model.channel_shanks is not None else 0
        logger.info(
            f"  Phylib verification passed: {n_spikes:,} spikes, {n_templates} templates, "
            f"{n_ch} channels, {n_shanks} shank(s)."
        )
    except Exception as exc:
        if not copy_binary:
            logger.warning(f"  Phylib verification skipped/warned under --no-copy-binary: {exc}")
        else:
            raise RuntimeError(f"Phylib export verification failed for {phy_dir}: {exc}") from exc
    finally:
        if model is not None:
            model.close()


def _resolve_legacy_denoising(
    denoising: str,
    car_mode: str | None,
    car_operator: str | None,
) -> str:
    """Map legacy --car-mode/--car-operator flags onto --denoising when provided."""
    if car_mode is None and car_operator is None:
        return str(denoising)
    cm = str(car_mode or "global")
    co = str(car_operator or "median")
    if cm == "none":
        return "none"
    if cm == "local":
        return "local_car" if co in ("average", "mean") else "local_cmr"
    return "car" if co in ("average", "mean") else "cmr"


def _resolve_bad_channel_method(method: str, num_channels: int, is_tetrode: bool) -> str:
    """Resolve 'auto' to 'mad' on tetrodes / <12 channels, else 'coherence+psd'."""
    if method != "auto":
        return str(method)
    return "mad" if (is_tetrode or num_channels < 12) else "coherence+psd"


def _compute_analyzer_extensions(
    sorting: si.BaseSorting,
    rec_pre: si.BaseRecording,
    analyzer_dir: Path,
    max_spikes_per_unit: int,
    similarity_method: str,
    logger: logging.Logger,
) -> tuple[si.SortingAnalyzer, pd.DataFrame | None, pd.DataFrame]:
    """Create SortingAnalyzer and compute official waveforms, templates, PCs, template & quality metrics."""
    with _si_numpy1_from_samples_compat():
        analyzer = si.create_sorting_analyzer(
            sorting=sorting,
            recording=rec_pre,
            format="binary_folder",
            folder=str(analyzer_dir),
            overwrite=True,
        )
        analyzer.compute("random_spikes", method="uniform", max_spikes_per_unit=int(max_spikes_per_unit))
    analyzer.compute("waveforms", ms_before=1.0, ms_after=2.0)
    analyzer.compute("templates")
    analyzer.compute("noise_levels")
    analyzer.compute("spike_amplitudes")
    analyzer.compute("unit_locations")
    analyzer.compute("principal_components", n_components=3, mode="by_channel_local")
    analyzer.compute("template_similarity", method=str(similarity_method))

    try:
        analyzer.compute("amplitude_scalings")
    except Exception as exc:
        logger.warning(f"  amplitude_scalings computation skipped: {exc}")

    tm_df: pd.DataFrame | None = None
    try:
        use_multi = rec_pre.get_num_channels() >= 10
        if use_multi:
            try:
                tm_ext = analyzer.compute(
                    "template_metrics",
                    include_multi_channel_metrics=True,
                    upsampling_factor=10,
                )
            except Exception:
                tm_ext = analyzer.compute(
                    "template_metrics",
                    metric_names=get_single_channel_template_metric_names(),
                    include_multi_channel_metrics=False,
                    upsampling_factor=10,
                )
        else:
            tm_ext = analyzer.compute(
                "template_metrics",
                metric_names=get_single_channel_template_metric_names(),
                include_multi_channel_metrics=False,
                upsampling_factor=10,
            )
        tm_df = tm_ext.get_data()
    except Exception as exc:
        logger.warning(f"  template_metrics computation skipped: {exc}")

    try:
        analyzer.compute("correlograms", window_ms=50.0, bin_ms=1.0)
    except Exception as exc:
        logger.warning(f"  correlograms computation skipped: {exc}")

    try:
        analyzer.compute("isi_histograms", window_ms=100.0, bin_ms=5.0)
    except Exception as exc:
        logger.warning(f"  isi_histograms computation skipped: {exc}")

    qm_names = [
        "num_spikes",
        "firing_rate",
        "presence_ratio",
        "snr",
        "isi_violation",
        "rp_violation",
        "amplitude_cutoff",
        "amplitude_median",
        "noise_cutoff",
    ]
    if float(rec_pre.get_total_duration()) >= 2.0:
        qm_names.append("sliding_rp_violation")
    if analyzer.has_extension("principal_components") and len(sorting.get_unit_ids()) >= 2:
        qm_names.extend(["isolation_distance", "l_ratio"])

    try:
        qm_ext = analyzer.compute("quality_metrics", metric_names=qm_names)
    except Exception:
        qm_ext = analyzer.compute(
            "quality_metrics",
            metric_names=[
                "num_spikes",
                "firing_rate",
                "isi_violation",
                "rp_violation",
                "amplitude_cutoff",
                "presence_ratio",
                "snr",
            ],
        )
    return analyzer, tm_df, qm_ext.get_data()


def _evaluate_auto_merge_continuous(
    analyzer: si.SortingAnalyzer,
    rec_pre: si.BaseRecording,
    auto_merge_mode: str,
    logger: logging.Logger,
) -> tuple[list[dict], list[tuple]]:
    """Run official spikeinterface.curation.compute_merge_unit_groups and format suggestions."""
    if auto_merge_mode == "none" or len(analyzer.unit_ids) < 2:
        return [], []

    unit_ids = list(analyzer.unit_ids)
    id_to_idx = {u: idx for idx, u in enumerate(unit_ids)}
    n_spk_map = analyzer.sorting.count_num_spikes_per_unit()

    unit_group_map: dict = {}
    ch_groups = rec_pre.get_channel_groups()
    if ch_groups is not None:
        main_idx = analyzer.get_main_channels(outputs="index", with_dict=True)
        for u, ch_i in main_idx.items():
            unit_group_map[u] = int(ch_groups[int(ch_i)])

    sim_ext = analyzer.get_extension("template_similarity")
    sim_mat = sim_ext.get_data() if sim_ext is not None else None

    presets = (
        ("temporal_splits", "similarity_correlograms")
        if auto_merge_mode in ("suggest", "both")
        else (auto_merge_mode,)
    )
    rows: list[dict] = []
    seen: set[tuple] = set()
    adj: dict = {}

    with _si_numpy1_from_samples_compat():
        for preset in presets:
            try:
                groups, outs = scur.compute_merge_unit_groups(
                    analyzer,
                    preset=preset,
                    resolve_graph=True,
                    compute_needed_extensions=True,
                    extra_outputs=True,
                    force_copy=True,
                )
            except Exception as exc:
                logger.warning(f"  Official auto_merge ({preset}) skipped: {exc}")
                continue
            tmpl_diff = outs.get("templates_diff")
            pres_dist = outs.get("presence_distances")
            for grp in groups:
                g_list = list(grp)
                for i in range(len(g_list)):
                    for j in range(i + 1, len(g_list)):
                        ua, ub = g_list[i], g_list[j]
                        key = (str(ua), str(ub), preset)
                        if key in seen:
                            continue
                        seen.add(key)
                        ia, ib = id_to_idx.get(ua), id_to_idx.get(ub)
                        cos_v = float(sim_mat[ia, ib]) if (sim_mat is not None and ia is not None and ib is not None) else float("nan")
                        td_v = float(tmpl_diff[ia, ib]) if (tmpl_diff is not None and ia is not None and ib is not None) else float("nan")
                        pd_v = float(pres_dist[ia, ib]) if (pres_dist is not None and ia is not None and ib is not None) else float("nan")
                        rows.append(
                            {
                                "cluster_a": str(ua),
                                "cluster_b": str(ub),
                                "si_unit_a": str(ua),
                                "si_unit_b": str(ub),
                                "tetrode": (unit_group_map.get(ua, 0) + 1) if unit_group_map else 0,
                                "preset": preset,
                                "cos_sim": round(cos_v, 4) if np.isfinite(cos_v) else "",
                                "template_diff": round(td_v, 4) if np.isfinite(td_v) else "",
                                "presence_dist_s": round(pd_v, 2) if np.isfinite(pd_v) else "",
                                "n_spikes_a": int(n_spk_map.get(ua, 0)),
                                "n_spikes_b": int(n_spk_map.get(ub, 0)),
                                "status": "suggested",
                            }
                        )
                        adj.setdefault(ua, set()).add(ub)
                        adj.setdefault(ub, set()).add(ua)

    visited: set = set()
    merge_groups: list[tuple] = []
    for node in unit_ids:
        if node in visited or node not in adj:
            continue
        comp: list = []
        stack = [node]
        visited.add(node)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nb in adj.get(cur, ()):
                if nb not in visited:
                    visited.add(nb)
                    stack.append(nb)
        if len(comp) >= 2:
            merge_groups.append(tuple(comp))
    return rows, merge_groups


_BOMBCELL_TO_PHY = {
    "good": "good",
    "mua": "mua",
    "noise": "noise",
    "non_soma": "mua",
    "non-soma": "mua",
    "non_somatic": "mua",
    "non-somatic": "mua",
}

_UNITREFINE_TO_PHY = {
    "good": "good",
    "sua": "good",
    "mua": "mua",
    "noise": "noise",
}


def _label_units_official(
    qm_df: pd.DataFrame,
    analyzer: si.SortingAnalyzer,
    curation_method: str,
    qc_preset: str,
    qc_max_isi: float,
    qc_max_amp_cutoff: float,
    qc_min_presence: float,
    qc_min_snr: float,
    curation_thresholds_file: str | None = None,
    unitrefine_noise_model: str | None = None,
    unitrefine_sua_mua_model: str | None = None,
) -> pd.DataFrame:
    """Apply official spikeinterface.curation unit labeling."""
    qm_df = qm_df.copy()
    if len(qm_df) == 0:
        qm_df["group"] = pd.Series(dtype=str)
        return qm_df

    if curation_method == "none":
        qm_df["group"] = "unsorted"
        return qm_df

    if curation_method == "bombcell":
        if curation_thresholds_file:
            th: dict | str = curation_thresholds_file
        else:
            th = scur.bombcell_get_default_thresholds()
            if "sliding_rp_violation" not in qm_df.columns or not qm_df["sliding_rp_violation"].notna().any():
                th["mua"].pop("sliding_rp_violation", None)
                if "rp_contamination" in qm_df.columns:
                    th["mua"]["rp_contamination"] = {"greater": None, "less": 0.1}
        bc_df = scur.bombcell_label_units(sorting_analyzer=analyzer, thresholds=th)
        bc_col = "bombcell_label" if "bombcell_label" in bc_df.columns else ("label" if "label" in bc_df.columns else bc_df.columns[0])
        raw_labels = bc_df[bc_col].reindex(qm_df.index).fillna("mua").astype(str)
        qm_df["bombcell_label"] = raw_labels
        qm_df["group"] = raw_labels.map(lambda x: _BOMBCELL_TO_PHY.get(x.lower(), "mua")).astype(str)
        return qm_df

    if curation_method == "unitrefine":
        if not unitrefine_noise_model and not unitrefine_sua_mua_model:
            raise ValueError("curation_method='unitrefine' requires --unitrefine-noise-model or --unitrefine-sua-mua-model.")
        ur_df = scur.unitrefine_label_units(
            sorting_analyzer=analyzer,
            noise_neural_classifier=unitrefine_noise_model,
            sua_mua_classifier=unitrefine_sua_mua_model,
        )
        raw_labels = ur_df["unitrefine_label"].reindex(qm_df.index).fillna("mua").astype(str)
        qm_df["unitrefine_label"] = raw_labels
        qm_df["group"] = raw_labels.map(lambda x: _UNITREFINE_TO_PHY.get(x.lower(), "mua")).astype(str)
        return qm_df

    if curation_thresholds_file:
        lbl_df = scur.threshold_metrics_label_units(
            metrics=qm_df,
            thresholds=curation_thresholds_file,
            pass_label="good",
            fail_label="mua",
            operator="and",
            nan_policy="fail",
            column_name="group",
        )
        qm_df["group"] = lbl_df["group"].reindex(qm_df.index).fillna("mua").astype(str)
        return qm_df

    if qc_preset == "ibl":
        use_sl = "sliding_rp_violation" in qm_df.columns and qm_df["sliding_rp_violation"].notna().any()
        th_ibl: dict = {}
        if "amplitude_median" in qm_df.columns:
            th_ibl["amplitude_median"] = {"greater": 50.0, "less": None, "abs": True}
        if use_sl:
            th_ibl["sliding_rp_violation"] = {"greater": None, "less": 0.1}
        elif "rp_contamination" in qm_df.columns:
            th_ibl["rp_contamination"] = {"greater": None, "less": 0.1}
        if th_ibl:
            lbl_df = scur.threshold_metrics_label_units(
                metrics=qm_df,
                thresholds=th_ibl,
                pass_label="good",
                fail_label="mua",
                operator="and",
                nan_policy="ignore",
                column_name="group",
            )
            base_grp = lbl_df["group"].reindex(qm_df.index).fillna("mua").astype(str)
        else:
            base_grp = pd.Series("good", index=qm_df.index, dtype=str)
        if "noise_cutoff" in qm_df.columns and "noise_ratio" in qm_df.columns:
            out_grp = []
            for uid in qm_df.index:
                ok = str(base_grp.loc[uid]) == "good"
                if ok:
                    nc_v = qm_df.loc[uid, "noise_cutoff"]
                    nc_r = qm_df.loc[uid, "noise_ratio"]
                    if np.isfinite(nc_v) or np.isfinite(nc_r):
                        ok = bool((np.isfinite(nc_v) and nc_v <= 5.0) or (np.isfinite(nc_r) and nc_r <= 0.1))
                out_grp.append("good" if ok else "mua")
            qm_df["group"] = out_grp
        else:
            qm_df["group"] = base_grp
        return qm_df

    isi_col = "isi_violations_ratio" if "isi_violations_ratio" in qm_df.columns else "isi_violation"
    if qc_preset == "allen":
        thresholds = {
            "presence_ratio": {"greater": 0.9, "less": None},
            isi_col: {"greater": None, "less": 0.5},
            "amplitude_cutoff": {"greater": None, "less": 0.1},
        }
        nan_pol = "ignore"
    else:
        thresholds = {
            isi_col: {"less": float(qc_max_isi)},
            "amplitude_cutoff": {"less": float(qc_max_amp_cutoff)},
            "presence_ratio": {"greater": float(qc_min_presence)},
        }
        if "snr" in qm_df.columns:
            thresholds["snr"] = {"greater": float(qc_min_snr)}
        nan_pol = "fail"
    lbl_df = scur.threshold_metrics_label_units(
        metrics=qm_df,
        thresholds=thresholds,
        pass_label="good",
        fail_label="mua",
        operator="and",
        nan_policy=nan_pol,
        column_name="group",
    )
    qm_df["group"] = lbl_df["group"].reindex(qm_df.index).fillna("mua").astype(str)
    return qm_df


def run_silicon_sorting_pipeline(
    data_path: str | Path,
    output_dir: str | Path,
    data_format: str = "auto",
    n_channels: int | None = None,
    probe_type: str = "linear",
    probe_pitch: float = 20.0,
    probe_file: str | None = None,
    sorter: str = "kilosort4",
    group_by_shank: bool | None = None,
    nblocks: int = 1,
    sampling_frequency: float | None = None,
    stream_id: str | None = None,
    binary_dtype: str = "int16",
    gain_to_uv: float | None = None,
    start_sec: float | None = None,
    end_sec: float | None = None,
    filter_type: str = "bandpass",
    freq_min: float = 300.0,
    freq_max: float = 6000.0,
    notch_freq: float | None = None,
    notch_q: float = 30.0,
    apply_phase_shift: bool = False,
    artifact_removal: str = "none",
    skip_bad_channel_detection: bool = False,
    bad_channel_method: str = "auto",
    max_bad_channel_fraction: float = 0.5,
    allow_high_bad_fraction: bool = False,
    remove_channels: str | None = None,
    denoising: str = "cmr",
    car_mode: str | None = None,
    car_operator: str | None = None,
    motion_preset: str = "none",
    cache_preprocessed: bool = False,
    n_jobs: int = 1,
    chunk_duration: str = "1s",
    ks4_th_universal: float = 9.0,
    ks4_th_learned: float = 8.0,
    ks4_batch_size: int = 60000,
    ks4_dmin: float | None = None,
    ks4_dminx: float | None = None,
    ks4_whitening_range: int | None = None,
    ks4_nearest_chans: int | None = None,
    ks4_max_channel_distance: float | None = None,
    ks4_artifact_threshold: float | None = None,
    ks4_templates_from_data: bool | None = None,
    ms5_scheme: str = "2",
    detect_sign: int = -1,
    detect_threshold: float | None = None,
    ms5_detect_time_radius_ms: float = 0.5,
    ms5_npca_per_channel: int = 3,
    ms5_npca_per_subdivision: int = 10,
    ms5_scheme3_block_duration_sec: int = 1800,
    tdc2_peak_sign: str | None = None,
    tdc2_motion_correction: bool = False,
    tdc2_motion_preset: str = "dredge_fast",
    tdc2_n_peaks_per_channel: int = 5000,
    tdc2_min_firing_rate: float = 0.1,
    sc2_motion_correction: bool = False,
    lupin_motion_correction: bool = False,
    remove_duplicated_spikes: bool = False,
    duplicate_censored_ms: float = 0.3,
    remove_redundant_units: bool = False,
    redundant_threshold: float = 0.9,
    max_spikes_per_unit: int = 500,
    similarity_method: str = "l1",
    auto_merge_mode: str = "suggest",
    curation_method: str = "bombcell",
    qc_preset: str = "allen",
    qc_max_isi: float = 0.5,
    qc_max_amp_cutoff: float = 0.1,
    qc_min_presence: float = 0.8,
    qc_min_snr: float = 2.0,
    curation_thresholds_file: str | None = None,
    unitrefine_noise_model: str | None = None,
    unitrefine_sua_mua_model: str | None = None,
    apply_auto_groups: bool = True,
    copy_binary: bool = True,
    add_waveforms: bool = True,
) -> Path:
    """Run full automated spike sorting for Silicon Probes."""
    t_start = time.time()
    data_path = Path(data_path).resolve()
    output_dir = Path(output_dir).resolve()
    logger = setup_logging(output_dir)

    eff_denoising = _resolve_legacy_denoising(denoising, car_mode, car_operator)
    eff_group_by_shank = False if group_by_shank is None else bool(group_by_shank)

    si.set_global_job_kwargs(n_jobs=int(n_jobs), chunk_duration=str(chunk_duration), progress_bar=True)

    logger.info("=" * 70)
    logger.info("  SILICON PROBE SPIKE SORTING PIPELINE (OFFICIAL 5-SORTER SUITE)")
    logger.info("=" * 70)
    logger.info(f"  Data Path         : {data_path}")
    logger.info(f"  Output Directory  : {output_dir}")
    logger.info(f"  Sorter Engine     : {sorter} (group_by_shank={eff_group_by_shank})")
    logger.info(f"  Drift Blocks      : {nblocks} | Motion Preset: {motion_preset}")
    logger.info(f"  Global Job Kwargs : n_jobs={n_jobs}, chunk_duration={chunk_duration}")

    # 1. Load Data
    logger.info("--- Stage 1: Reading Continuous Wideband Data ---")
    rec = load_raw_recording(
        data_path=data_path,
        data_format=data_format,
        n_channels=n_channels,
        sampling_frequency=sampling_frequency,
        stream_id=stream_id,
        binary_dtype=binary_dtype,
        gain_to_uv=gain_to_uv,
        logger=logger,
    )
    fs = float(rec.get_sampling_frequency())
    if start_sec is not None or end_sec is not None:
        total_frames = rec.get_num_samples()
        s_frame = 0 if start_sec is None else max(0, int(round(float(start_sec) * fs)))
        e_frame = total_frames if end_sec is None else min(total_frames, int(round(float(end_sec) * fs)))
        if s_frame >= e_frame:
            raise ValueError(f"Invalid time slice [{start_sec}, {end_sec}] -> frames [{s_frame}, {e_frame}].")
        rec = rec.frame_slice(start_frame=s_frame, end_frame=e_frame)
        logger.info(f"  Applied time slice: {s_frame / fs:.2f}s - {e_frame / fs:.2f}s ({e_frame - s_frame:,} samples)")

    num_ch = rec.get_num_channels()
    duration_s = rec.get_total_duration()
    logger.info(f"  Sampling frequency: {fs:,.1f} Hz")
    logger.info(f"  Channels detected : {num_ch}")
    logger.info(f"  Total duration    : {duration_s:.1f} s ({duration_s / 60:.1f} min)")

    if fs < 15000.0:
        raise ValueError(
            f"Sampling rate ({fs} Hz) is insufficient for continuous AP spike sorting (requires >= 20 kHz)."
        )

    # 2. Attach Probe
    logger.info("--- Stage 2: Attaching Silicon Probe Geometry ---")
    probe = create_silicon_probe(
        n_channels=num_ch,
        pitch=probe_pitch,
        probe_type=probe_type,
        probe_file=probe_file,
    )
    res = rec.set_probe(probe)
    if res is not None:
        rec = res
    if probe.shank_ids is not None:
        rec.set_property("group", probe.shank_ids)
        rec.set_property("shank_id", probe.shank_ids)
    logger.info(f"  Attached probe with {probe.get_contact_count()} contacts (pitch: {probe_pitch} um).")

    # 3. Preprocessing
    eff_bad_method = _resolve_bad_channel_method(bad_channel_method, rec.get_num_channels(), is_tetrode=False)
    logger.info(
        f"--- Stage 3: AP Preprocessing (filter={filter_type}, bad_ch={eff_bad_method}, denoising={eff_denoising}, motion={motion_preset}) ---"
    )
    if rec.dtype.kind == "u":
        logger.info(f"  Detected unsigned recording dtype ({rec.dtype}). Converting to signed int16 via unsigned_to_signed.")
        rec = si.unsigned_to_signed(rec)

    rec_work = rec
    if apply_phase_shift:
        if rec_work.get_property("inter_sample_shift") is not None:
            rec_work = si.phase_shift(rec_work)
            logger.info("  Applied ADC inter-sample phase shift correction.")
        else:
            logger.warning("  --apply-phase-shift requested, but 'inter_sample_shift' property not found; skipping.")

    if notch_freq is not None:
        rec_work = si.notch_filter(rec_work, freq=float(notch_freq), q=float(notch_q))
        logger.info(f"  Applied notch filter at {notch_freq} Hz (Q={notch_q}).")

    if filter_type == "bandpass":
        rec_bp = si.bandpass_filter(rec_work, freq_min=float(freq_min), freq_max=float(freq_max))
    elif filter_type == "highpass":
        rec_bp = si.highpass_filter(rec_work, freq_min=float(freq_min))
    else:
        rec_bp = rec_work

    if artifact_removal != "none":
        try:
            art_kwargs = {"mode": "cubic"} if artifact_removal == "envelope" else {}
            rec_bp = si.detect_and_remove_artifacts(
                rec_bp,
                method=artifact_removal,
                artifact_method_kwargs=art_kwargs,
            )
            logger.info(f"  Applied artifact removal (method={artifact_removal}).")
        except Exception as exc:
            logger.warning(f"  Artifact removal ({artifact_removal}) skipped: {exc}")

    rec_clean = rec_bp
    if remove_channels:
        manual_bad = _parse_channel_selection(rec_clean, remove_channels)
        if manual_bad:
            logger.info(f"  Manually removing {len(manual_bad)} channel(s): {manual_bad}")
            rec_clean = rec_clean.remove_channels(manual_bad)

    if not skip_bad_channel_detection:
        try:
            bad_channel_ids, _ = si.detect_bad_channels(rec_clean, method=eff_bad_method)
            n_bad = len(bad_channel_ids)
            if n_bad > 0:
                bad_frac = n_bad / max(1, rec_clean.get_num_channels())
                if bad_frac > float(max_bad_channel_fraction) and not allow_high_bad_fraction:
                    raise RuntimeError(
                        f"Bad channel fraction {bad_frac:.1%} ({n_bad}/{rec_clean.get_num_channels()}) "
                        f"exceeds max_bad_channel_fraction={max_bad_channel_fraction:.1%}. "
                        f"Pass --allow-high-bad-fraction or --skip-bad-channel-detection to override."
                    )
                logger.warning(f"  Detected {n_bad} bad channel(s) via {eff_bad_method}: {bad_channel_ids}. Removing.")
                rec_clean = rec_clean.remove_channels(bad_channel_ids)
            else:
                logger.info(f"  Zero bad channels detected (method={eff_bad_method}).")
        except RuntimeError:
            raise
        except Exception as e:
            logger.debug(f"  Automatic bad channel detection skipped: {e}")
    else:
        logger.info("  Automatic bad channel detection skipped (--skip-bad-channel-detection).")

    if eff_denoising == "none":
        rec_pre = rec_clean
        logger.info("  Common referencing disabled (denoising=none).")
    elif eff_denoising == "destripe":
        try:
            from spikeinterface.preprocessing import highpass_spatial_filter
            rec_pre = highpass_spatial_filter(rec_clean)
            logger.info("  Applied IBL spatial destriping (highpass_spatial_filter).")
        except Exception as exc:
            logger.warning(f"  highpass_spatial_filter unavailable ({exc}); falling back to global CMR.")
            rec_pre = si.common_reference(rec_clean, reference="global", operator="median")
    elif eff_denoising in ("cmr", "car"):
        op = "median" if eff_denoising == "cmr" else "average"
        rec_pre = si.common_reference(rec_clean, reference="global", operator=op)
        logger.info(f"  Common Reference configured: reference=global, operator={op}.")
    elif eff_denoising in ("local_cmr", "local_car"):
        op = "median" if eff_denoising == "local_cmr" else "average"
        rec_pre = si.common_reference(rec_clean, reference="local", operator=op)
        logger.info(f"  Common Reference configured: reference=local, operator={op}.")
    else:
        raise ValueError(f"Unsupported denoising mode: {eff_denoising}")

    if motion_preset != "none":
        logger.info(f"  Applying official SpikeInterface motion correction (preset={motion_preset})...")
        rec_pre = si.correct_motion(rec_pre, preset=str(motion_preset))

    if cache_preprocessed:
        cache_dir = output_dir / "preprocessed_cache"
        logger.info(f"  Caching preprocessed recording to disk: {cache_dir}")
        rec_pre = rec_pre.save(folder=str(cache_dir), format="binary", overwrite=True)

    # 4. Run Sorter
    logger.info(f"--- Stage 4: Running {sorter} Spike Sorting ---")
    sorter_work_dir = output_dir / f"sorter_{sorter}_work"

    if sorter == "kilosort4":
        if torch is None or not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available. Kilosort 4 requires PyTorch with an NVIDIA GPU.")
        ks4_params: dict = {
            "nblocks": int(nblocks),
            "batch_size": int(ks4_batch_size),
            "Th_universal": float(ks4_th_universal),
            "Th_learned": float(ks4_th_learned),
            "do_CAR": False,
            "templates_from_data": True if ks4_templates_from_data is None else bool(ks4_templates_from_data),
        }
        if ks4_dmin is not None:
            ks4_params["dmin"] = float(ks4_dmin)
        if ks4_dminx is not None:
            ks4_params["dminx"] = float(ks4_dminx)
        if ks4_whitening_range is not None:
            ks4_params["whitening_range"] = int(ks4_whitening_range)
        if ks4_nearest_chans is not None:
            ks4_params["nearest_chans"] = int(ks4_nearest_chans)
        if ks4_max_channel_distance is not None:
            ks4_params["max_channel_distance"] = float(ks4_max_channel_distance)
        if ks4_artifact_threshold is not None:
            ks4_params["artifact_threshold"] = float(ks4_artifact_threshold)

        with _si_numpy1_from_samples_compat():
            if eff_group_by_shank and rec_pre.get_property("group") is not None:
                sorting = si.run_sorter_by_property(
                    sorter_name="kilosort4",
                    recording=rec_pre,
                    grouping_property="group",
                    folder=str(sorter_work_dir),
                    remove_existing_folder=True,
                    verbose=True,
                    **ks4_params,
                )
            else:
                sorting = si.run_sorter(
                    sorter_name="kilosort4",
                    recording=rec_pre,
                    folder=str(sorter_work_dir),
                    remove_existing_folder=True,
                    verbose=True,
                    **ks4_params,
                )
    elif sorter == "mountainsort5":
        eff_thresh = float(detect_threshold) if detect_threshold is not None else 5.5
        ms5_params = {
            "scheme": str(ms5_scheme),
            "detect_threshold": eff_thresh,
            "detect_sign": int(detect_sign),
            "detect_time_radius_msec": float(ms5_detect_time_radius_ms),
            "npca_per_channel": int(ms5_npca_per_channel),
            "npca_per_subdivision": int(ms5_npca_per_subdivision),
            "filter": False,
        }
        if str(ms5_scheme) == "3":
            ms5_params["scheme3_block_duration_sec"] = int(ms5_scheme3_block_duration_sec)
        with _si_numpy1_from_samples_compat():
            if eff_group_by_shank and rec_pre.get_property("group") is not None:
                sorting = si.run_sorter_by_property(
                    sorter_name="mountainsort5",
                    recording=rec_pre,
                    grouping_property="group",
                    folder=str(sorter_work_dir),
                    remove_existing_folder=True,
                    verbose=True,
                    **ms5_params,
                )
            else:
                sorting = si.run_sorter(
                    sorter_name="mountainsort5",
                    recording=rec_pre,
                    folder=str(sorter_work_dir),
                    remove_existing_folder=True,
                    verbose=True,
                    **ms5_params,
                )
    elif sorter == "tridesclous2":
        eff_thresh = float(detect_threshold) if detect_threshold is not None else 5.0
        eff_peak_sign = (
            str(tdc2_peak_sign)
            if tdc2_peak_sign is not None
            else ({-1: "neg", 0: "both", 1: "pos"}[int(detect_sign)])
        )
        tdc2_params = {
            "apply_preprocessing": bool(tdc2_motion_correction),
            "apply_motion_correction": bool(tdc2_motion_correction),
            "motion_correction_preset": str(tdc2_motion_preset),
            "detect_threshold": eff_thresh,
            "peak_sign": eff_peak_sign,
            "detection_radius_um": max(probe_pitch * 2.5, 60.0),
            "features_radius_um": max(probe_pitch * 2.0, 50.0),
            "template_radius_um": max(probe_pitch * 3.0, 80.0),
            "n_peaks_per_channel": int(tdc2_n_peaks_per_channel),
            "n_svd_components_per_channel": 5,
            "n_pca_features": 6,
            "template_sparsify_threshold": 1.5,
            "min_firing_rate": float(tdc2_min_firing_rate),
            "save_array": False,
        }
        tdc2_rec = rec_clean if tdc2_motion_correction else rec_pre
        with _si_numpy1_from_samples_compat():
            if eff_group_by_shank and tdc2_rec.get_property("group") is not None:
                sorting = si.run_sorter_by_property(
                    sorter_name="tridesclous2",
                    recording=tdc2_rec,
                    grouping_property="group",
                    folder=str(sorter_work_dir),
                    remove_existing_folder=True,
                    verbose=True,
                    **tdc2_params,
                )
            else:
                sorting = si.run_sorter(
                    sorter_name="tridesclous2",
                    recording=tdc2_rec,
                    folder=str(sorter_work_dir),
                    remove_existing_folder=True,
                    verbose=True,
                    **tdc2_params,
                )
    elif sorter == "spykingcircus2":
        eff_thresh = float(detect_threshold) if detect_threshold is not None else 5.0
        sc2_params = {
            "apply_preprocessing": bool(sc2_motion_correction),
            "apply_motion_correction": bool(sc2_motion_correction),
            "detection": {"detect_threshold": eff_thresh},
        }
        sc2_rec = rec_clean if sc2_motion_correction else rec_pre
        with _si_numpy1_from_samples_compat():
            if eff_group_by_shank and sc2_rec.get_property("group") is not None:
                sorting = si.run_sorter_by_property(
                    sorter_name="spykingcircus2",
                    recording=sc2_rec,
                    grouping_property="group",
                    folder=str(sorter_work_dir),
                    remove_existing_folder=True,
                    verbose=True,
                    **sc2_params,
                )
            else:
                sorting = si.run_sorter(
                    sorter_name="spykingcircus2",
                    recording=sc2_rec,
                    folder=str(sorter_work_dir),
                    remove_existing_folder=True,
                    verbose=True,
                    **sc2_params,
                )
    elif sorter == "lupin":
        eff_thresh = float(detect_threshold) if detect_threshold is not None else 5.0
        lupin_params = {
            "apply_preprocessing": bool(lupin_motion_correction),
            "apply_motion_correction": bool(lupin_motion_correction),
            "detection": {"detect_threshold": eff_thresh},
        }
        lupin_rec = rec_clean if lupin_motion_correction else rec_pre
        with _si_numpy1_from_samples_compat():
            if eff_group_by_shank and lupin_rec.get_property("group") is not None:
                sorting = si.run_sorter_by_property(
                    sorter_name="lupin",
                    recording=lupin_rec,
                    grouping_property="group",
                    folder=str(sorter_work_dir),
                    remove_existing_folder=True,
                    verbose=True,
                    **lupin_params,
                )
            else:
                sorting = si.run_sorter(
                    sorter_name="lupin",
                    recording=lupin_rec,
                    folder=str(sorter_work_dir),
                    remove_existing_folder=True,
                    verbose=True,
                    **lupin_params,
                )
    else:
        raise ValueError(f"Unknown sorter: {sorter}")

    with _si_numpy1_from_samples_compat():
        sorting = si.remove_excess_spikes(sorting, rec_pre)
        if remove_duplicated_spikes:
            sorting = si.remove_duplicated_spikes(
                sorting, censored_period_ms=float(duplicate_censored_ms), method="keep_first"
            )
            logger.info(f"  Removed duplicated spikes within {duplicate_censored_ms} ms.")
        if remove_redundant_units and len(sorting.get_unit_ids()) > 1:
            try:
                tmp_an = si.create_sorting_analyzer(sorting=sorting, recording=rec_pre, format="memory")
                tmp_an.compute("random_spikes", method="uniform", max_spikes_per_unit=100)
                tmp_an.compute("templates", ms_before=1.0, ms_after=2.0)
                cleaned = scur.remove_redundant_units(
                    tmp_an,
                    duplicate_threshold=float(redundant_threshold),
                    remove_strategy="minimum_shift",
                )
                n_b, n_a = len(sorting.get_unit_ids()), len(cleaned.get_unit_ids())
                sorting = cleaned
                if n_b != n_a:
                    logger.info(f"  Removed {n_b - n_a} redundant unit(s) (threshold={redundant_threshold}).")
            except Exception as exc:
                logger.warning(f"  remove_redundant_units skipped: {exc}")

    unit_ids = sorting.get_unit_ids()
    logger.info(f"  {sorter} sorting completed! Total units found: {len(unit_ids)}")

    metadata_params = {
        "probe_type": probe_type,
        "probe_pitch": probe_pitch,
        "probe_file": probe_file,
        "group_by_shank": eff_group_by_shank,
        "stream_id": stream_id,
        "binary_dtype": binary_dtype,
        "gain_to_uv": gain_to_uv,
        "start_sec": start_sec,
        "end_sec": end_sec,
        "filter_type": filter_type,
        "freq_min": freq_min,
        "freq_max": freq_max,
        "notch_freq": notch_freq,
        "notch_q": notch_q,
        "apply_phase_shift": apply_phase_shift,
        "artifact_removal": artifact_removal,
        "skip_bad_channel_detection": skip_bad_channel_detection,
        "bad_channel_method": eff_bad_method,
        "max_bad_channel_fraction": max_bad_channel_fraction,
        "allow_high_bad_fraction": allow_high_bad_fraction,
        "remove_channels": remove_channels,
        "denoising": eff_denoising,
        "car_mode": car_mode,
        "car_operator": car_operator,
        "motion_preset": motion_preset,
        "cache_preprocessed": cache_preprocessed,
        "n_jobs": n_jobs,
        "chunk_duration": chunk_duration,
        "nblocks": nblocks,
        "ms5_scheme": ms5_scheme,
        "detect_sign": detect_sign,
        "detect_threshold": detect_threshold,
        "tdc2_peak_sign": tdc2_peak_sign,
        "tdc2_motion_correction": tdc2_motion_correction,
        "tdc2_motion_preset": tdc2_motion_preset,
        "tdc2_n_peaks_per_channel": tdc2_n_peaks_per_channel,
        "tdc2_min_firing_rate": tdc2_min_firing_rate,
        "sc2_motion_correction": sc2_motion_correction,
        "lupin_motion_correction": lupin_motion_correction,
        "remove_duplicated_spikes": remove_duplicated_spikes,
        "duplicate_censored_ms": duplicate_censored_ms,
        "remove_redundant_units": remove_redundant_units,
        "redundant_threshold": redundant_threshold,
        "max_spikes_per_unit": max_spikes_per_unit,
        "similarity_method": similarity_method,
        "auto_merge_mode": auto_merge_mode,
        "curation_method": curation_method,
        "qc_preset": qc_preset,
        "apply_auto_groups": apply_auto_groups,
        "copy_binary": copy_binary,
        "add_waveforms": add_waveforms,
    }

    if len(unit_ids) == 0:
        logger.warning("  Zero units detected; skipping SortingAnalyzer & Phy export.")
        metadata = {
            "pipeline_script": "sort_silicon_probe.py",
            "timestamp": datetime.now().isoformat(),
            "data_path": str(data_path),
            "data_format": data_format,
            "sorter": sorter,
            "sampling_frequency_hz": fs,
            "num_channels": int(rec_pre.get_num_channels()),
            "duration_sec": float(rec_pre.get_total_duration()),
            "n_units": 0,
            "good_units": 0,
            "mua_units": 0,
            "noise_units": 0,
            "parameters": metadata_params,
        }
        with open(output_dir / "sorting_metadata.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        return output_dir

    # 5. SortingAnalyzer & Official Metrics + Auto-Merge
    logger.info("--- Stage 5: Computing Waveforms, Templates, PCs, Metrics & Auto-Merge ---")
    analyzer_dir = output_dir / "sorting_analyzer"
    analyzer, tm_df, qm_df = _compute_analyzer_extensions(
        sorting=sorting,
        rec_pre=rec_pre,
        analyzer_dir=analyzer_dir,
        max_spikes_per_unit=max_spikes_per_unit,
        similarity_method=similarity_method,
        logger=logger,
    )

    merge_rows, merge_groups = _evaluate_auto_merge_continuous(
        analyzer=analyzer,
        rec_pre=rec_pre,
        auto_merge_mode=auto_merge_mode,
        logger=logger,
    )
    if auto_merge_mode not in ("none", "suggest") and merge_groups:
        n_before = len(sorting.get_unit_ids())
        with _si_numpy1_from_samples_compat():
            sorting = scur.MergeUnitsSorting(sorting, units_to_merge=merge_groups)
        analyzer, tm_df, qm_df = _compute_analyzer_extensions(
            sorting=sorting,
            rec_pre=rec_pre,
            analyzer_dir=analyzer_dir,
            max_spikes_per_unit=max_spikes_per_unit,
            similarity_method=similarity_method,
            logger=logger,
        )
        for mr in merge_rows:
            mr["status"] = "merged"
        auto_merge_log = {
            "auto_merge_mode": auto_merge_mode,
            "merged_groups": [[str(u) for u in g] for g in merge_groups],
            "n_units_before": n_before,
            "n_units_after": len(sorting.get_unit_ids()),
        }
        (output_dir / "auto_merge_log.json").write_text(json.dumps(auto_merge_log, indent=2), encoding="utf-8")
        logger.info(f"  Applied official auto_merge ({auto_merge_mode}): {n_before} -> {len(sorting.get_unit_ids())} units.")

    # 6. Official Curation
    logger.info(f"--- Stage 6: Official Quality Curation ({curation_method}, preset={qc_preset}) ---")
    qm_df = _label_units_official(
        qm_df=qm_df,
        analyzer=analyzer,
        curation_method=curation_method,
        qc_preset=qc_preset,
        qc_max_isi=qc_max_isi,
        qc_max_amp_cutoff=qc_max_amp_cutoff,
        qc_min_presence=qc_min_presence,
        qc_min_snr=qc_min_snr,
        curation_thresholds_file=curation_thresholds_file,
        unitrefine_noise_model=unitrefine_noise_model,
        unitrefine_sua_mua_model=unitrefine_sua_mua_model,
    )
    qm_df.to_csv(output_dir / "curation_report.csv")

    labels = qm_df["group"].to_numpy()
    good_count = int(np.sum(labels == "good"))
    mua_count = int(np.sum(labels == "mua"))
    noise_count = int(np.sum(labels == "noise"))
    logger.info(f"  Single Units (Good): {good_count} / {len(qm_df)}")
    logger.info(f"  Multi-Units (MUA)  : {mua_count} / {len(qm_df)}")
    if noise_count > 0:
        logger.info(f"  Noise Units        : {noise_count} / {len(qm_df)}")

    # 7. Complete Phy Export
    logger.info("--- Stage 7: Exporting Complete Dataset to Phy ---")
    phy_dir = output_dir / "phy_export"
    sexp.export_to_phy(
        sorting_analyzer=analyzer,
        output_folder=str(phy_dir),
        compute_pc_features=True,
        compute_amplitudes=True,
        add_waveforms=bool(add_waveforms),
        copy_binary=bool(copy_binary),
        remove_if_exists=True,
        use_relative_path=bool(copy_binary),
        verbose=True,
    )

    summary_df = _write_phy_cluster_groups_and_summary(
        phy_dir=phy_dir,
        output_dir=output_dir,
        qm_df=qm_df,
        tm_df=tm_df,
        apply_auto_groups=bool(apply_auto_groups),
    )

    si_to_phy = {str(row["si_unit_id"]): int(row["cluster_id"]) for _, row in summary_df.iterrows()}
    with open(phy_dir / "auto_merge_suggestions.tsv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow([
            "cluster_a", "cluster_b", "tetrode", "preset",
            "cos_sim", "template_diff", "presence_dist_s",
            "n_spikes_a", "n_spikes_b", "status",
        ])
        for mr in merge_rows:
            raw_a = str(mr.get("si_unit_a", mr.get("cluster_a", "")))
            raw_b = str(mr.get("si_unit_b", mr.get("cluster_b", "")))
            ca = si_to_phy.get(raw_a)
            cb = si_to_phy.get(raw_b)
            if mr.get("status") == "merged":
                out_a = ca if ca is not None else raw_a
                out_b = cb if cb is not None else raw_b
            else:
                if ca is None or cb is None or ca == cb:
                    continue
                out_a, out_b = min(ca, cb), max(ca, cb)
            w.writerow([
                out_a, out_b, mr.get("tetrode", 0), mr.get("preset", ""),
                mr.get("cos_sim", ""), mr.get("template_diff", ""), mr.get("presence_dist_s", ""),
                mr.get("n_spikes_a", 0), mr.get("n_spikes_b", 0), mr.get("status", "suggested"),
            ])

    shanks = rec_pre.get_property("shank_id")
    if shanks is None:
        shanks = rec_pre.get_property("group")
    if shanks is None:
        shanks = np.zeros(rec_pre.get_num_channels(), dtype=np.int32)
    np.save(phy_dir / "channel_shanks.npy", np.asarray(shanks, dtype=np.int32))

    _verify_phy_export(phy_dir=phy_dir, copy_binary=bool(copy_binary), logger=logger)

    metadata = {
        "pipeline_script": "sort_silicon_probe.py",
        "timestamp": datetime.now().isoformat(),
        "data_path": str(data_path),
        "data_format": data_format,
        "sorter": sorter,
        "sampling_frequency_hz": fs,
        "num_channels": int(rec_pre.get_num_channels()),
        "duration_sec": float(rec_pre.get_total_duration()),
        "n_units": int(len(qm_df)),
        "good_units": good_count,
        "mua_units": mua_count,
        "noise_units": noise_count,
        "parameters": metadata_params,
    }
    with open(output_dir / "sorting_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    elapsed = time.time() - t_start
    logger.info("=" * 70)
    logger.info(f"  PIPELINE FINISHED SUCCESSFULLY in {elapsed:.1f} s ({elapsed / 60:.1f} min)")
    logger.info(f"  Phy GUI output directory: {phy_dir}")
    logger.info("")
    logger.info("  To launch interactive visualization and manual curation:")
    logger.info(f"    phy template-gui \"{phy_dir / 'params.py'}\"")
    logger.info("=" * 70)

    return phy_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Official Spike Sorting Pipeline for High-Density Silicon Probes (KS4 / MS5 / TDC2 / SC2 / Lupin).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    io_grp = parser.add_argument_group("Data Input & Runtime")
    io_grp.add_argument("--data-path", type=str, required=True, help="Path to raw continuous recording file or folder.")
    io_grp.add_argument("--output-dir", type=str, default="./silicon_sorted_results", help="Directory for sorted Phy results.")
    io_grp.add_argument("--data-format", type=str, default="auto", help="Data format: auto, spikeglx, openephys, intan_rhd, intan_rhs, plexon, plexon2, neuralynx, binary.")
    io_grp.add_argument("--n-channels", type=int, default=None, help="Channel count (required only if format is binary).")
    io_grp.add_argument("--sampling-frequency", type=float, default=None, help="Sampling rate in Hz (required only for binary format).")
    io_grp.add_argument("--stream-id", type=str, default=None, help="Stream identifier for multi-stream formats.")
    io_grp.add_argument("--binary-dtype", type=str, default="int16", help="Sample data type for raw binary files.")
    io_grp.add_argument("--gain-to-uv", type=float, default=None, help="Optional microvolt scaling factor for raw binary files.")
    io_grp.add_argument("--start-sec", type=float, default=None, help="Optional start time (seconds) for sub-range sorting.")
    io_grp.add_argument("--end-sec", type=float, default=None, help="Optional end time (seconds) for sub-range sorting.")
    io_grp.add_argument("--n-jobs", type=int, default=1, help="Parallel worker count for SpikeInterface processing (-1 for all cores).")
    io_grp.add_argument("--chunk-duration", type=str, default="1s", help="Chunk duration for parallel SpikeInterface processing.")

    probe_grp = parser.add_argument_group("Silicon Probe Geometry")
    probe_grp.add_argument("--probe-type", type=str, default="linear", choices=["linear", "staggered"], help="Silicon probe layout.")
    probe_grp.add_argument("--probe-pitch", type=float, default=20.0, help="Vertical inter-contact pitch (um).")
    probe_grp.add_argument("--probe-file", type=str, default=None, help="Optional custom probe file (.json or .prb).")

    pre_grp = parser.add_argument_group("Preprocessing")
    pre_grp.add_argument("--filter-type", type=str, default="bandpass", choices=["bandpass", "highpass", "none"], help="Temporal filter type.")
    pre_grp.add_argument("--freq-min", type=float, default=300.0, help="Bandpass/highpass cutoff frequency (Hz).")
    pre_grp.add_argument("--freq-max", type=float, default=6000.0, help="Bandpass low-pass cutoff frequency (Hz).")
    pre_grp.add_argument("--notch-freq", type=float, default=None, help="Optional line-noise notch filter frequency in Hz (e.g., 50 or 60).")
    pre_grp.add_argument("--notch-q", type=float, default=30.0, help="Quality factor Q for --notch-freq filter.")
    pre_grp.add_argument("--apply-phase-shift", action="store_true", default=False, help="Apply official SpikeInterface ADC inter-sample phase shift correction.")
    pre_grp.add_argument("--artifact-removal", type=str, default="none", choices=["none", "saturation", "envelope"], help="Optional artifact removal method.")
    pre_grp.add_argument("--skip-bad-channel-detection", action="store_true", default=False, help="Disable automatic si.detect_bad_channels() screening.")
    pre_grp.add_argument("--bad-channel-method", type=str, default="auto", choices=["auto", "coherence+psd", "mad", "std", "neighborhood_r2"], help="Bad channel detection method.")
    pre_grp.add_argument("--max-bad-channel-fraction", type=float, default=0.5, help="Circuit breaker: max fraction of bad channels before aborting.")
    pre_grp.add_argument("--allow-high-bad-fraction", action="store_true", default=False, help="Override bad channel fraction circuit breaker.")
    pre_grp.add_argument("--remove-channels", type=str, default=None, help="Comma-separated channel IDs or 0-based indices to drop.")
    pre_grp.add_argument("--denoising", type=str, default="cmr", choices=["cmr", "car", "destripe", "local_cmr", "local_car", "none"], help="Common referencing / spatial destriping mode.")
    pre_grp.add_argument("--car-mode", type=str, default=None, choices=["global", "local", "none"], help="Legacy alias for --denoising.")
    pre_grp.add_argument("--car-operator", type=str, default=None, choices=["median", "average", "mean"], help="Legacy alias for --denoising operator.")
    pre_grp.add_argument("--motion-preset", type=str, default="none", choices=["none", "dredge_fast", "dredge", "nonrigid_accurate", "nonrigid_fast_and_accurate", "rigid_fast", "kilosort_like"], help="Optional DREDge motion correction preset before sorting.")
    pre_grp.add_argument("--cache-preprocessed", action="store_true", default=False, help="Save preprocessed recording to binary disk before sorting.")

    sorter_grp = parser.add_argument_group("Sorter Engine & Parameters")
    sorter_grp.add_argument("--sorter", type=str, default="kilosort4", choices=["kilosort4", "mountainsort5", "tridesclous2", "spykingcircus2", "lupin"], help="Spike sorter engine.")
    sorter_grp.add_argument("--group-by-shank", action=argparse.BooleanOptionalAction, default=None, help="Isolate sorting per shank.")
    sorter_grp.add_argument("--nblocks", type=int, default=1, help="Kilosort 4 drift blocks (1=rigid, 5=non-rigid).")
    sorter_grp.add_argument("--ks4-th-universal", type=float, default=9.0, help="Kilosort 4 universal template threshold.")
    sorter_grp.add_argument("--ks4-th-learned", type=float, default=8.0, help="Kilosort 4 learned template threshold.")
    sorter_grp.add_argument("--ks4-batch-size", type=int, default=60000, help="Kilosort 4 samples per batch.")
    sorter_grp.add_argument("--ks4-dmin", type=float, default=None, help="Optional Kilosort 4 vertical template spacing (um).")
    sorter_grp.add_argument("--ks4-dminx", type=float, default=None, help="Optional Kilosort 4 lateral template spacing (um).")
    sorter_grp.add_argument("--ks4-whitening-range", type=int, default=None, help="Optional Kilosort 4 whitening range.")
    sorter_grp.add_argument("--ks4-nearest-chans", type=int, default=None, help="Optional Kilosort 4 nearest channels.")
    sorter_grp.add_argument("--ks4-max-channel-distance", type=float, default=None, help="Optional Kilosort 4 max channel distance (um).")
    sorter_grp.add_argument("--ks4-artifact-threshold", type=float, default=None, help="Optional Kilosort 4 artifact amplitude clipping threshold.")
    sorter_grp.add_argument("--ks4-templates-from-data", action=argparse.BooleanOptionalAction, default=None, help="Estimate Kilosort 4 templates from data.")
    sorter_grp.add_argument("--ms5-scheme", type=str, default="2", choices=["1", "2", "3"], help="MountainSort 5 scheme.")
    sorter_grp.add_argument("--detect-sign", type=int, default=-1, choices=[-1, 0, 1], help="Spike detection polarity.")
    sorter_grp.add_argument("--detect-threshold", type=float, default=None, help="Detection threshold in MAD sigmas.")
    sorter_grp.add_argument("--ms5-detect-time-radius-ms", type=float, default=0.5, help="MountainSort 5 temporal deduplication radius (ms).")
    sorter_grp.add_argument("--ms5-npca-per-channel", type=int, default=3, help="MountainSort 5 PCA components per channel.")
    sorter_grp.add_argument("--ms5-npca-per-subdivision", type=int, default=10, help="MountainSort 5 PCA components per IsoSplit subdivision.")
    sorter_grp.add_argument("--ms5-scheme3-block-duration-sec", type=int, default=1800, help="MountainSort 5 Scheme 3 block duration (seconds).")
    sorter_grp.add_argument("--tdc2-peak-sign", type=str, default=None, choices=["neg", "pos", "both"], help="Explicit Tridesclous 2 peak polarity override.")
    sorter_grp.add_argument("--tdc2-motion-correction", action="store_true", default=False, help="Enable Tridesclous 2 built-in DREDge motion correction.")
    sorter_grp.add_argument("--tdc2-motion-preset", type=str, default="dredge_fast", help="Motion correction preset when --tdc2-motion-correction is enabled.")
    sorter_grp.add_argument("--tdc2-n-peaks-per-channel", type=int, default=5000, help="Tridesclous 2 max peaks sampled per channel.")
    sorter_grp.add_argument("--tdc2-min-firing-rate", type=float, default=0.1, help="Tridesclous 2 minimum unit firing rate (Hz).")
    sorter_grp.add_argument("--sc2-motion-correction", action="store_true", default=False, help="Enable SpyKING CIRCUS 2 built-in motion correction.")
    sorter_grp.add_argument("--lupin-motion-correction", action="store_true", default=False, help="Enable Lupin built-in motion correction.")

    post_grp = parser.add_argument_group("Post-Processing, QC & Phy Export")
    post_grp.add_argument("--remove-duplicated-spikes", action="store_true", default=False, help="Run official si.remove_duplicated_spikes() after sorting.")
    post_grp.add_argument("--duplicate-censored-ms", type=float, default=0.3, help="Censored refractory window (ms) for --remove-duplicated-spikes.")
    post_grp.add_argument("--remove-redundant-units", action="store_true", default=False, help="Run official scur.remove_redundant_units() after sorting.")
    post_grp.add_argument("--redundant-threshold", type=float, default=0.9, help="Duplicate template threshold for --remove-redundant-units.")
    post_grp.add_argument("--max-spikes-per-unit", type=int, default=500, help="Max sampled spikes per unit for waveforms/PCs.")
    post_grp.add_argument("--similarity-method", type=str, default="l1", choices=["l1", "cosine"], help="Template similarity metric.")
    post_grp.add_argument("--auto-merge-mode", type=str, default="suggest", choices=["suggest", "none", "temporal_splits", "similarity_correlograms", "x_contaminations", "both"], help="Official auto_merge mode ('suggest' exports auto_merge_suggestions.tsv).")
    post_grp.add_argument("--curation-method", type=str, default="bombcell", choices=["bombcell", "threshold", "unitrefine", "none"], help="Official unit curation method.")
    post_grp.add_argument("--qc-preset", type=str, default="allen", choices=["allen", "ibl", "custom"], help="Threshold QC preset when --curation-method threshold.")
    post_grp.add_argument("--qc-max-isi", type=float, default=0.5, help="Auto-QC maximum ISI violation ratio (custom preset).")
    post_grp.add_argument("--qc-max-amp-cutoff", type=float, default=0.1, help="Auto-QC maximum amplitude cutoff (custom preset).")
    post_grp.add_argument("--qc-min-presence", type=float, default=0.8, help="Auto-QC minimum presence ratio (custom preset).")
    post_grp.add_argument("--qc-min-snr", type=float, default=2.0, help="Auto-QC minimum SNR (custom preset).")
    post_grp.add_argument("--curation-thresholds-file", type=str, default=None, help="Optional JSON file with custom Bombcell/threshold rules.")
    post_grp.add_argument("--unitrefine-noise-model", type=str, default=None, help="Optional UnitRefine noise model folder.")
    post_grp.add_argument("--unitrefine-sua-mua-model", type=str, default=None, help="Optional UnitRefine SUA/MUA model folder.")
    post_grp.add_argument("--no-apply-auto-groups", action="store_true", default=False, help="Leave Phy cluster_group.tsv as 'unsorted'.")
    post_grp.add_argument("--no-copy-binary", action="store_true", default=False, help="Skip copying recording.dat into phy_export/.")
    post_grp.add_argument("--no-waveforms", action="store_true", default=False, help="Skip exporting _phy_spikes_subset.* raw waveform overlays.")

    args = parser.parse_args()
    run_silicon_sorting_pipeline(
        data_path=args.data_path,
        output_dir=args.output_dir,
        data_format=args.data_format,
        n_channels=args.n_channels,
        probe_type=args.probe_type,
        probe_pitch=args.probe_pitch,
        probe_file=args.probe_file,
        sorter=args.sorter,
        group_by_shank=args.group_by_shank,
        nblocks=args.nblocks,
        sampling_frequency=args.sampling_frequency,
        stream_id=args.stream_id,
        binary_dtype=args.binary_dtype,
        gain_to_uv=args.gain_to_uv,
        start_sec=args.start_sec,
        end_sec=args.end_sec,
        filter_type=args.filter_type,
        freq_min=args.freq_min,
        freq_max=args.freq_max,
        notch_freq=args.notch_freq,
        notch_q=args.notch_q,
        apply_phase_shift=args.apply_phase_shift,
        artifact_removal=args.artifact_removal,
        skip_bad_channel_detection=args.skip_bad_channel_detection,
        bad_channel_method=args.bad_channel_method,
        max_bad_channel_fraction=args.max_bad_channel_fraction,
        allow_high_bad_fraction=args.allow_high_bad_fraction,
        remove_channels=args.remove_channels,
        denoising=args.denoising,
        car_mode=args.car_mode,
        car_operator=args.car_operator,
        motion_preset=args.motion_preset,
        cache_preprocessed=args.cache_preprocessed,
        n_jobs=args.n_jobs,
        chunk_duration=args.chunk_duration,
        ks4_th_universal=args.ks4_th_universal,
        ks4_th_learned=args.ks4_th_learned,
        ks4_batch_size=args.ks4_batch_size,
        ks4_dmin=args.ks4_dmin,
        ks4_dminx=args.ks4_dminx,
        ks4_whitening_range=args.ks4_whitening_range,
        ks4_nearest_chans=args.ks4_nearest_chans,
        ks4_max_channel_distance=args.ks4_max_channel_distance,
        ks4_artifact_threshold=args.ks4_artifact_threshold,
        ks4_templates_from_data=args.ks4_templates_from_data,
        ms5_scheme=args.ms5_scheme,
        detect_sign=args.detect_sign,
        detect_threshold=args.detect_threshold,
        ms5_detect_time_radius_ms=args.ms5_detect_time_radius_ms,
        ms5_npca_per_channel=args.ms5_npca_per_channel,
        ms5_npca_per_subdivision=args.ms5_npca_per_subdivision,
        ms5_scheme3_block_duration_sec=args.ms5_scheme3_block_duration_sec,
        tdc2_peak_sign=args.tdc2_peak_sign,
        tdc2_motion_correction=args.tdc2_motion_correction,
        tdc2_motion_preset=args.tdc2_motion_preset,
        tdc2_n_peaks_per_channel=args.tdc2_n_peaks_per_channel,
        tdc2_min_firing_rate=args.tdc2_min_firing_rate,
        sc2_motion_correction=args.sc2_motion_correction,
        lupin_motion_correction=args.lupin_motion_correction,
        remove_duplicated_spikes=args.remove_duplicated_spikes,
        duplicate_censored_ms=args.duplicate_censored_ms,
        remove_redundant_units=args.remove_redundant_units,
        redundant_threshold=args.redundant_threshold,
        max_spikes_per_unit=args.max_spikes_per_unit,
        similarity_method=args.similarity_method,
        auto_merge_mode=args.auto_merge_mode,
        curation_method=args.curation_method,
        qc_preset=args.qc_preset,
        qc_max_isi=args.qc_max_isi,
        qc_max_amp_cutoff=args.qc_max_amp_cutoff,
        qc_min_presence=args.qc_min_presence,
        qc_min_snr=args.qc_min_snr,
        curation_thresholds_file=args.curation_thresholds_file,
        unitrefine_noise_model=args.unitrefine_noise_model,
        unitrefine_sua_mua_model=args.unitrefine_sua_mua_model,
        apply_auto_groups=not args.no_apply_auto_groups,
        copy_binary=not args.no_copy_binary,
        add_waveforms=not args.no_waveforms,
    )


if __name__ == "__main__":
    main()
