"""General-Purpose Plexon Tetrode Snippet Sorting Pipeline with Sub-Sample Alignment & Official SpikeInterface/MountainSort5 Architecture.

Author: Laboratory Computational Neuroscience & In-Vivo Electrophysiology Pipeline
Architecture:
1. Official Multi-Tetrode Geometry & Provenance (`probeinterface`):
   - Hard-partitioned 4-wire discrete tetrode bundle geometry (`Probe` + `ProbeGroup`, 25 um intra-tetrode pitch, 300 um inter-tetrode spacing).
   - No hardcoded brain-region or CAR-group assumptions: completely general-purpose for discrete tetrode snippet `.plx` recordings.
2. Exact Event Reconstruction & Physics Preservation:
   - Binary Plexon PLX header parsing + Neo `PlexonRawIO` snippet extraction (Version 100..108, exact Gain -> uV scaling).
   - Plan A Temporal Window Union (`--tolerance-samples`, default 6 ticks = 0.15 ms @ 40 kHz) preserving 100% of recorded events across all 4 wires.
   - Pre-trigger baseline zeroing (`--subtract-baseline`, default True) removing slow per-waveform DC drift prior to thresholding, spline alignment, and PCA.
   - Strict Zero-Whitening Guard & optional 4-wire CAR/CMR (`--apply-car`, default False): never constructs synthetic cross-wire covariance matrices from snippet-only data.
3. Two-Stage Physiological Alignment (Solving Unaligned Trough Drift):
   - Stage 1 (`align_tetrode_snippets_spline`): Vectorized 5x `scipy.interpolate.CubicSpline` sub-sample alignment on supra-threshold events within a causal physiological trough window around `PreThr`, shifting all 4 wires rigidly onto `--align-target-sample` (default auto `PreThr + 1`, clamped cleanly) and adjusting event timestamps to the physical trough sample while smoothly handling missing boundary points via `--edge-pad-mode` (`taper` default / `edge` / `roll` / `zero`).
   - Stage 2 (Official `mountainsort5.schemes.sorting_scheme1` / `sorting_scheme3` Block Drift Tracking): Official `compute_pca_features`, `isosplit6_subdivision_method`, `compute_templates`, clamped `align_templates`, boundary-safe snippet shifting (`shift_snippets_boundary_safe`, leaving Cluster 0 noise untouched), `determine_offsets_to_peak`, `offset_times`, official `SnippetClassifier` + `subsample_snippets` + `get_labels_to_reference_labels_mapping` (with configurable `--scheme3-memory-blocks`, default 1 = strict official previous-block-only), plus aligning final waveforms onto `target_sample` so sorted templates, waveforms, and spike timestamps remain locked together.
4. Multi-Hour (3h+, Multi-Million Spike) Bounded-RAM Scalability:
   - Disk-backed `np.lib.format.open_memmap` waveform and feature buffers (`_temp_tetrode_buffers/`).
   - Strided official PCA + selectable large-sample extension (`--large-cluster-classifier`: density-proportional 12D BLAS-KNN default or official MS5 `SnippetClassifier`) when block spikes exceed `--max-cluster-samples`.
5. Official `spikeinterface.core.SortingAnalyzer` & `export_to_phy` Output (Zero Scaling Distortion):
   - Recordingless sparse `SortingAnalyzer` (`ChannelSparsity` per tetrode) computing all 9 official extensions (`random_spikes`, `waveforms`, `templates`, `template_similarity`, `template_metrics`, `unit_locations`, `correlograms`, `isi_histograms`, `quality_metrics`), persisted via `binary_folder`.
   - `spikeinterface.exporters.export_to_phy` augmented with full 12D `pc_features.npy` + `pc_feature_ind.npy`, true physical uV `amplitudes.npy` (no artificial denominator scaling), identity `whitening_mat*.npy`, `channel_shanks.npy`, automated `cluster_group.tsv`, QC TSV/JSON reports, `alignment_diagnostics.tsv`, and isolated `phylib.io.model.load_model` verification prior to atomic publishing.
"""

from __future__ import annotations

import os
import sys

# Optional user-requested thread capping prior to BLAS/NumPy/Numba initialization
def _parse_early_max_threads(argv: list[str]) -> str | None:
    for idx, arg in enumerate(argv):
        if arg == "--max-threads" and idx + 1 < len(argv):
            return argv[idx + 1]
        if arg.startswith("--max-threads="):
            return arg.split("=", 1)[1]
    return None


_early_threads = _parse_early_max_threads(sys.argv[1:])
if _early_threads is not None:
    for _env_key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        os.environ[_env_key] = _early_threads

import argparse
import contextlib
import csv
import gc
import inspect
import json
import logging
import platform
import shutil
import struct
import subprocess
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import neo
import numpy as np
import pandas as pd
import probeinterface as pi
from scipy.interpolate import CubicSpline
from sklearn import decomposition
from sklearn.neighbors import KNeighborsClassifier

try:
    from numba import njit

    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False

from mountainsort5.core.SnippetClassifier import SnippetClassifier
from mountainsort5.core.pca_solver import deterministic_pca_solver
from mountainsort5.schemes.sorting_scheme1 import (
    align_templates,
    compute_pca_features,
    compute_templates,
    determine_offsets_to_peak,
    isosplit6_subdivision_method,
    offset_times,
)
from mountainsort5.schemes.sorting_scheme2 import (
    get_labels_to_reference_labels_mapping,
    subsample_snippets,
)

import spikeinterface.core as sc
import spikeinterface.curation as scur
import spikeinterface.exporters as se
import spikeinterface.metrics  # noqa: F401 - registers quality_metrics extension
import spikeinterface.postprocessing  # noqa: F401 - registers postprocessing extensions
from spikeinterface.core.sortinganalyzer import get_extension_class


logger = logging.getLogger("AlignedTetrodeSorter")


# =============================================================================
# Logging, Memory, & Windows Mmap Helpers
# =============================================================================
def setup_pipeline_logging(log_file: Path | None = None) -> None:
    """Configure console + optional UTF-8 file logging."""
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, mode="w", encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)


if sys.platform == "win32":
    try:
        import ctypes
        from ctypes import wintypes

        _kernel32 = ctypes.windll.kernel32
        _psapi = ctypes.windll.psapi
        _kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        _psapi.EmptyWorkingSet.argtypes = [wintypes.HANDLE]
        _psapi.EmptyWorkingSet.restype = wintypes.BOOL
    except Exception:
        _kernel32 = None
        _psapi = None
else:
    _kernel32 = None
    _psapi = None


def trim_process_memory() -> None:
    """Release unreferenced objects and reclaim OS working set on Windows."""
    gc.collect()
    if _psapi is not None and _kernel32 is not None:
        try:
            _psapi.EmptyWorkingSet(_kernel32.GetCurrentProcess())
        except Exception:
            pass


def close_mmap_safely(arr: Any) -> None:
    """Flush and detach a NumPy memmap handle safely so Windows files can be moved or deleted."""
    if arr is None:
        return
    try:
        if hasattr(arr, "flush"):
            arr.flush()
    except Exception:
        pass
    mm = getattr(arr, "_mmap", None)
    if mm is not None:
        try:
            mm.close()
        except Exception:
            pass


def ensure_reader_memmap(reader: Any) -> None:
    """Ensure Neo PlexonRawIO internal file memmap is open."""
    if not hasattr(reader, "_memmap") or reader._memmap is None:
        reader._memmap = np.memmap(reader.filename, dtype="u1", offset=0, mode="r")


def release_reader_memmap(reader: Any) -> None:
    """Close Neo PlexonRawIO internal memmap to avoid retaining OS page cache across 3h files."""
    if hasattr(reader, "_memmap") and reader._memmap is not None:
        try:
            reader._memmap._mmap.close()
        except Exception:
            pass
        reader._memmap = None


# =============================================================================
# Geometry, PLX Parsing, & Plan A Multi-Wire Union Matching
# =============================================================================
def parse_tetrode_selection(spec: str | None, n_tetrodes: int) -> set[int]:
    """Parse optional 1-indexed tetrode selection string such as '1,2' or '1-4,8'."""
    if spec is None or not spec.strip():
        return set(range(1, n_tetrodes + 1))

    selected: set[int] = set()
    for token in spec.split(","):
        tok = token.strip()
        if not tok:
            continue
        if "-" in tok:
            start_s, end_s = tok.split("-", 1)
            start, end = int(start_s.strip()), int(end_s.strip())
            if start > end:
                raise ValueError(f"Invalid tetrode range '{tok}': start > end.")
            for idx in range(start, end + 1):
                if idx < 1 or idx > n_tetrodes:
                    raise ValueError(f"Tetrode index {idx} out of valid range [1, {n_tetrodes}].")
                selected.add(idx)
        else:
            idx = int(tok)
            if idx < 1 or idx > n_tetrodes:
                raise ValueError(f"Tetrode index {idx} out of valid range [1, {n_tetrodes}].")
            selected.add(idx)

    if not selected:
        raise ValueError(f"Tetrode selection '{spec}' matched 0 tetrodes.")
    return selected


def parse_online_car_groups(spec: str | None, n_channels: int) -> tuple[list[list[int]], dict[int, int]]:
    """Parse semicolon-separated 1-indexed online CAR channel groups (e.g. '1-32;33-64').

    Returns `(groups_list, chan_to_group_id)` using strictly generic 1-indexed group IDs.
    """
    if spec is None or not spec.strip():
        return [], {}
    groups: list[list[int]] = []
    chan_to_group: dict[int, int] = {}
    for raw_grp in spec.split(";"):
        raw_grp = raw_grp.strip()
        if not raw_grp:
            continue
        grp_chans: list[int] = []
        for token in raw_grp.split(","):
            token = token.strip()
            if not token:
                continue
            if "-" in token:
                s_a, s_b = token.split("-", 1)
                a, b = int(s_a.strip()), int(s_b.strip())
                lo, hi = min(a, b), max(a, b)
                for ch in range(lo, hi + 1):
                    if not (1 <= ch <= n_channels):
                        raise ValueError(f"CAR channel {ch} out of range [1, {n_channels}]")
                    if ch in chan_to_group:
                        raise ValueError(f"Channel {ch} assigned to multiple online CAR groups in {spec!r}")
                    grp_chans.append(ch)
            else:
                ch = int(token)
                if not (1 <= ch <= n_channels):
                    raise ValueError(f"CAR channel {ch} out of range [1, {n_channels}]")
                if ch in chan_to_group:
                    raise ValueError(f"Channel {ch} assigned to multiple online CAR groups in {spec!r}")
                grp_chans.append(ch)
        if grp_chans:
            grp_id = len(groups) + 1
            groups.append(sorted(set(grp_chans)))
            for ch in groups[-1]:
                chan_to_group[ch] = grp_id
    return groups, chan_to_group


def generate_tetrode_positions(
    n_channels: int = 64,
    pitch: float = 25.0,
    inter_tetrode_spacing: float = 300.0,
) -> np.ndarray:
    """Generate 2D contact positions for discrete 4-wire microwire tetrodes."""
    eff_spacing = max(pitch * 10.0, inter_tetrode_spacing)
    positions = []
    for ch in range(n_channels):
        t_idx = ch // 4
        wire_idx = ch % 4
        y_base = t_idx * eff_spacing
        x = pitch if (wire_idx % 2 == 1) else 0.0
        y = y_base + (pitch if wire_idx >= 2 else 0.0)
        positions.append([x, y])
    return np.array(positions, dtype=np.float32)


def _import_tetrode_grouping():
    """Import standalone `tetrode_grouping` across both flat `v1.x` and `neuroflow_ephys` layouts."""
    try:
        from neuroflow_ephys.probes import tetrode_grouping as tg  # type: ignore

        return tg
    except ImportError:
        pass
    here = Path(__file__).resolve().parent
    for cand in (here, here.parents[3] / "scripts" if len(here.parents) > 3 else here):
        if (cand / "tetrode_grouping.py").is_file():
            cs = str(cand)
            if cs not in sys.path:
                sys.path.insert(0, cs)
            import tetrode_grouping as tg  # type: ignore

            return tg
    raise ImportError("Could not locate tetrode_grouping.py")


def create_tetrode_probegroup(
    n_channels: int = 64,
    pitch: float = 25.0,
    inter_tetrode_spacing: float = 300.0,
    channel_groups: list[list[int]] | None = None,
) -> tuple[pi.Probe, pi.ProbeGroup]:
    """Create official ProbeInterface Probe & ProbeGroup for discrete multi-tetrode arrays."""
    tg = _import_tetrode_grouping()
    groups = channel_groups if channel_groups is not None else tg.default_tetrode_groups(n_channels)
    layout = tg.build_snippet_phy_layout(groups, n_channels=n_channels, pitch=pitch, inter_tetrode_spacing=inter_tetrode_spacing)
    return layout["probe"], layout["probegroup"]


def read_plx_binary_header_info(plx_path: str | Path) -> dict[str, int]:
    """Read hardware metadata directly from Plexon `.plx` binary header."""
    with open(plx_path, "rb") as f:
        magic = f.read(4)
        if magic != b"PLEX":
            raise ValueError(f"Invalid PLX magic header: {magic!r}, expected b'PLEX'.")
        version = struct.unpack("<I", f.read(4))[0]
        if not (100 <= version <= 108):
            raise ValueError(f"Unsupported PLX version {version} (supported: 100..108).")
        f.seek(136)
        ad_freq = struct.unpack("<I", f.read(4))[0]
        if ad_freq <= 0:
            raise ValueError(f"Invalid ADFrequency in PLX header: {ad_freq} Hz.")
        f.seek(152)
        n_pts_wave, n_pre_thr = struct.unpack("<II", f.read(8))
        if n_pts_wave <= 0 or n_pre_thr < 0 or n_pre_thr > n_pts_wave:
            raise ValueError(
                f"Invalid snippet dimensions in PLX header: NumPointsWave={n_pts_wave}, NumPointsPreThr={n_pre_thr}."
            )

    return {
        "version": int(version),
        "ad_freq": int(ad_freq),
        "n_pts_wave": int(n_pts_wave),
        "n_pre_thr": int(n_pre_thr),
    }


def determine_recording_duration(
    reader: Any,
    user_duration_sec: float | None = None,
) -> tuple[float | None, str]:
    """Determine recording session duration hierarchically from metadata or continuous streams."""
    if user_duration_sec is not None and user_duration_sec > 0:
        return float(user_duration_sec), "user_specified (--recording-duration-sec)"

    try:
        n_streams = reader.signal_streams_count()
        for s_idx in range(n_streams):
            size = reader.get_signal_size(0, 0, s_idx)
            stream_id = reader.header["signal_streams"][s_idx]["id"]
            stream_channels = [ch for ch in reader.header["signal_channels"] if ch["stream_id"] == stream_id]
            if len(stream_channels) > 0 and size > 0:
                sr = float(stream_channels[0]["sampling_rate"])
                if sr > 0:
                    stream_name = str(reader.header["signal_streams"][s_idx]["name"])
                    return float(size) / sr, f"continuous_stream ({stream_name})"
    except Exception as exc:
        logger.debug(f"Could not extract continuous stream duration: {exc}")

    try:
        for e_idx in range(reader.event_channels_count()):
            chan_name = str(reader.header["event_channels"][e_idx]["name"]).strip().lower()
            if "stop" in chan_name:
                ts = reader.get_event_timestamps(0, 0, e_idx)
                if len(ts) > 0:
                    fs = float(reader._global_ssampling_rate)
                    return float(ts[-1]) / fs, f"hardware_stop_event ({chan_name})"
    except Exception as exc:
        logger.debug(f"Could not extract hardware Stop event: {exc}")

    try:
        t_stop = reader.segment_t_stop(0, 0)
        t_start = reader.segment_t_start(0, 0)
        if t_stop is not None and t_start is not None and t_stop > t_start:
            return float(t_stop - t_start), "neo_segment_bounds"
    except Exception as exc:
        logger.debug(f"Could not extract Neo segment bounds: {exc}")

    return None, "unavailable"


def get_channel_gain_to_uv(reader: Any, spike_channel_idx: int, plx_version: int) -> float:
    """Compute exact ADC count -> microvolt (uV) scaling factor from PLX channel header."""
    header = reader.header["spike_channels"][spike_channel_idx]
    wf_gain = float(header["wf_gain"])
    if not np.isfinite(wf_gain) or wf_gain <= 0:
        raise ValueError(f"Invalid wf_gain ({wf_gain}) for spike channel {spike_channel_idx}")

    wf_units = str(header["wf_units"]).strip().lower()
    if wf_units in ("uv", "μv"):
        return wf_gain
    if wf_units == "mv":
        return wf_gain * 1000.0
    if wf_units == "v":
        return wf_gain * 1e6
    return wf_gain * 1000.0 if plx_version >= 105 else wf_gain * 1e6


def compute_mad_noise_sigma(baseline_samples: np.ndarray) -> float:
    """Estimate robust noise standard deviation via MAD: median(|x - median(x)|) / 0.6745."""
    x = baseline_samples.ravel()
    if len(x) == 0:
        return 1.0
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    sigma = float(mad / 0.6745)
    if sigma < 1e-4:
        sigma = float(np.std(x)) + 1e-6
    return sigma


def _merge_sorted_events_python(
    all_ts: np.ndarray,
    all_wires: np.ndarray,
    all_indices: np.ndarray,
    tolerance_samples: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Greedy chronological 4-wire trigger merger within `tolerance_samples` (shared JIT/Python kernel)."""
    total_ev = len(all_ts)
    out_timestamps = np.empty(total_ev, dtype=np.int64)
    out_wire_idx = np.full((total_ev, 4), -1, dtype=np.int32)

    cluster_count = 0
    i = 0
    while i < total_ev:
        t_anchor = all_ts[i]
        out_timestamps[cluster_count] = t_anchor
        out_wire_idx[cluster_count, all_wires[i]] = all_indices[i]

        j = i + 1
        while j < total_ev and (all_ts[j] - t_anchor) <= tolerance_samples:
            w_j = all_wires[j]
            if out_wire_idx[cluster_count, w_j] == -1:
                out_wire_idx[cluster_count, w_j] = all_indices[j]
                j += 1
            else:
                break
        cluster_count += 1
        i = j

    return out_timestamps[:cluster_count], out_wire_idx[:cluster_count]


_merge_sorted_events_kernel = njit(cache=True)(_merge_sorted_events_python) if HAS_NUMBA else _merge_sorted_events_python


def match_and_merge_tetrode_spikes_windowed(
    raw_timestamps: list[np.ndarray],
    tolerance_samples: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """Plan A: Multi-channel temporal window union for asynchronous 4-wire tetrode triggers.

    Preserves 100% of triggers across all 4 wires. Non-triggering wires receive index -1
    (baseline-filled in the 4-wire waveform tensor) rather than dropping partially triggered spikes.
    """
    events_list = []
    total_ev = 0
    for w in range(4):
        ts = raw_timestamps[w]
        n_w = len(ts)
        total_ev += n_w
        if n_w > 0:
            events_list.append((ts, np.full(n_w, w, dtype=np.int8), np.arange(n_w, dtype=np.int32)))

    if total_ev == 0:
        return np.zeros(0, dtype=np.int64), np.zeros((0, 4), dtype=np.int32)

    all_ts = np.concatenate([x[0] for x in events_list])
    all_wires = np.concatenate([x[1] for x in events_list])
    all_indices = np.concatenate([x[2] for x in events_list])

    sort_order = np.argsort(all_ts, kind="mergesort")
    all_ts = all_ts[sort_order]
    all_wires = all_wires[sort_order]
    all_indices = all_indices[sort_order]

    return _merge_sorted_events_kernel(all_ts, all_wires, all_indices, int(tolerance_samples))


def apply_spikeinterface_car_to_snippets(
    snippets: np.ndarray,
    sampling_rate: float = 40000.0,
    operator: str = "median",
) -> None:
    """Optionally apply official SpikeInterface CAR/CMR across the 4 wires within one tetrode in chunks."""
    import spikeinterface.preprocessing as spre

    n_spk, n_pts, n_wires = snippets.shape
    if n_spk == 0 or n_wires < 2:
        return

    chunk_spks = 50000
    for c_start in range(0, n_spk, chunk_spks):
        c_end = min(c_start + chunk_spks, n_spk)
        chunk = np.asarray(snippets[c_start:c_end], dtype=np.float32)
        flat_traces = chunk.reshape(-1, n_wires)
        rec = sc.NumpyRecording(traces_list=flat_traces, sampling_frequency=sampling_rate)
        rec_car = spre.common_reference(rec, reference="global", operator=operator)
        car_traces = rec_car.get_traces().astype(np.float32)
        snippets[c_start:c_end] = car_traces.reshape(c_end - c_start, n_pts, n_wires)


# =============================================================================
# Stage 1 & Stage 2 Sub-Sample Cubic Spline & Boundary-Safe Waveform Alignment
# =============================================================================
def evaluate_cubic_spline_shifted(
    wf_chunk: np.ndarray,
    shifts: np.ndarray,
    edge_pad_mode: str = "taper",
    max_taper_span: float = 8.0,
    cs: CubicSpline | None = None,
) -> np.ndarray:
    """Shift a chunk of 4-wire waveforms `(N, T, M)` rigidly by per-spike continuous `shifts`.

    Positive `shifts[i] > 0` moves the waveform right (`out[:, j, :]` samples from `j - shifts[i]`),
    matching `np.roll(x, shift=+s, axis=1)` for interior points. Accepts optional precomputed
    `cs` to eliminate redundant tridiagonal spline solves across search and shift passes.

    Edge policies (`edge_pad_mode`):
    - `taper` (default): clamped `CubicSpline` boundary value multiplied by a C^1 half-cosine
      decay toward resting baseline (`0.0 uV`) across missing edge points, preventing secondary-burst
      wrap-around while avoiding hard step discontinuities.
    - `edge`: nearest-endpoint clamp (`CubicSpline` evaluated at `clip(t, 0, T-1)`).
    - `roll`: periodic cyclic extension generalizing `np.roll` to sub-sample shifts.
    - `zero`: strictly zero out-of-bounds indices while spline-interpolating interior samples.
    """
    n_spk, n_pts, n_wires = wf_chunk.shape
    if n_spk == 0 or n_pts < 2:
        return wf_chunk.astype(np.float32, copy=True)

    shifts_f = np.asarray(shifts, dtype=np.float64)
    if np.all(np.abs(shifts_f) < 1e-6):
        return np.asarray(wf_chunk, dtype=np.float32)

    x_grid = np.arange(n_pts, dtype=np.float64)
    t_eval = x_grid[None, :] - shifts_f[:, None]  # (N, T)

    if cs is None:
        cs = CubicSpline(x_grid, np.asarray(wf_chunk, dtype=np.float64), axis=1, bc_type="not-a-knot")
    coeffs = cs.c  # shape (4, T-1, N, M)
    i_idx = np.arange(n_spk)[:, None]

    if edge_pad_mode == "roll":
        t_mod = np.mod(t_eval, float(n_pts))
        in_spline = t_mod <= float(n_pts - 1)
        t_sp = np.clip(t_mod, 0.0, float(n_pts - 1))
        k = np.clip(np.floor(t_sp).astype(np.int32), 0, n_pts - 2)
        dt = (t_sp - k)[..., None]
        out = (
            ((coeffs[0, k, i_idx, :] * dt + coeffs[1, k, i_idx, :]) * dt + coeffs[2, k, i_idx, :]) * dt
            + coeffs[3, k, i_idx, :]
        )
        wrap_mask = ~in_spline
        if np.any(wrap_mask):
            frac = (t_mod - float(n_pts - 1))[..., None]
            seam = (1.0 - frac) * wf_chunk[:, -1:, :] + frac * wf_chunk[:, :1, :]
            out = np.where(wrap_mask[..., None], seam, out)
        return out.astype(np.float32)

    t_clamped = np.clip(t_eval, 0.0, float(n_pts - 1))
    k = np.clip(np.floor(t_clamped).astype(np.int32), 0, n_pts - 2)
    dt = (t_clamped - k)[..., None]
    out = (
        ((coeffs[0, k, i_idx, :] * dt + coeffs[1, k, i_idx, :]) * dt + coeffs[2, k, i_idx, :]) * dt
        + coeffs[3, k, i_idx, :]
    )

    if edge_pad_mode == "edge":
        return out.astype(np.float32)

    if edge_pad_mode == "zero":
        in_bounds = (t_eval >= -1e-9) & (t_eval <= float(n_pts - 1) + 1e-9)
        return np.where(in_bounds[..., None], out, 0.0).astype(np.float32)

    if edge_pad_mode == "taper":
        d_out = np.maximum(-t_eval, 0.0) + np.maximum(t_eval - float(n_pts - 1), 0.0)
        span = max(float(max_taper_span), 4.0)
        w_keep = 0.5 * (1.0 + np.cos(np.pi * np.clip(d_out / span, 0.0, 1.0)))
        return (out * w_keep[..., None]).astype(np.float32)

    raise ValueError(f"Unsupported edge_pad_mode: {edge_pad_mode!r}")


def _find_windowed_troughs_cubic(
    wf_chunk: np.ndarray,
    win_start: int,
    win_end: int,
    detect_sign: int,
    oversample: int,
    cs: CubicSpline | None = None,
) -> np.ndarray:
    """Locate continuous sub-sample extreme index per spike across all 4 wires inside `[win_start, win_end]`."""
    n_spk, n_pts, _ = wf_chunk.shape
    x_grid = np.arange(n_pts, dtype=np.float64)
    n_fine = int((win_end - win_start) * oversample) + 1
    fine_grid = np.linspace(float(win_start), float(win_end), max(n_fine, 2))

    if cs is None:
        cs = CubicSpline(x_grid, np.asarray(wf_chunk, dtype=np.float64), axis=1, bc_type="not-a-knot")
    fine_vals = cs(fine_grid)  # (N_chunk, n_fine, 4)

    if detect_sign < 0:
        flat_best = np.argmin(fine_vals.reshape(n_spk, -1), axis=1)
    elif detect_sign > 0:
        flat_best = np.argmax(fine_vals.reshape(n_spk, -1), axis=1)
    else:
        flat_best = np.argmax(np.abs(fine_vals).reshape(n_spk, -1), axis=1)

    fine_time_idx = flat_best // wf_chunk.shape[2]
    return fine_grid[fine_time_idx]


def align_tetrode_snippets_spline(
    t_waveforms_4ch: np.ndarray,
    t_timestamps: np.ndarray,
    active_inds: np.ndarray | None,
    pre_thr: int,
    target_sample: int,
    search_left: int = 4,
    search_right: int = 8,
    oversample: int = 5,
    detect_sign: int = -1,
    edge_pad_mode: str = "taper",
    clock_ratio: float = 1.0,
    chunk_size: int = 25000,
) -> dict[str, float | int]:
    """Stage 1 alignment: rigid 4-wire 5x CubicSpline sub-sample trough alignment before clustering.

    Uses single-solve CubicSpline reuse per chunk so trough search and sub-sample waveform shifting
    stay bit-exact while eliminating redundant tridiagonal solves (~3x faster). Post-alignment
    summary diagnostics are sampled uniformly up to 10,000 spikes without altering exported data.
    """
    n_spk, n_pts, _ = t_waveforms_4ch.shape
    win_start = max(0, min(n_pts - 2, int(pre_thr) - int(search_left)))
    win_end = max(win_start + 1, min(n_pts - 1, int(pre_thr) + int(search_right)))
    max_shift = max(abs(target_sample - win_start), abs(target_sample - win_end), 4)

    if active_inds is None:
        target_indices = np.arange(n_spk, dtype=np.int64)
    else:
        target_indices = np.asarray(active_inds, dtype=np.int64)

    n_target = len(target_indices)
    if n_target == 0:
        return {
            "n_aligned": 0,
            "before_trough_median": float(target_sample),
            "before_trough_iqr": 0.0,
            "before_trough_p05": float(target_sample),
            "before_trough_p95": float(target_sample),
            "after_trough_median": float(target_sample),
            "after_trough_iqr": 0.0,
        }

    x_grid = np.arange(n_pts, dtype=np.float64)
    before_troughs = np.empty(n_target, dtype=np.float32)
    after_diag_parts: list[np.ndarray] = []
    after_win_start = max(0, target_sample - max(2, search_left))
    after_win_end = min(n_pts - 1, target_sample + max(2, search_right))
    diag_stride = max(1, n_target // 10000)

    for c_s in range(0, n_target, chunk_size):
        c_e = min(c_s + chunk_size, n_target)
        idx_chunk = target_indices[c_s:c_e]
        wf_chunk = np.asarray(t_waveforms_4ch[idx_chunk], dtype=np.float32)

        cs = CubicSpline(x_grid, np.asarray(wf_chunk, dtype=np.float64), axis=1, bc_type="not-a-knot")
        trough_sub = _find_windowed_troughs_cubic(
            wf_chunk=wf_chunk,
            win_start=win_start,
            win_end=win_end,
            detect_sign=detect_sign,
            oversample=oversample,
            cs=cs,
        )
        before_troughs[c_s:c_e] = trough_sub.astype(np.float32)

        deltas = float(target_sample) - trough_sub
        wf_aligned = evaluate_cubic_spline_shifted(
            wf_chunk=wf_chunk,
            shifts=deltas,
            edge_pad_mode=edge_pad_mode,
            max_taper_span=float(max_shift),
            cs=cs,
        )
        del cs
        t_waveforms_4ch[idx_chunk] = wf_aligned

        if clock_ratio != 1.0:
            ts_delta = np.round((trough_sub - float(pre_thr)) * clock_ratio).astype(np.int64)
        else:
            ts_delta = np.round(trough_sub - float(pre_thr)).astype(np.int64)
        t_timestamps[idx_chunk] = t_timestamps[idx_chunk] + ts_delta

        wf_diag = wf_aligned[::diag_stride] if diag_stride > 1 else wf_aligned
        after_diag_parts.append(
            _find_windowed_troughs_cubic(
                wf_chunk=wf_diag,
                win_start=after_win_start,
                win_end=after_win_end,
                detect_sign=detect_sign,
                oversample=oversample,
            ).astype(np.float32)
        )

    if hasattr(t_waveforms_4ch, "flush"):
        t_waveforms_4ch.flush()
    np.maximum(t_timestamps, 0, out=t_timestamps)

    after_troughs = np.concatenate(after_diag_parts)
    b_p05, b_q25, b_med, b_q75, b_p95 = np.percentile(before_troughs, [5, 25, 50, 75, 95])
    a_q25, a_med, a_q75 = np.percentile(after_troughs, [25, 50, 75])
    return {
        "n_aligned": int(n_target),
        "before_trough_median": float(b_med),
        "before_trough_iqr": float(b_q75 - b_q25),
        "before_trough_p05": float(b_p05),
        "before_trough_p95": float(b_p95),
        "after_trough_median": float(a_med),
        "after_trough_iqr": float(a_q75 - a_q25),
    }


def shift_snippets_boundary_safe(
    snippets: np.ndarray,
    offsets: np.ndarray,
    labels: np.ndarray,
    edge_pad_mode: str = "taper",
    max_taper_span: float = 6.0,
) -> np.ndarray:
    """Shift snippets per cluster `k >= 1` using boundary-safe filling instead of wrap-around `np.roll`.

    Cluster `0` (sub-threshold noise) is preserved bit-for-bit untouched.
    Positive `offsets[k - 1] > 0` shifts waveforms right (`new[j] = old[j - offset]`).
    """
    if len(labels) == 0:
        return snippets
    out = np.array(snippets, dtype=np.float32, copy=True)
    n_pts = out.shape[1]
    k_max = min(int(np.max(labels)), len(offsets))

    for k in range(1, k_max + 1):
        shift_k = int(offsets[k - 1])
        if shift_k == 0:
            continue
        inds = np.flatnonzero(labels == k)
        if len(inds) == 0:
            continue

        wf_k = out[inds]
        if edge_pad_mode == "roll":
            out[inds] = np.roll(wf_k, shift=shift_k, axis=1)
            continue

        shifted = np.empty_like(wf_k)
        abs_s = abs(shift_k)
        if abs_s >= n_pts:
            if edge_pad_mode == "zero" or edge_pad_mode == "taper":
                shifted.fill(0.0)
            else:
                fill_val = wf_k[:, :1, :] if shift_k > 0 else wf_k[:, -1:, :]
                shifted[:] = fill_val
            out[inds] = shifted
            continue

        if shift_k > 0:
            shifted[:, shift_k:, :] = wf_k[:, : n_pts - shift_k, :]
            edge_src = wf_k[:, :1, :]
            d_out = np.arange(shift_k, 0, -1, dtype=np.float32)[None, :, None]
            if edge_pad_mode == "zero":
                shifted[:, :shift_k, :] = 0.0
            elif edge_pad_mode == "edge":
                shifted[:, :shift_k, :] = edge_src
            else:  # taper
                span = max(float(max_taper_span), float(abs_s), 4.0)
                w_keep = 0.5 * (1.0 + np.cos(np.pi * np.clip(d_out / span, 0.0, 1.0)))
                shifted[:, :shift_k, :] = edge_src * w_keep
        else:
            # shift_k < 0: move samples left (`new[:n_pts - abs_s] = old[abs_s:]`)
            shifted[:, : n_pts - abs_s, :] = wf_k[:, abs_s:, :]
            edge_src = wf_k[:, -1:, :]
            d_out = np.arange(1, abs_s + 1, dtype=np.float32)[None, :, None]
            if edge_pad_mode == "zero":
                shifted[:, n_pts - abs_s :, :] = 0.0
            elif edge_pad_mode == "edge":
                shifted[:, n_pts - abs_s :, :] = edge_src
            else:  # taper
                span = max(float(max_taper_span), float(abs_s), 4.0)
                w_keep = 0.5 * (1.0 + np.cos(np.pi * np.clip(d_out / span, 0.0, 1.0)))
                shifted[:, n_pts - abs_s :, :] = edge_src * w_keep

        out[inds] = shifted
    return out


def clamp_offsets(offsets: np.ndarray, max_shift: int) -> np.ndarray:
    """Clamp integer cluster offsets strictly into `[-max_shift, +max_shift]` and guard non-finite values."""
    arr = np.asarray(offsets)
    safe = np.where(np.isfinite(arr), arr, 0)
    return np.clip(np.round(safe).astype(np.int32), -int(max_shift), int(max_shift))


# =============================================================================
# Official MountainSort 5 Feature Extraction & Memory-Safe Scaling (3h+ safe)
# =============================================================================
def _extract_strided_pca_model(
    X_full: np.ndarray,
    npca: int,
    active_inds: np.ndarray | None,
    max_fit_samples: int = 200000,
) -> tuple[Any, int]:
    """Fit official MountainSort5 deterministic PCA on uniform strided subset when >200k spikes."""
    n_total = len(active_inds) if active_inds is not None else X_full.shape[0]
    D = X_full.shape[1]
    npca_eff = min(int(npca), int(n_total), int(D))
    if npca_eff < 1:
        raise ValueError("Cannot fit PCA on zero samples/features.")

    step = max(1, n_total // max_fit_samples)
    if active_inds is not None:
        fit_indices = active_inds[::step][:max_fit_samples]
    else:
        fit_indices = np.arange(0, n_total, step, dtype=np.int64)[:max_fit_samples]

    X_fit = np.concatenate(
        [np.asarray(X_full[fit_indices[i : i + 25000]], dtype=np.float32) for i in range(0, len(fit_indices), 25000)],
        axis=0,
    )
    solver = deterministic_pca_solver(int(X_fit.shape[0]), int(D))
    pca = decomposition.PCA(n_components=npca_eff, svd_solver=solver, random_state=0)
    pca.fit(X_fit)
    del X_fit
    return pca, npca_eff


def estimate_per_wire_baseline_sigma(
    t_waveforms_4ch: np.ndarray,
    pre_pts: int,
    max_samples: int = 50000,
) -> np.ndarray:
    """Estimate robust per-wire baseline MAD sigma `(4,)` from pre-trigger samples for diagonal normalization."""
    n_spk, n_pts, n_wires = t_waveforms_4ch.shape
    pre_end = max(1, min(int(pre_pts), n_pts))
    if n_spk == 0:
        return np.ones(n_wires, dtype=np.float32)

    n_est = min(n_spk, max_samples)
    est_inds = (np.arange(0, n_est, dtype=np.int64) * n_spk) // n_est
    est_base = np.concatenate(
        [
            np.asarray(t_waveforms_4ch[est_inds[s : s + 10000], :pre_end, :], dtype=np.float32)
            for s in range(0, n_est, 10000)
        ],
        axis=0,
    )
    scales = np.ones(n_wires, dtype=np.float32)
    for w in range(n_wires):
        sig = compute_mad_noise_sigma(est_base[:, :, w])
        scales[w] = float(sig) if np.isfinite(sig) and sig >= 1.0 else 1.0
    return scales


def compute_pca_features_normalized(
    t_waveforms_4ch: np.ndarray,
    wire_scales: np.ndarray | None,
    npca: int,
    active_inds: np.ndarray | None = None,
    max_exact_samples: int = 200000,
    feat_slice: tuple[int, int] | None = None,
    wire_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Compute official MS5 PCA features with optional core-window slicing & per-wire weights.

    Never mutates `t_waveforms_4ch`; physical uV waveforms stay untouched.
    """
    n_spk, n_pts, n_wires = t_waveforms_4ch.shape
    t0, t1 = (0, n_pts) if feat_slice is None else (max(0, int(feat_slice[0])), min(n_pts, int(feat_slice[1])))
    if t1 <= t0:
        t0, t1 = 0, n_pts
    n_pts_eff = t1 - t0
    D = n_pts_eff * n_wires
    n_target = len(active_inds) if active_inds is not None else n_spk
    npca_eff = min(int(npca), int(n_target), int(D))
    if n_target == 0 or D == 0 or npca_eff == 0:
        return np.zeros((0, max(1, npca_eff)), dtype=np.float32)

    if wire_weights is not None:
        inv_scale = np.asarray(wire_weights, dtype=np.float32)[None, None, :]
    elif wire_scales is not None:
        inv_scale = (1.0 / wire_scales.astype(np.float32))[None, None, :]
    else:
        inv_scale = None

    if n_target <= max_exact_samples:
        wf_sub = np.asarray(
            t_waveforms_4ch[:, t0:t1, :] if active_inds is None else t_waveforms_4ch[active_inds, t0:t1, :],
            dtype=np.float32,
        )
        if inv_scale is not None:
            wf_sub = wf_sub * inv_scale
        return compute_pca_features(wf_sub.reshape(n_target, D), npca=npca_eff).astype(np.float32, copy=False)

    step = max(1, n_target // max_exact_samples)
    fit_inds = active_inds[::step][:max_exact_samples] if active_inds is not None else np.arange(0, n_target, step, dtype=np.int64)[:max_exact_samples]
    fit_chunks = []
    for i in range(0, len(fit_inds), 25000):
        c_wf = np.asarray(t_waveforms_4ch[fit_inds[i : i + 25000], t0:t1, :], dtype=np.float32)
        if inv_scale is not None:
            c_wf = c_wf * inv_scale
        fit_chunks.append(c_wf.reshape(len(c_wf), D))
    X_fit = np.concatenate(fit_chunks, axis=0)
    solver = deterministic_pca_solver(int(X_fit.shape[0]), int(D))
    pca = decomposition.PCA(n_components=npca_eff, svd_solver=solver, random_state=0)
    pca.fit(X_fit)
    del X_fit, fit_chunks

    out = np.empty((n_target, npca_eff), dtype=np.float32)
    for c_s in range(0, n_target, 50000):
        c_e = min(c_s + 50000, n_target)
        idx_chunk = slice(c_s, c_e) if active_inds is None else active_inds[c_s:c_e]
        c_wf = np.asarray(t_waveforms_4ch[idx_chunk, t0:t1, :], dtype=np.float32)
        if inv_scale is not None:
            c_wf = c_wf * inv_scale
        out[c_s:c_e] = pca.transform(c_wf.reshape(len(c_wf), D)).astype(np.float32)
    return out


# =============================================================================
# Pre-Clustering Guards: Core-Window Slicing, Dead Wires & Artifact Isolation
# =============================================================================
def parse_feature_window_slice(
    spec: str | None,
    n_pts: int,
    sampling_rate: float,
    anchor_sample: int,
) -> tuple[int, int]:
    """Convert `--feature-window-ms` (e.g. '-0.25,0.65' or 'none') to sample slice `[s, e)`."""
    if spec is None or str(spec).strip().lower() in ("", "none", "full", "all"):
        return 0, int(n_pts)
    parts = [p.strip() for p in str(spec).replace(";", ",").split(",") if p.strip()]
    if len(parts) != 2:
        raise ValueError(f"Invalid --feature-window-ms {spec!r}; expected 'start_ms,end_ms' or 'none'.")
    start_ms = float(parts[0])
    end_ms = float(parts[1])
    if start_ms >= end_ms:
        raise ValueError(f"--feature-window-ms start ({start_ms}) must be < end ({end_ms}).")
    s = max(0, int(round(anchor_sample + start_ms * float(sampling_rate) / 1000.0)))
    e = min(int(n_pts), int(round(anchor_sample + end_ms * float(sampling_rate) / 1000.0)))
    if e - s < 4:
        logger.warning(f"  Feature window [{s}, {e}) < 4 samples; falling back to full waveform [0, {n_pts}).")
        return 0, int(n_pts)
    return s, e


def detect_dead_wires_mask(
    t_waveforms_4ch: np.ndarray,
    active_inds: np.ndarray | None = None,
    min_ptp_uv: float = 1.0,
    min_std_uv: float = 0.25,
) -> np.ndarray:
    """Return boolean mask `(4,)` of live wires (`True` = live, `False` = dead/zero-padded)."""
    n_spk, _, n_wires = t_waveforms_4ch.shape
    if n_spk == 0:
        return np.ones(n_wires, dtype=bool)
    pool = active_inds if active_inds is not None and len(active_inds) > 0 else np.arange(n_spk, dtype=np.int64)
    n_est = min(len(pool), 20000)
    sub_idx = pool[(np.arange(0, n_est, dtype=np.int64) * len(pool)) // n_est]
    wf_sub = np.asarray(t_waveforms_4ch[sub_idx], dtype=np.float32)
    ptps = np.ptp(wf_sub, axis=1)
    p99_ptp = np.percentile(ptps, 99, axis=0)
    stds = np.std(wf_sub, axis=(0, 1))
    alive = (p99_ptp >= float(min_ptp_uv)) & (stds >= float(min_std_uv))
    if not np.any(alive):
        return np.ones(n_wires, dtype=bool)
    return alive


def detect_extreme_amplitude_artifacts(
    t_waveforms_4ch: np.ndarray,
    mad_sigma_mult: float = 12.0,
    max_uv: float | None = None,
    alive_mask: np.ndarray | None = None,
    min_floor_uv: float = 500.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Isolate extreme amplitude / ADC saturation clips before PCA so SVD axes aren't hijacked."""
    n_spk, n_pts, n_wires = t_waveforms_4ch.shape
    if n_spk == 0 or (max_uv is None and mad_sigma_mult <= 0):
        return np.zeros(n_spk, dtype=bool), {"n_artifacts": 0, "threshold_uv": None, "n_saturated": 0}

    w_mask = np.ones(n_wires, dtype=bool) if alive_mask is None else np.asarray(alive_mask, dtype=bool)
    if not np.any(w_mask):
        w_mask = np.ones(n_wires, dtype=bool)
    w_inds = np.flatnonzero(w_mask)

    peak_abs = np.empty(n_spk, dtype=np.float32)
    wire_max_abs = np.zeros(len(w_inds), dtype=np.float32)
    for c_s in range(0, n_spk, 50000):
        c_e = min(c_s + 50000, n_spk)
        c_wf = np.abs(np.asarray(t_waveforms_4ch[c_s:c_e][:, :, w_inds], dtype=np.float32))
        peak_abs[c_s:c_e] = np.max(c_wf, axis=(1, 2))
        wire_max_abs = np.maximum(wire_max_abs, np.max(c_wf, axis=(0, 1)))

    med_amp = float(np.median(peak_abs))
    mad_amp = float(1.4826 * np.median(np.abs(peak_abs - med_amp)))
    if max_uv is not None and max_uv > 0:
        thr_uv = float(max_uv)
    else:
        thr_uv = max(float(min_floor_uv), float(med_amp + float(mad_sigma_mult) * mad_amp))

    art_mask = peak_abs >= thr_uv

    sat_mask = np.zeros(n_spk, dtype=bool)
    rail_thresh = np.maximum(300.0, 0.99 * wire_max_abs)
    if n_pts >= 4 and np.any(wire_max_abs >= 300.0):
        for c_s in range(0, n_spk, 50000):
            c_e = min(c_s + 50000, n_spk)
            c_wf = np.asarray(t_waveforms_4ch[c_s:c_e][:, :, w_inds], dtype=np.float32)
            flat_step = (np.abs(np.diff(c_wf, axis=1)) <= 1e-4) & (np.abs(c_wf[:, :-1, :]) >= rail_thresh[None, None, :])
            run3 = flat_step[:, :-2, :] & flat_step[:, 1:-1, :] & flat_step[:, 2:, :]
            sat_mask[c_s:c_e] = np.any(run3, axis=(1, 2))

    combined = art_mask | sat_mask
    return combined, {
        "n_artifacts": int(np.sum(combined)),
        "n_amplitude_artifacts": int(np.sum(art_mask)),
        "n_saturated": int(np.sum(sat_mask)),
        "threshold_uv": float(thr_uv),
        "median_peak_uv": med_amp,
        "mad_peak_uv": mad_amp,
    }


def detect_cross_tetrode_sync_artifacts(
    tetrode_timestamps: dict[int, np.ndarray],
    sync_window_ticks: int,
    min_tetrodes: int = 4,
) -> dict[int, np.ndarray]:
    """O(N log N) sliding-window cross-tetrode synchronous artifact detector (timestamp-only)."""
    masks = {t_idx: np.zeros(len(ts), dtype=bool) for t_idx, ts in tetrode_timestamps.items()}
    if len(tetrode_timestamps) < int(min_tetrodes) or sync_window_ticks < 0:
        return masks

    t_parts: list[np.ndarray] = []
    id_parts: list[np.ndarray] = []
    loc_parts: list[np.ndarray] = []
    for t_idx, ts in tetrode_timestamps.items():
        if len(ts) == 0:
            continue
        t_parts.append(np.asarray(ts, dtype=np.int64))
        id_parts.append(np.full(len(ts), t_idx, dtype=np.int32))
        loc_parts.append(np.arange(len(ts), dtype=np.int32))
    if not t_parts:
        return masks

    all_ts = np.concatenate(t_parts)
    all_tids = np.concatenate(id_parts)
    all_locs = np.concatenate(loc_parts)
    order = np.argsort(all_ts, kind="mergesort")
    s_ts = all_ts[order]
    s_tids = all_tids[order]
    s_locs = all_locs[order]
    n_tot = len(s_ts)

    diff_mark = np.zeros(n_tot + 1, dtype=np.int32)
    counts: dict[int, int] = {}
    distinct = 0
    left = 0
    win = int(sync_window_ticks)
    req = int(min_tetrodes)

    for right in range(n_tot):
        tr = int(s_tids[right])
        c_r = counts.get(tr, 0)
        if c_r == 0:
            distinct += 1
        counts[tr] = c_r + 1

        ts_r = s_ts[right]
        while s_ts[left] < ts_r - win:
            tl = int(s_tids[left])
            c_l = counts[tl] - 1
            if c_l == 0:
                distinct -= 1
                del counts[tl]
            else:
                counts[tl] = c_l
            left += 1

        if distinct >= req:
            diff_mark[left] += 1
            diff_mark[right + 1] -= 1

    flagged = np.cumsum(diff_mark[:-1]) > 0
    if np.any(flagged):
        f_tids = s_tids[flagged]
        f_locs = s_locs[flagged]
        for t_idx in masks:
            sel = f_tids == t_idx
            if np.any(sel):
                masks[t_idx][f_locs[sel]] = True
    return masks


def compute_pca_features_official(
    X_full: np.ndarray,
    npca: int,
    active_inds: np.ndarray | None = None,
    max_exact_samples: int = 200000,
) -> np.ndarray:
    """Compute official MountainSort5 Scheme 1 PCA features with bounded-RAM striding above 200k spikes."""
    n_target = len(active_inds) if active_inds is not None else X_full.shape[0]
    D = X_full.shape[1]
    npca_eff = min(int(npca), int(n_target), int(D))
    if n_target == 0 or D == 0 or npca_eff == 0:
        return np.zeros((0, max(1, npca_eff)), dtype=np.float32)

    if n_target <= max_exact_samples:
        X_mat = np.asarray(X_full if active_inds is None else X_full[active_inds], dtype=np.float32)
        return compute_pca_features(X_mat, npca=npca_eff).astype(np.float32, copy=False)

    pca, npca_eff = _extract_strided_pca_model(X_full, npca_eff, active_inds, max_fit_samples=max_exact_samples)
    out = np.empty((n_target, npca_eff), dtype=np.float32)
    for c_s in range(0, n_target, 50000):
        c_e = min(c_s + 50000, n_target)
        idx_chunk = slice(c_s, c_e) if active_inds is None else active_inds[c_s:c_e]
        out[c_s:c_e] = pca.transform(np.asarray(X_full[idx_chunk], dtype=np.float32)).astype(np.float32)
    return out


def stream_per_wire_pca_memmap(
    t_waveforms_4ch: np.ndarray,
    feat_path: Path,
    npca_per_channel: int,
) -> None:
    """Compute 3-component PCA per wire directly into disk memmap `(N_spk, npca_per_channel, 4)` without OOM."""
    n_spk, n_pts, n_wires = t_waveforms_4ch.shape
    t_feat_3d = np.lib.format.open_memmap(
        feat_path,
        mode="w+",
        dtype=np.float32,
        shape=(n_spk, npca_per_channel, n_wires),
    )
    try:
        for w in range(n_wires):
            if n_spk <= 200000:
                wf_w = np.asarray(t_waveforms_4ch[:, :, w], dtype=np.float32)
                w_feat = compute_pca_features(wf_w, npca=npca_per_channel)
                n_keep = min(w_feat.shape[1], npca_per_channel)
                t_feat_3d[:, :n_keep, w] = w_feat[:, :n_keep]
                if n_keep < npca_per_channel:
                    t_feat_3d[:, n_keep:, w] = 0.0
                del wf_w, w_feat
            else:
                pca_w, npca_eff = _extract_strided_pca_model(
                    t_waveforms_4ch[:, :, w],
                    npca=npca_per_channel,
                    active_inds=None,
                    max_fit_samples=200000,
                )
                for c_s in range(0, n_spk, 50000):
                    c_e = min(c_s + 50000, n_spk)
                    chunk_w = np.asarray(t_waveforms_4ch[c_s:c_e, :, w], dtype=np.float32)
                    proj = pca_w.transform(chunk_w).astype(np.float32)
                    t_feat_3d[c_s:c_e, :npca_eff, w] = proj
                    if npca_eff < npca_per_channel:
                        t_feat_3d[c_s:c_e, npca_eff:, w] = 0.0
        t_feat_3d.flush()
    finally:
        close_mmap_safely(t_feat_3d)
        del t_feat_3d


def _extract_unit_prototypes(
    t_waveforms_4ch: np.ndarray,
    unit_inds: np.ndarray,
    inv_scale: np.ndarray | None,
    max_snippets: int,
    feat_slice: tuple[int, int] | None = None,
) -> np.ndarray:
    """Extract up to `max_snippets` uniformly strided, normalized `(L, T, M)` prototypes via official MS5 `subsample_snippets`."""
    t0, t1 = (
        (0, t_waveforms_4ch.shape[1])
        if feat_slice is None
        else (max(0, int(feat_slice[0])), min(t_waveforms_4ch.shape[1], int(feat_slice[1])))
    )
    if t1 <= t0:
        t0, t1 = 0, t_waveforms_4ch.shape[1]
    if len(unit_inds) == 0:
        return np.zeros((0, t1 - t0, t_waveforms_4ch.shape[2]), dtype=np.float32)
    cap = max(1, int(max_snippets))
    sub_inds = (
        unit_inds[(np.arange(0, cap, dtype=np.int64) * len(unit_inds)) // cap]
        if len(unit_inds) > cap
        else unit_inds
    )
    wf_k = np.asarray(t_waveforms_4ch[sub_inds, t0:t1, :], dtype=np.float32)
    if inv_scale is not None:
        wf_k = wf_k * inv_scale
    return subsample_snippets(wf_k, max_num=cap)


def _build_official_ms5_snippet_classifier(
    unit_prototypes: dict[int, np.ndarray],
    npca: int,
) -> SnippetClassifier | None:
    """Build and fit an official MountainSort5 `SnippetClassifier` from per-unit prototype waveforms."""
    if not unit_prototypes:
        return None
    clf = SnippetClassifier(npca=int(npca))
    total_train = 0
    for k in sorted(unit_prototypes.keys()):
        wf_k = unit_prototypes[k]
        if wf_k is None or wf_k.shape[0] == 0:
            continue
        clf.add_training_snippets(snippets=wf_k, label=int(k), offset=0)
        total_train += int(wf_k.shape[0])
    if total_train < 2:
        return None
    clf.fit()
    return clf


def run_official_ms5_clustering(
    feat_active: np.ndarray,
    npca_per_subdivision: int,
    max_isosplit_samples: int = 300000,
    max_classifier_samples: int = 5000,
    max_threads: int | None = None,
    large_cluster_classifier: str = "knn",
    t_waveforms_4ch: np.ndarray | None = None,
    block_active_inds: np.ndarray | None = None,
    wire_scales: np.ndarray | None = None,
    npca_joint: int = 12,
    classifier_max_snippets: int = 200,
) -> np.ndarray:
    """Run official `isosplit6_subdivision_method`, with selectable large-sample extension (`knn` or official `ms5`)."""
    n_spk = feat_active.shape[0]
    if n_spk == 0:
        return np.zeros(0, dtype=np.int32)
    if n_spk < 2:
        return np.ones(n_spk, dtype=np.int32)

    feat_f32 = np.ascontiguousarray(feat_active, dtype=np.float32)
    if n_spk <= max_isosplit_samples:
        return isosplit6_subdivision_method(X=feat_f32, npca_per_subdivision=npca_per_subdivision).astype(
            np.int32, copy=False
        )

    if large_cluster_classifier not in ("knn", "ms5"):
        raise ValueError(f"Unsupported large_cluster_classifier: {large_cluster_classifier!r} (expected 'knn' or 'ms5').")

    train_inds = (np.arange(0, max_isosplit_samples, dtype=np.int64) * n_spk) // max_isosplit_samples
    train_labels = isosplit6_subdivision_method(
        X=np.ascontiguousarray(feat_f32[train_inds], dtype=np.float32),
        npca_per_subdivision=npca_per_subdivision,
    ).astype(np.int32, copy=False)

    k_ids = [int(k) for k in np.unique(train_labels) if k > 0]
    if len(k_ids) == 0:
        return np.zeros(n_spk, dtype=np.int32)
    if len(k_ids) == 1:
        return np.full(n_spk, k_ids[0], dtype=np.int32)

    if large_cluster_classifier == "ms5":
        if t_waveforms_4ch is None or block_active_inds is None:
            raise ValueError("large_cluster_classifier='ms5' requires `t_waveforms_4ch` and `block_active_inds`.")
        logger.info(
            f"      Large-scale block ({n_spk:,} > {max_isosplit_samples:,}): uniform striding + "
            f"official MS5 SnippetClassifier (max {classifier_max_snippets} proto/unit)..."
        )
        inv_scale = (1.0 / wire_scales.astype(np.float32))[None, None, :] if wire_scales is not None else None
        prototypes: dict[int, np.ndarray] = {}
        for k in k_ids:
            k_global_inds = block_active_inds[train_inds[train_labels == k]]
            prototypes[k] = _extract_unit_prototypes(
                t_waveforms_4ch=t_waveforms_4ch,
                unit_inds=k_global_inds,
                inv_scale=inv_scale,
                max_snippets=classifier_max_snippets,
            )
        clf = _build_official_ms5_snippet_classifier(prototypes, npca=npca_joint)
        if clf is None:
            return np.full(n_spk, k_ids[0], dtype=np.int32)

        full_labels = np.zeros(n_spk, dtype=np.int32)
        for c_s in range(0, n_spk, 50000):
            c_e = min(c_s + 50000, n_spk)
            wf_c = np.asarray(t_waveforms_4ch[block_active_inds[c_s:c_e]], dtype=np.float32)
            if inv_scale is not None:
                wf_c = wf_c * inv_scale
            pred_c, _ = clf.classify_snippets(wf_c)
            if pred_c is not None:
                full_labels[c_s:c_e] = pred_c.astype(np.int32)
        full_labels[train_inds] = train_labels
        return full_labels

    return _extend_subsample_labels_knn(
        feat_f32=feat_f32,
        train_inds=train_inds,
        train_labels=train_labels,
        max_classifier_samples=max_classifier_samples,
    )


def _extend_subsample_labels_knn(
    feat_f32: np.ndarray,
    train_inds: np.ndarray,
    train_labels: np.ndarray,
    max_classifier_samples: int = 5000,
) -> np.ndarray:
    """Extend subsample cluster labels (1..K, 0=noise) to all spikes via density-proportional BLAS-KNN."""
    n_spk = feat_f32.shape[0]
    n_train = len(train_inds)
    n_base = min(max_classifier_samples, n_train)
    proto_pos_base = (np.arange(0, n_base, dtype=np.int64) * n_train) // n_base
    extra_parts = [proto_pos_base]
    proto_labels_base = train_labels[proto_pos_base]
    for k in np.unique(train_labels):
        k_positions = np.nonzero(train_labels == k)[0]
        min_keep = min(len(k_positions), 50)
        if int(np.sum(proto_labels_base == k)) < min_keep:
            pick = (np.arange(0, min_keep, dtype=np.int64) * len(k_positions)) // min_keep
            extra_parts.append(k_positions[pick])
    proto_pos = np.unique(np.concatenate(extra_parts))

    X_proto = np.ascontiguousarray(feat_f32[train_inds[proto_pos]], dtype=np.float32)
    y_proto = train_labels[proto_pos]

    knn = KNeighborsClassifier(
        n_neighbors=min(15, len(y_proto)),
        weights="distance",
        algorithm="brute",
        n_jobs=1,
    )
    knn.fit(X_proto, y_proto)
    del X_proto, y_proto, proto_pos

    full_labels = np.empty(n_spk, dtype=np.int32)
    for c_s in range(0, n_spk, 100000):
        c_e = min(c_s + 100000, n_spk)
        full_labels[c_s:c_e] = knn.predict(feat_f32[c_s:c_e]).astype(np.int32)
    full_labels[train_inds] = train_labels
    return full_labels


# =============================================================================
# Zero-MATLAB Official Clustering Backends (KlustaKwik, HDBSCAN, Wave_clus 3 SPC)
# =============================================================================
def _find_klustakwik_executable() -> Path | None:
    """Locate official MaskedKlustaKwik binary across repo third_party, Phy config, and PATH."""
    here = Path(__file__).resolve().parent
    candidates = [
        here.parent / "third_party" / "bin" / "klustakwik.exe",
        here.parents[2] / "third_party" / "bin" / "klustakwik.exe",
        here / "bin" / "klustakwik.exe",
        here.parent / "bin" / "klustakwik.exe",
        Path.home() / ".phy" / "klustakwik.exe",
        Path.home() / ".phy" / "bin" / "klustakwik.exe",
    ]
    for exe_name in ("klustakwik.exe", "KlustaKwik", "klustakwik"):
        found = shutil.which(exe_name)
        if found:
            candidates.append(Path(found))
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _expected_waveclus_spc_binary_name() -> str:
    sys_name = sys.platform.lower()
    is_64 = sys.maxsize > 2**32 or "64" in platform.machine()
    if sys_name.startswith("win"):
        return "cluster_64.exe" if is_64 else "cluster.exe"
    if sys_name == "darwin":
        return "cluster_maci.exe" if is_64 else "cluster_mac.exe"
    return "cluster_linux64.exe" if is_64 else "cluster_linux.exe"


def _find_waveclus_spc_executable() -> Path | None:
    """Locate official Wave_clus 3.0 compiled SPC binary (`cluster_64.exe`, etc.)."""
    exe_name = _expected_waveclus_spc_binary_name()
    names = [exe_name]
    if sys.platform.lower().startswith("win") and exe_name == "cluster_64.exe":
        names.append("cluster.exe")
    here = Path(__file__).resolve().parent
    env_wc = os.environ.get("WAVECLUS_PATH")
    candidates: list[Path] = []
    for name in names:
        candidates.extend(
            [
                here.parent / "third_party" / "wave_clus" / "SPC" / name,
                here.parent / "third_party" / "bin" / name,
                here.parents[2] / "third_party" / "wave_clus" / "SPC" / name,
                here.parents[2] / "third_party" / "bin" / name,
                here / "wave_clus" / "SPC" / name,
                here / "bin" / name,
                Path.home() / ".phy" / "bin" / name,
                Path.home() / ".phy" / name,
            ]
        )
        if env_wc:
            candidates.append(Path(env_wc) / "SPC" / name)
        found = shutil.which(name)
        if found:
            candidates.append(Path(found))
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _remap_positive_contiguous(raw: np.ndarray) -> np.ndarray:
    """Remap positive labels >0 to contiguous 1..K while preserving 0 as noise."""
    arr = np.asarray(raw, dtype=np.int64).ravel()
    out = np.zeros(len(arr), dtype=np.int32)
    pos = np.sort(np.unique(arr[arr > 0]))
    if len(pos) == 0:
        return out
    lut = {int(v): idx for idx, v in enumerate(pos, start=1)}
    for v, nv in lut.items():
        out[arr == v] = nv
    return out


def run_klustakwik_clustering(
    feat_active: np.ndarray,
    min_clusters: int = 2,
    max_clusters: int = 16,
    penalty_k_log_n: float = 1.0,
    max_samples: int = 100000,
    random_seed: int = 42,
    executable: str | Path | None = None,
) -> np.ndarray:
    """Cluster spikes using official MaskedKlustaKwik C++ executable (`klustakwik.exe`), returning 1..K."""
    n_spk = feat_active.shape[0]
    if n_spk == 0:
        return np.zeros(0, dtype=np.int32)
    if n_spk < 10:
        return np.ones(n_spk, dtype=np.int32)

    exe_path = Path(executable) if executable is not None else _find_klustakwik_executable()
    if exe_path is None or not exe_path.is_file():
        raise FileNotFoundError(
            "KlustaKwik executable (`klustakwik.exe`) not found. Ensure `third_party/bin/klustakwik.exe` "
            "exists or run `python scripts/install_phy_plugins.py`."
        )

    feat_f32 = np.ascontiguousarray(np.nan_to_num(feat_active, nan=0.0, posinf=0.0, neginf=0.0), dtype=np.float32)
    cap = max(100, int(max_samples))
    if n_spk > cap:
        train_inds = (np.arange(0, cap, dtype=np.int64) * n_spk) // cap
        X_fit = feat_f32[train_inds]
    else:
        train_inds = None
        X_fit = feat_f32

    stds = np.std(X_fit, axis=0)
    keep_cols = stds > 1e-9
    if not np.any(keep_cols):
        return np.ones(n_spk, dtype=np.int32)
    X_fit = X_fit[:, keep_cols]

    max_abs = float(np.max(np.abs(X_fit)))
    if not np.isfinite(max_abs) or max_abs <= 0.0:
        return np.ones(n_spk, dtype=np.int32)
    fet_int = np.rint(X_fit * (100000.0 / max_abs)).astype(np.int64)
    n_fit, n_dims = fet_int.shape
    min_c = max(1, min(int(min_clusters), max(2, n_fit // 5)))
    max_c = max(min_c, min(int(max_clusters), max(min_c, n_fit // 3)))
    max_pos_c = max(max_c, 20)

    with tempfile.TemporaryDirectory(prefix="ms5_kk_") as tmpdir:
        tmp_path = Path(tmpdir)
        base = "kk_block"
        fet_path = tmp_path / f"{base}.fet.1"
        clu_path = tmp_path / f"{base}.clu.1"
        np.savetxt(fet_path, fet_int, fmt="%d", delimiter="\t", header=str(n_dims), comments="")
        cmd = [
            str(exe_path), base, "1",
            "-UseDistributional", "0",
            "-MinClusters", str(min_c),
            "-MaxClusters", str(max_c),
            "-MaxPossibleClusters", str(max_pos_c),
            "-PenaltyK", "0",
            "-PenaltyKLogN", f"{float(penalty_k_log_n):.6g}",
            "-RandomSeed", str(int(random_seed)),
            "-Screen", "0",
            "-Log", "0",
        ]
        popen_kwargs: dict[str, Any] = {
            "cwd": tmpdir, "stdin": subprocess.DEVNULL, "capture_output": True, "text": True, "timeout": 600,
        }
        if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW"):
            popen_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        proc = subprocess.run(cmd, **popen_kwargs)
        if proc.returncode != 0 or not clu_path.is_file():
            err_tail = (proc.stderr or proc.stdout or "").strip()[-400:]
            raise RuntimeError(f"KlustaKwik failed (rc={proc.returncode}): {err_tail}")
        raw_clu = np.loadtxt(clu_path, dtype=np.float64).astype(np.int64)
        sub_raw = raw_clu[1 : n_fit + 1]

    _, inv = np.unique(sub_raw, return_inverse=True)
    train_labels = (inv + 1).astype(np.int32)
    if train_inds is None:
        return train_labels
    return _extend_subsample_labels_knn(feat_f32, train_inds, train_labels)


def run_hdbscan_clustering(
    feat_active: np.ndarray,
    min_cluster_size: int = 30,
    min_samples: int | None = None,
    max_samples: int = 50000,
) -> np.ndarray:
    """Cluster spikes via official `sklearn.cluster.HDBSCAN`, mapping `-1` noise halo to `0`."""
    from sklearn.cluster import HDBSCAN

    n_spk = feat_active.shape[0]
    if n_spk == 0:
        return np.zeros(0, dtype=np.int32)
    mcs = max(2, int(min_cluster_size))
    if n_spk < mcs:
        return np.ones(n_spk, dtype=np.int32)

    feat_f32 = np.ascontiguousarray(np.nan_to_num(feat_active, nan=0.0, posinf=0.0, neginf=0.0), dtype=np.float32)
    cap = max(mcs + 1, int(max_samples))
    if n_spk > cap:
        train_inds = (np.arange(0, cap, dtype=np.int64) * n_spk) // cap
        X_fit = feat_f32[train_inds]
    else:
        train_inds = None
        X_fit = feat_f32

    kwargs: dict[str, Any] = {"min_cluster_size": mcs, "n_jobs": 1}
    if min_samples is not None and int(min_samples) > 0:
        kwargs["min_samples"] = int(min_samples)
    if "copy" in inspect.signature(HDBSCAN.__init__).parameters:
        kwargs["copy"] = True

    raw = HDBSCAN(**kwargs).fit_predict(X_fit).astype(np.int32)
    train_labels = np.where(raw >= 0, raw + 1, 0).astype(np.int32)
    train_labels = _remap_positive_contiguous(train_labels)
    if train_inds is None:
        return train_labels
    return _extend_subsample_labels_knn(feat_f32, train_inds, train_labels)


def _wc_haar_wavedec(spikes: np.ndarray, scales: int = 4) -> np.ndarray:
    inv_sqrt2 = np.float64(1.0 / np.sqrt(2.0))
    approx = np.asarray(spikes, dtype=np.float64)
    details: list[np.ndarray] = []
    for _ in range(max(1, int(scales))):
        lx = approx.shape[1]
        if lx < 2:
            break
        if lx % 2 == 1:
            approx = np.concatenate([approx, approx[:, -1:]], axis=1)
        a_next = (approx[:, 0::2] + approx[:, 1::2]) * inv_sqrt2
        d_next = (approx[:, 1::2] - approx[:, 0::2]) * inv_sqrt2
        details.append(d_next)
        approx = a_next
    return np.concatenate([approx] + details[::-1], axis=1)


def _wc_wave_features(spikes: np.ndarray, scales: int = 4, min_inputs: int = 10, max_inputs: float = 0.75) -> np.ndarray:
    from scipy.stats import kstest

    cc = _wc_haar_wavedec(spikes, scales=scales)
    n_spk, ls = cc.shape
    max_in = max(1, min(int(np.ceil(max_inputs * ls)) if max_inputs < 1.0 else int(max_inputs), ls))
    min_in = max(1, min(int(min_inputs), max_in))
    ks = np.zeros(ls, dtype=np.float64)
    for i in range(ls):
        col = cc[:, i]
        sd = float(np.std(col, ddof=1)) if n_spk > 1 else 0.0
        if sd <= 1e-12:
            continue
        mu = float(np.mean(col))
        aux = col[(col > mu - 3.0 * sd) & (col < mu + 3.0 * sd)]
        if len(aux) > 10:
            aux_sd = float(np.std(aux, ddof=1))
            if aux_sd > 1e-12:
                ks[i] = float(kstest((aux - float(np.mean(aux))) / aux_sd, "norm").statistic)
    ind = np.argsort(ks, kind="mergesort")
    A = ks[ind[ls - max_in :]]
    ncoeff = len(A)
    maxA = float(np.max(A)) if ncoeff > 0 else 0.0
    nd = 10
    inputs = min_in
    if maxA > 0.0 and ncoeff > nd:
        d = (A[nd - 1 :] - A[: ncoeff - nd + 1]) / maxA * (ncoeff / float(nd))
        all_above1 = np.flatnonzero(d >= 1.0)
        if len(all_above1) >= 2:
            aux2 = np.diff(all_above1).astype(np.float64)
            if len(aux2) >= 3:
                smooth = np.convolve(aux2, np.ones(3) / 3.0, mode="same")
                smooth[0], smooth[-1] = aux2[0], aux2[-1]
            else:
                smooth = aux2
            hit = np.flatnonzero(smooth[1:] == 1.0) if len(smooth) > 1 else np.array([], dtype=np.int64)
            if len(hit) > 0:
                inputs = max_in - (int(all_above1[int(hit[0])]) + (nd // 2))
    inputs = max(min_in, min(int(inputs), max_in))
    selected_cols = ind[ls - 1 : ls - inputs - 1 : -1] if inputs < ls else ind[::-1]
    return np.ascontiguousarray(cc[:, selected_cols], dtype=np.float64)


def _wc_find_temp(
    tree: np.ndarray,
    clu: np.ndarray,
    min_clus: int = 20,
    c_ov: float = 0.7,
    elbow_min: float = 0.4,
    mintemp: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    tree_2d = np.atleast_2d(np.asarray(tree, dtype=np.float64))
    clu_2d = np.atleast_2d(np.asarray(clu, dtype=np.int64))
    if tree_2d.shape[0] < 2 or tree_2d.shape[1] < 5 or clu_2d.shape[0] < 2 or clu_2d.shape[1] < 3:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    clu_mat = clu_2d[:-1, 2:] + 1
    y = tree_2d[:, 4]
    maxdiff = np.maximum(np.max(np.diff(tree_2d[:, 5:], axis=0), axis=1), 0.0) if tree_2d.shape[1] > 5 else np.zeros(tree_2d.shape[0] - 1)
    denom = np.where(y[:-1] > 0.0, y[:-1], np.nan)
    prop = (y[1:] + maxdiff) / denom
    below = np.flatnonzero(prop < float(elbow_min))
    aux: int | None = int(below[0]) + 1 if len(below) > 0 else None
    if aux is not None and float(mintemp) == 0.0 and aux == 1:
        below2 = np.flatnonzero(prop[1:] < float(elbow_min))
        aux = int(below2[0]) + 2 if len(below2) > 0 else None
    tree_sub = tree_2d[:-1, 4:]
    n_t, n_c = tree_sub.shape
    clus = (tree_sub >= float(min_clus)) & np.vstack([np.ones((1, n_c), dtype=bool), np.diff(tree_sub, axis=0) > float(min_clus)])
    for ii in range(n_t):
        hit = np.flatnonzero(clus[ii])
        if len(hit) > 0:
            clus[ii, : int(hit[-1]) + 1] = True
    if aux is not None and aux < n_t:
        clus[aux:, :] = False
    for ti in range(n_t - 1, -1, -1):
        for ci in np.flatnonzero(clus[ti]):
            cl = clu_mat[ti] == (int(ci) + 1)
            n_cl = int(np.sum(cl))
            if n_cl == 0:
                continue
            for tj in range(ti - 1, -1, -1):
                for j in np.flatnonzero(clus[tj]):
                    totest = clu_mat[tj] == (int(j) + 1)
                    n_test = int(np.sum(totest))
                    if n_test > 0 and (float(np.sum(cl & totest)) / float(min(n_cl, n_test))) >= float(c_ov):
                        clus[tj, int(j)] = False
    temps, clust_nums = [], []
    for ci in range(n_c):
        for ti in range(n_t):
            if clus[ti, ci]:
                temps.append(ti)
                clust_nums.append(ci + 1)
    return np.asarray(temps, dtype=np.int64), np.asarray(clust_nums, dtype=np.int64)


def _wc_force_membership(
    f_in: np.ndarray,
    class_in: np.ndarray,
    f_out: np.ndarray,
    template_type: str = "center",
    template_sdnum: float = 3.0,
) -> np.ndarray:
    n_out = int(f_out.shape[0])
    if n_out == 0 or len(class_in) == 0:
        return np.zeros(n_out, dtype=np.int32)
    classes = np.sort(np.unique(class_in[class_in > 0]))
    if len(classes) == 0:
        return np.zeros(n_out, dtype=np.int32)
    sdnum = float(template_sdnum)
    out = np.zeros(n_out, dtype=np.int32)

    if template_type == "center":
        centers = np.zeros((len(classes), f_in.shape[1]), dtype=np.float64)
        maxdist = np.zeros(len(classes), dtype=np.float64)
        for idx, c in enumerate(classes):
            fi = f_in[class_in == c]
            centers[idx] = np.mean(fi, axis=0)
            maxdist[idx] = float(np.sqrt(np.sum(np.var(fi, axis=0, ddof=0))))
        radius = sdnum * maxdist
        for s in range(0, n_out, 25000):
            e = min(s + 25000, n_out)
            dists = np.sqrt(np.sum((f_out[s:e, None, :] - centers[None, :, :]) ** 2, axis=2))
            masked = np.where(dists < radius[None, :], dists, np.inf)
            best_idx = np.argmin(masked, axis=1)
            valid = np.isfinite(masked[np.arange(e - s), best_idx])
            out[s:e] = np.where(valid, classes[best_idx], 0).astype(np.int32)
        return out

    if template_type == "nn":
        from scipy.spatial import cKDTree

        r_max = sdnum * float(np.sqrt(np.sum(np.var(f_in, axis=0, ddof=0))))
        k_req = max(1, min(10, len(class_in)))
        tree = cKDTree(f_in)
        for s in range(0, n_out, 25000):
            e = min(s + 25000, n_out)
            dists, inds = tree.query(f_out[s:e], k=k_req, distance_upper_bound=r_max)
            if k_req == 1:
                dists, inds = dists[:, None], inds[:, None]
            for i in range(e - s):
                vm = (inds[i] < len(class_in)) & np.isfinite(dists[i])
                if np.any(vm):
                    vals, cnts = np.unique(class_in[inds[i, vm]], return_counts=True)
                    out[s + i] = int(vals[int(np.argmax(cnts))])
        return out

    if template_type in ("mahal", "ml"):
        scores = np.full((len(classes), n_out), np.inf if template_type == "mahal" else -np.inf, dtype=np.float64)
        maxdist = np.zeros(len(classes), dtype=np.float64)
        dim = f_in.shape[1]
        for idx, c in enumerate(classes):
            fi = f_in[class_in == c]
            mu = np.mean(fi, axis=0)
            cov = (np.atleast_2d(np.cov(fi, rowvar=False)) if len(fi) > 1 else np.eye(dim)) + np.eye(dim) * 1e-6
            inv_cov = np.linalg.pinv(cov)
            sign, logdet = np.linalg.slogdet(cov)
            const = -0.5 * (logdet if sign > 0 else 0.0)
            if template_type == "mahal":
                d_in = np.maximum(np.sum(((fi - mu) @ inv_cov) * (fi - mu), axis=1), 0.0)
                maxdist[idx] = float(np.sqrt(np.mean(d_in)))
            for s in range(0, n_out, 25000):
                e = min(s + 25000, n_out)
                diff_o = f_out[s:e] - mu
                quad = np.maximum(np.sum((diff_o @ inv_cov) * diff_o, axis=1), 0.0)
                scores[idx, s:e] = quad if template_type == "mahal" else (const - 0.5 * quad)
        if template_type == "mahal":
            winner = np.argmin(scores, axis=0)
            valid = np.sqrt(scores[winner, np.arange(n_out)]) < (sdnum * maxdist[winner])
            return np.where(valid, classes[winner], 0).astype(np.int32)
        return classes[np.argmax(scores, axis=0)].astype(np.int32)

    raise ValueError(f"Unsupported --wc-template-type: {template_type!r}")


def run_waveclus3_spc_clustering(
    feat_active: np.ndarray,
    t_waveforms_4ch: np.ndarray | None = None,
    block_active_inds: np.ndarray | None = None,
    feat_slice: tuple[int, int] | None = None,
    wire_weights: np.ndarray | None = None,
    wc_features: str = "wav",
    wc_max_spk: int = 15000,
    wc_min_clus: int = 20,
    wc_template_type: str = "center",
    random_seed: int = 42,
    executable: str | Path | None = None,
) -> np.ndarray:
    """Zero-MATLAB official Wave_clus 3.0 SPC (`cluster_64.exe` + Haar DWT/KS + `find_temp` + `force_membership`)."""
    n_spk = feat_active.shape[0]
    if n_spk == 0:
        return np.zeros(0, dtype=np.int32)
    if n_spk < max(10, int(wc_min_clus)):
        return np.ones(n_spk, dtype=np.int32)

    exe_path = Path(executable) if executable is not None else _find_waveclus_spc_executable()
    if exe_path is None or not exe_path.is_file():
        raise FileNotFoundError(
            f"Wave_clus 3.0 SPC binary (`{_expected_waveclus_spc_binary_name()}`) not found. "
            "Ensure `third_party/wave_clus/SPC/` exists or run `python scripts/install_phy_plugins.py`."
        )

    use_wav = wc_features == "wav" and t_waveforms_4ch is not None and block_active_inds is not None
    if use_wav:
        n_pts = t_waveforms_4ch.shape[1]
        t0, t1 = (0, n_pts) if feat_slice is None else (max(0, int(feat_slice[0])), min(n_pts, int(feat_slice[1])))
        if t1 <= t0:
            t0, t1 = 0, n_pts
        wfs_blk = np.asarray(t_waveforms_4ch[block_active_inds, t0:t1, :], dtype=np.float64)
        if wire_weights is not None:
            wfs_blk = wfs_blk * np.asarray(wire_weights, dtype=np.float64)[None, None, :]
        # Concatenate wires in time: (N, T, 4) -> (N, 4*T) matching Wave_clus 3.0 polytrode layout
        wf_flat = np.transpose(wfs_blk, (0, 2, 1)).reshape(n_spk, -1)
        inspk = _wc_wave_features(wf_flat, scales=4, min_inputs=10, max_inputs=0.75)
        force_space = wf_flat
    else:
        inspk = np.nan_to_num(np.asarray(feat_active, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        force_space = inspk

    stds = np.std(inspk, axis=0)
    keep = stds > 1e-9
    if not np.any(keep):
        return np.ones(n_spk, dtype=np.int32)
    inspk = np.ascontiguousarray(inspk[:, keep], dtype=np.float64)

    max_spk_eff = max(int(wc_min_clus) + 1, int(wc_max_spk))
    n_aux = min(n_spk, max_spk_eff)
    rng = np.random.default_rng(int(random_seed) if int(random_seed) > 0 else None)
    ipermut = rng.permutation(n_spk)[:n_aux]
    inspk_aux = inspk[ipermut]
    knn_eff = max(2, min(11, n_aux - 1))

    with tempfile.TemporaryDirectory(prefix="ms5_wc_") as tmpdir:
        tmp_path = Path(tmpdir)
        data_file = tmp_path / "data_spc.txt"
        out_base = "spc_out"
        run_file = tmp_path / f"{out_base}.run"
        np.savetxt(data_file, inspk_aux, fmt="%.8g")
        run_lines = [
            f"NumberOfPoints: {n_aux}",
            f"DataFile: {data_file.name}",
            f"OutFile: {out_base}",
            f"Dimensions: {inspk_aux.shape[1]}",
            "MinTemp: 0",
            "MaxTemp: 0.251",
            "TempStep: 0.01",
            "SWCycles: 100",
            f"KNearestNeighbours: {knn_eff}",
            "MSTree|",
            "DirectedGrowth|",
            "SaveSuscept|",
            "WriteLables|",
            "WriteCorFile~",
        ]
        if int(random_seed) != 0:
            run_lines.append(f"ForceRandomSeed: {int(random_seed)}")
        run_file.write_text("\n".join(run_lines) + "\n", encoding="ascii")

        popen_kwargs: dict[str, Any] = {
            "cwd": tmpdir, "stdin": subprocess.DEVNULL, "capture_output": True, "text": True, "timeout": 600,
        }
        if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW"):
            popen_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        proc = subprocess.run([str(exe_path), run_file.name], **popen_kwargs)
        lab_path = tmp_path / f"{out_base}.dg_01.lab"
        tree_path = tmp_path / f"{out_base}.dg_01"
        if proc.returncode != 0 or not lab_path.is_file() or not tree_path.is_file():
            err_tail = (proc.stderr or proc.stdout or "").strip()[-400:]
            raise RuntimeError(f"Wave_clus SPC failed (rc={proc.returncode}): {err_tail}")
        clu = np.loadtxt(lab_path, dtype=np.float64).astype(np.int64)
        tree = np.loadtxt(tree_path, dtype=np.float64)

    temps, clust_nums = _wc_find_temp(tree=tree, clu=clu, min_clus=int(wc_min_clus))
    if len(clust_nums) == 0:
        return np.zeros(n_spk, dtype=np.int32)

    clu_2d = np.atleast_2d(clu)
    classes = np.zeros(n_spk, dtype=np.int32)
    for c_idx, (ti, cnum) in enumerate(zip(temps, clust_nums), start=1):
        mask_aux = (clu_2d[int(ti), 2 : 2 + n_aux] + 1) == int(cnum)
        classes[ipermut[mask_aux]] = c_idx
    classes = _remap_positive_contiguous(classes)

    if np.any(classes == 0) and np.any(classes > 0):
        in_mask = classes > 0
        out_mask = ~in_mask
        classes[out_mask] = _wc_force_membership(
            f_in=force_space[in_mask],
            class_in=classes[in_mask],
            f_out=force_space[out_mask],
            template_type=wc_template_type,
        )
    return _remap_positive_contiguous(classes)


def run_clustering_backend(
    cluster_engine: str,
    feat_active: np.ndarray,
    npca_per_subdivision: int,
    max_cluster_samples: int = 300000,
    max_threads: int | None = None,
    large_cluster_classifier: str = "knn",
    t_waveforms_4ch: np.ndarray | None = None,
    block_active_inds: np.ndarray | None = None,
    wire_scales: np.ndarray | None = None,
    wire_weights: np.ndarray | None = None,
    feat_slice: tuple[int, int] | None = None,
    npca_joint: int = 12,
    classifier_max_snippets: int = 200,
    random_seed: int = 42,
    engine_kwargs: dict[str, Any] | None = None,
) -> np.ndarray:
    """Dispatch clustering to one of 4 zero-MATLAB official backends (`isosplit6`, `klustakwik`, `hdbscan`, `waveclus3_spc`)."""
    kw = engine_kwargs or {}
    if cluster_engine == "isosplit6":
        return run_official_ms5_clustering(
            feat_active=feat_active,
            npca_per_subdivision=npca_per_subdivision,
            max_isosplit_samples=max_cluster_samples,
            max_threads=max_threads,
            large_cluster_classifier=large_cluster_classifier,
            t_waveforms_4ch=t_waveforms_4ch,
            block_active_inds=block_active_inds,
            wire_scales=wire_scales,
            npca_joint=npca_joint,
            classifier_max_snippets=classifier_max_snippets,
        )
    if cluster_engine == "klustakwik":
        return run_klustakwik_clustering(
            feat_active=feat_active,
            min_clusters=int(kw.get("kk_min_clusters", 2)),
            max_clusters=int(kw.get("kk_max_clusters", 16)),
            penalty_k_log_n=float(kw.get("kk_penalty_k_log_n", 1.0)),
            max_samples=min(max_cluster_samples, 100000),
            random_seed=random_seed,
        )
    if cluster_engine == "hdbscan":
        return run_hdbscan_clustering(
            feat_active=feat_active,
            min_cluster_size=int(kw.get("hdbscan_min_cluster_size", 30)),
            min_samples=kw.get("hdbscan_min_samples", None),
            max_samples=min(max_cluster_samples, 50000),
        )
    if cluster_engine == "waveclus3_spc":
        return run_waveclus3_spc_clustering(
            feat_active=feat_active,
            t_waveforms_4ch=t_waveforms_4ch,
            block_active_inds=block_active_inds,
            feat_slice=feat_slice,
            wire_weights=wire_weights,
            wc_features=str(kw.get("wc_features", "wav")),
            wc_max_spk=int(kw.get("wc_max_spk", 15000)),
            wc_min_clus=int(kw.get("wc_min_clus", 20)),
            wc_template_type=str(kw.get("wc_template_type", "center")),
            random_seed=random_seed,
        )
    raise ValueError(f"Unsupported --cluster-engine: {cluster_engine!r}")


def partition_time_blocks(
    timestamps: np.ndarray,
    block_samples: int,
) -> list[tuple[int, int]]:
    """Partition chronological recording span into MS5 Scheme-3 time blocks (merging trailing short block)."""
    if len(timestamps) == 0 or block_samples <= 0:
        return [(0, int(np.max(timestamps)) + 1)] if len(timestamps) > 0 else []
    t_min = int(np.min(timestamps))
    t_max = int(np.max(timestamps)) + 1
    span = t_max - t_min
    if span < int(1.5 * block_samples):
        return [(t_min, t_max)]

    blocks: list[tuple[int, int]] = []
    start = t_min
    while start < t_max:
        end = min(start + block_samples, t_max)
        # Official MS5 Scheme 2/3 rule: merge trailing < 0.5*block into current block
        if end < t_max and (t_max - end) < (block_samples // 2):
            end = t_max
        blocks.append((start, end))
        start = end
    return blocks


def _cluster_snippet_block_scheme1(
    t_waveforms_4ch: np.ndarray,
    t_timestamps: np.ndarray,
    block_active_inds: np.ndarray,
    wire_scales: np.ndarray | None,
    npca_joint: int,
    npca_per_subdivision: int,
    max_cluster_samples: int,
    max_threads: int | None,
    run_stage2: bool,
    max_template_shift: int,
    edge_pad_mode: str,
    detect_sign: int,
    target_sample: int,
    clock_ratio: float,
    large_cluster_classifier: str = "knn",
    classifier_max_snippets: int = 200,
    feat_slice: tuple[int, int] | None = None,
    wire_weights: np.ndarray | None = None,
    cluster_engine: str = "isosplit6",
    random_seed: int = 42,
    engine_kwargs: dict[str, Any] | None = None,
) -> np.ndarray:
    """Run official MS5 Scheme 1 Pass 1 -> Template Alignment -> Pass 2 -> Peak Offset on `block_active_inds`."""
    n_blk = len(block_active_inds)
    if n_blk == 0:
        return np.zeros(0, dtype=np.int32)
    if n_blk < 2:
        return np.ones(n_blk, dtype=np.int32)

    feat_p1 = compute_pca_features_normalized(
        t_waveforms_4ch=t_waveforms_4ch,
        wire_scales=wire_scales,
        npca=npca_joint,
        active_inds=block_active_inds,
        feat_slice=feat_slice,
        wire_weights=wire_weights,
    )
    lbl_p1 = run_clustering_backend(
        cluster_engine=cluster_engine,
        feat_active=feat_p1,
        npca_per_subdivision=npca_per_subdivision,
        max_cluster_samples=max_cluster_samples,
        max_threads=max_threads,
        large_cluster_classifier=large_cluster_classifier,
        t_waveforms_4ch=t_waveforms_4ch,
        block_active_inds=block_active_inds,
        wire_scales=wire_scales,
        wire_weights=wire_weights,
        feat_slice=feat_slice,
        npca_joint=npca_joint,
        classifier_max_snippets=classifier_max_snippets,
        random_seed=random_seed,
        engine_kwargs=engine_kwargs,
    )
    del feat_p1
    k_pass1 = int(np.max(lbl_p1)) if len(lbl_p1) > 0 else 0
    lbl_final = lbl_p1
    k_pass2 = k_pass1

    if k_pass1 >= 1 and run_stage2:
        wf_blk = np.asarray(t_waveforms_4ch[block_active_inds], dtype=np.float32)
        templates_p1 = compute_templates_memory_safe(wf_blk, lbl_p1)
        try:
            offsets_p1 = clamp_offsets(align_templates(templates_p1), max_shift=max_template_shift)
        except (OverflowError, FloatingPointError, ValueError):
            offsets_p1 = np.zeros(len(templates_p1), dtype=np.int32)
        del templates_p1

        if np.any(offsets_p1 != 0):
            wf_blk = shift_snippets_boundary_safe(
                wf_blk,
                offsets=offsets_p1,
                labels=lbl_p1,
                edge_pad_mode=edge_pad_mode,
                max_taper_span=float(max_template_shift),
            )
            t_waveforms_4ch[block_active_inds] = wf_blk
            if hasattr(t_waveforms_4ch, "flush"):
                t_waveforms_4ch.flush()

            off_clk = np.round(offsets_p1 * clock_ratio).astype(np.int64) if clock_ratio != 1.0 else offsets_p1
            pos_blk = lbl_p1 > 0
            if np.any(pos_blk):
                t_timestamps[block_active_inds[pos_blk]] = offset_times(
                    t_timestamps[block_active_inds[pos_blk]], -off_clk, lbl_p1[pos_blk]
                )

            feat_p2 = compute_pca_features_normalized(
                t_waveforms_4ch=t_waveforms_4ch,
                wire_scales=wire_scales,
                npca=npca_joint,
                active_inds=block_active_inds,
                feat_slice=feat_slice,
                wire_weights=wire_weights,
            )
            lbl_final = run_clustering_backend(
                cluster_engine=cluster_engine,
                feat_active=feat_p2,
                npca_per_subdivision=npca_per_subdivision,
                max_cluster_samples=max_cluster_samples,
                max_threads=max_threads,
                large_cluster_classifier=large_cluster_classifier,
                t_waveforms_4ch=t_waveforms_4ch,
                block_active_inds=block_active_inds,
                wire_scales=wire_scales,
                wire_weights=wire_weights,
                feat_slice=feat_slice,
                npca_joint=npca_joint,
                classifier_max_snippets=classifier_max_snippets,
                random_seed=random_seed,
                engine_kwargs=engine_kwargs,
            )
            del feat_p2
            k_pass2 = int(np.max(lbl_final)) if len(lbl_final) > 0 else 0
        del wf_blk

        if k_pass2 >= 1:
            wf_blk2 = np.asarray(t_waveforms_4ch[block_active_inds], dtype=np.float32)
            templates_p2 = compute_templates_memory_safe(wf_blk2, lbl_final)
            offsets_to_peak = clamp_offsets(
                determine_offsets_to_peak(templates_p2, detect_sign=detect_sign, T1=target_sample),
                max_shift=max_template_shift,
            )
            del templates_p2
            if np.any(offsets_to_peak != 0):
                wf_blk2 = shift_snippets_boundary_safe(
                    wf_blk2,
                    offsets=-offsets_to_peak,
                    labels=lbl_final,
                    edge_pad_mode=edge_pad_mode,
                    max_taper_span=float(max_template_shift),
                )
                t_waveforms_4ch[block_active_inds] = wf_blk2
                if hasattr(t_waveforms_4ch, "flush"):
                    t_waveforms_4ch.flush()

                otp_clk = (
                    np.round(offsets_to_peak * clock_ratio).astype(np.int64)
                    if clock_ratio != 1.0
                    else offsets_to_peak
                )
                pos_blk2 = lbl_final > 0
                if np.any(pos_blk2):
                    t_timestamps[block_active_inds[pos_blk2]] = offset_times(
                        t_timestamps[block_active_inds[pos_blk2]], otp_clk, lbl_final[pos_blk2]
                    )
            del wf_blk2

    return lbl_final


def run_official_ms5_scheme3_blocks(
    t_waveforms_4ch: np.ndarray,
    t_timestamps: np.ndarray,
    active_inds: np.ndarray | None,
    wire_scales: np.ndarray | None,
    npca_joint: int,
    npca_per_subdivision: int,
    max_cluster_samples: int,
    max_threads: int | None,
    run_stage2: bool,
    max_template_shift: int,
    edge_pad_mode: str,
    detect_sign: int,
    target_sample: int,
    clock_ratio: float,
    block_duration_sec: float,
    eff_fs: float,
    classifier_max_snippets: int = 200,
    large_cluster_classifier: str = "knn",
    scheme3_memory_blocks: int = 1,
    feat_slice: tuple[int, int] | None = None,
    wire_weights: np.ndarray | None = None,
    cluster_engine: str = "isosplit6",
    random_seed: int = 42,
    engine_kwargs: dict[str, Any] | None = None,
) -> np.ndarray:
    """Cluster snippets across time blocks using official MS5 Scheme 3 (`SnippetClassifier` + mutual >50% tracking)."""
    if scheme3_memory_blocks < 0:
        raise ValueError(f"--scheme3-memory-blocks must be >= 0, got {scheme3_memory_blocks}.")
    n_spk = t_waveforms_4ch.shape[0]
    all_active = np.arange(n_spk, dtype=np.int64) if active_inds is None else np.asarray(active_inds, dtype=np.int64)
    if len(all_active) == 0:
        return np.zeros(n_spk, dtype=np.int32)

    block_samples = int(round(block_duration_sec * eff_fs)) if (block_duration_sec and block_duration_sec > 0) else 0
    blocks = partition_time_blocks(t_timestamps[all_active], block_samples=block_samples)

    if len(blocks) <= 1:
        lbl_active = _cluster_snippet_block_scheme1(
            t_waveforms_4ch=t_waveforms_4ch,
            t_timestamps=t_timestamps,
            block_active_inds=all_active,
            wire_scales=wire_scales,
            npca_joint=npca_joint,
            npca_per_subdivision=npca_per_subdivision,
            max_cluster_samples=max_cluster_samples,
            max_threads=max_threads,
            run_stage2=run_stage2,
            max_template_shift=max_template_shift,
            edge_pad_mode=edge_pad_mode,
            detect_sign=detect_sign,
            target_sample=target_sample,
            clock_ratio=clock_ratio,
            large_cluster_classifier=large_cluster_classifier,
            classifier_max_snippets=classifier_max_snippets,
            feat_slice=feat_slice,
            wire_weights=wire_weights,
            cluster_engine=cluster_engine,
            random_seed=random_seed,
            engine_kwargs=engine_kwargs,
        )
        out_labels = np.zeros(n_spk, dtype=np.int32)
        out_labels[all_active] = lbl_active
        return out_labels

    mem_desc = "unlimited" if scheme3_memory_blocks == 0 else f"{scheme3_memory_blocks} block(s)"
    logger.info(
        f"    MS5 Scheme 3 Drift Tracking ({cluster_engine}): {len(blocks)} blocks (~{block_duration_sec / 60:.0f} min/block, "
        f"max {classifier_max_snippets} proto/unit, memory={mem_desc}, large_clf={large_cluster_classifier})..."
    )
    out_labels = np.zeros(n_spk, dtype=np.int32)
    if wire_weights is not None:
        inv_scale = np.asarray(wire_weights, dtype=np.float32)[None, None, :]
    elif wire_scales is not None:
        inv_scale = (1.0 / wire_scales.astype(np.float32))[None, None, :]
    else:
        inv_scale = None
    t0_sl, t1_sl = (
        (0, t_waveforms_4ch.shape[1])
        if feat_slice is None
        else (max(0, int(feat_slice[0])), min(t_waveforms_4ch.shape[1], int(feat_slice[1])))
    )
    if t1_sl <= t0_sl:
        t0_sl, t1_sl = 0, t_waveforms_4ch.shape[1]

    ts_active = t_timestamps[all_active]
    last_label_used = 0
    unit_prototypes: dict[int, np.ndarray] = {}
    unit_last_seen_step: dict[int, int] = {}
    active_block_step = 0

    for b_idx, (t_s, t_e) in enumerate(blocks):
        in_blk = (ts_active >= t_s) & (ts_active < t_e)
        blk_active_inds = all_active[in_blk]
        if len(blk_active_inds) == 0:
            continue

        lbl_blk = _cluster_snippet_block_scheme1(
            t_waveforms_4ch=t_waveforms_4ch,
            t_timestamps=t_timestamps,
            block_active_inds=blk_active_inds,
            wire_scales=wire_scales,
            npca_joint=npca_joint,
            npca_per_subdivision=npca_per_subdivision,
            max_cluster_samples=max_cluster_samples,
            max_threads=max_threads,
            run_stage2=run_stage2,
            max_template_shift=max_template_shift,
            edge_pad_mode=edge_pad_mode,
            detect_sign=detect_sign,
            target_sample=target_sample,
            clock_ratio=clock_ratio,
            large_cluster_classifier=large_cluster_classifier,
            classifier_max_snippets=classifier_max_snippets,
            feat_slice=feat_slice,
            wire_weights=wire_weights,
            cluster_engine=cluster_engine,
            random_seed=random_seed,
            engine_kwargs=engine_kwargs,
        )

        if scheme3_memory_blocks > 0:
            expired_ids = [
                k for k, last_step in unit_last_seen_step.items()
                if (active_block_step - last_step) > scheme3_memory_blocks
            ]
            for k in expired_ids:
                unit_prototypes.pop(k, None)
                unit_last_seen_step.pop(k, None)

        ref_classifier = _build_official_ms5_snippet_classifier(unit_prototypes, npca=npca_joint)
        k_blk_ids = sorted([int(k) for k in np.unique(lbl_blk) if k > 0])
        if ref_classifier is not None and len(k_blk_ids) >= 1:
            labels_ref = np.zeros(len(blk_active_inds), dtype=np.int32)
            for c_s in range(0, len(blk_active_inds), 50000):
                c_e = min(c_s + 50000, len(blk_active_inds))
                wf_c = np.asarray(t_waveforms_4ch[blk_active_inds[c_s:c_e], t0_sl:t1_sl, :], dtype=np.float32)
                if inv_scale is not None:
                    wf_c = wf_c * inv_scale
                ref_c, _ = ref_classifier.classify_snippets(wf_c)
                if ref_c is not None:
                    labels_ref[c_s:c_e] = ref_c.astype(np.int32)

            mapping = get_labels_to_reference_labels_mapping(
                lbl_blk, labels_ref, label_offset=last_label_used
            )
            mapped_blk = np.zeros_like(lbl_blk)
            for k1, k2 in mapping.items():
                mapped_blk[lbl_blk == k1] = k2
            if mapping:
                last_label_used = max(last_label_used, max(int(v) for v in mapping.values()))
            lbl_blk = mapped_blk
        else:
            mapped_blk = np.where(lbl_blk > 0, lbl_blk + last_label_used, 0).astype(np.int32)
            if len(k_blk_ids) > 0:
                last_label_used += max(k_blk_ids)
            lbl_blk = mapped_blk

        k_mapped_ids = sorted([int(k) for k in np.unique(lbl_blk) if k > 0])
        for k in k_mapped_ids:
            k_inds = blk_active_inds[lbl_blk == k]
            if len(k_inds) == 0:
                continue
            wf_k = _extract_unit_prototypes(
                t_waveforms_4ch=t_waveforms_4ch,
                unit_inds=k_inds,
                inv_scale=inv_scale,
                max_snippets=classifier_max_snippets,
                feat_slice=feat_slice,
            )
            if wf_k.shape[0] > 0:
                unit_prototypes[k] = wf_k
                unit_last_seen_step[k] = active_block_step

        out_labels[blk_active_inds] = lbl_blk
        active_block_step += 1
        logger.info(
            f"      Block {b_idx + 1}/{len(blocks)}: {len(blk_active_inds):,} spikes -> {len(k_blk_ids)} unit(s) "
            f"(running global IDs: 1..{last_label_used}, tracked memory: {len(unit_prototypes)})."
        )

    # Compact surviving positive labels to contiguous 1..K
    pos_vals = sorted([int(v) for v in np.unique(out_labels) if v > 0])
    if pos_vals:
        compact_lut = np.zeros(int(np.max(out_labels)) + 1, dtype=np.int32)
        for idx, val in enumerate(pos_vals, start=1):
            compact_lut[val] = idx
        pos_mask = out_labels > 0
        out_labels[pos_mask] = compact_lut[out_labels[pos_mask]]
    return out_labels


def compute_templates_memory_safe(
    snippets: np.ndarray,
    labels: np.ndarray,
    max_per_cluster: int = 10000,
) -> np.ndarray:
    """Compute per-cluster median templates via official `mountainsort5.schemes.sorting_scheme1.compute_templates`."""
    n_spk, n_pts, n_wires = snippets.shape
    if n_spk == 0 or len(labels) == 0:
        return np.zeros((0, n_pts, n_wires), dtype=np.float32)

    k_max = int(np.max(labels))
    if k_max <= 0:
        return np.zeros((0, n_pts, n_wires), dtype=np.float32)

    pos_mask = labels > 0
    if int(np.sum(pos_mask)) <= 100000:
        pos_labels = labels[pos_mask]
        pos_wf = np.asarray(snippets[np.flatnonzero(pos_mask)], dtype=np.float32)
        return compute_templates(snippets=pos_wf, labels=pos_labels)

    templates = np.zeros((k_max, n_pts, n_wires), dtype=np.float32)
    for k in range(1, k_max + 1):
        inds_k = np.flatnonzero(labels == k)
        if len(inds_k) == 0:
            continue
        if len(inds_k) > max_per_cluster:
            step = max(1, len(inds_k) // max_per_cluster)
            inds_k = inds_k[::step][:max_per_cluster]
        wf_k = np.asarray(snippets[inds_k], dtype=np.float32)
        templates[k - 1] = compute_templates(snippets=wf_k, labels=np.ones(len(wf_k), dtype=np.int32))[0]
    return templates


# =============================================================================
# Official SpikeInterface SortingAnalyzer & Phy Export / Verification
# =============================================================================
def _read_sorted_tetrode_subset_waveforms(
    rs_tetrode_ids: np.ndarray,
    rs_local_indices: np.ndarray,
    temp_buffer_dir: Path,
    n_pts: int,
    n_wires: int,
) -> np.ndarray:
    """Gather sparse 4-wire aligned waveforms for `SortingAnalyzer.extensions['waveforms']` in low RAM."""
    n_rs = len(rs_tetrode_ids)
    wf_out = np.empty((n_rs, n_pts, n_wires), dtype=np.float32)
    for t_idx in np.unique(rs_tetrode_ids):
        wf_path = temp_buffer_dir / f"tetrode_{int(t_idx):02d}_wf.npy"
        if not wf_path.exists():
            continue
        wf_mem = np.load(wf_path, mmap_mode="r")
        try:
            pos_mask = rs_tetrode_ids == t_idx
            rs_positions = np.flatnonzero(pos_mask)
            local_rows = rs_local_indices[pos_mask]
            for c_s in range(0, len(rs_positions), 50000):
                c_e = min(c_s + 50000, len(rs_positions))
                wf_out[rs_positions[c_s:c_e]] = wf_mem[local_rows[c_s:c_e]]
        finally:
            close_mmap_safely(wf_mem)
            del wf_mem
    return wf_out


def build_official_sorting_analyzer(
    spike_times: np.ndarray,
    phy_spike_clusters: np.ndarray,
    sorted_tetrode_ids: np.ndarray,
    sorted_local_indices: np.ndarray,
    unit_records: list[dict[str, Any]],
    temp_buffer_dir: Path,
    n_channels: int,
    n_pts: int,
    effective_pre_thr: int,
    sampling_rate: float,
    n_total_samples: int,
    probegroup: pi.ProbeGroup,
    channel_shanks: np.ndarray,
    sa_max_waveforms_per_unit: int,
    random_seed: int,
    staging_dir: Path,
    channel_noise_levels_uv: np.ndarray | None = None,
    spike_amplitudes_signed_uv: np.ndarray | None = None,
    save_outputs: bool = True,
) -> sc.SortingAnalyzer:
    """Build official recordingless sparse SortingAnalyzer with full Bombcell/IBL/Allen extensions."""
    from spikeinterface.metrics.template.template_metrics import get_single_channel_template_metric_names

    n_units = len(unit_records)
    try:
        sorting = sc.NumpySorting.from_samples_and_labels(
            [spike_times],
            [phy_spike_clusters],
            sampling_frequency=float(sampling_rate),
        )
    except TypeError:
        from spikeinterface.core.base import minimum_spike_dtype

        unit_ids_arr = np.unique(phy_spike_clusters)
        unit_index = np.searchsorted(unit_ids_arr, phy_spike_clusters).astype(np.int64)
        spikes_vec = np.zeros(len(spike_times), dtype=minimum_spike_dtype)
        spikes_vec["sample_index"] = spike_times
        spikes_vec["unit_index"] = unit_index
        spikes_vec["segment_index"] = 0
        spikes_vec = spikes_vec[np.argsort(spike_times, kind="mergesort")]
        sorting = sc.NumpySorting(spikes_vec, float(sampling_rate), unit_ids_arr)
    sorting.set_property("tetrode", np.array([r["tetrode"] for r in unit_records], dtype=np.int32))
    sorting.set_property("snr", np.array([r["snr"] for r in unit_records], dtype=np.float32))
    sorting.set_property("p2p_uv", np.array([r["p2p_uv"] for r in unit_records], dtype=np.float32))
    sorting.set_property("auto_qc", np.array([r["auto_qc"] for r in unit_records], dtype=object))

    sparsity_mask = np.zeros((n_units, n_channels), dtype=bool)
    for r in unit_records:
        u_idx = int(r["phy_cid"])
        sparsity_mask[u_idx, r["phy_chans"]] = True
    sparsity = sc.ChannelSparsity(
        mask=sparsity_mask,
        unit_ids=sorting.unit_ids,
        channel_ids=np.arange(n_channels, dtype=np.int32),
    )

    sa = sc.SortingAnalyzer(
        sorting=sorting,
        recording=None,
        format="memory",
        sparsity=sparsity,
        rec_attributes={
            "sampling_frequency": float(sampling_rate),
            "channel_ids": np.arange(n_channels, dtype=np.int32),
            "num_channels": int(n_channels),
            "num_samples": [int(n_total_samples)],
            "dtype": "float32",
            "is_filtered": True,
            "probegroup": probegroup,
            "properties": {"group": channel_shanks},
        },
    )

    logger.info(
        f"  Computing official SortingAnalyzer extensions across {n_units} units "
        f"(up to {sa_max_waveforms_per_unit:,} waveforms/unit)..."
    )
    sa.compute("random_spikes", method="uniform", max_spikes_per_unit=sa_max_waveforms_per_unit, seed=random_seed)
    rs_inds = sa.get_extension("random_spikes").get_data()

    wf_sub_sparse = _read_sorted_tetrode_subset_waveforms(
        rs_tetrode_ids=sorted_tetrode_ids[rs_inds],
        rs_local_indices=sorted_local_indices[rs_inds],
        temp_buffer_dir=temp_buffer_dir,
        n_pts=n_pts,
        n_wires=4,
    )
    wf_ext = get_extension_class("waveforms")(sa)
    wf_ext.params = {
        "ms_before": float(effective_pre_thr) / float(sampling_rate) * 1000.0,
        "ms_after": float(n_pts - effective_pre_thr) / float(sampling_rate) * 1000.0,
        "dtype": "float32",
    }
    wf_ext.run_info = {"run_completed": True, "runtime_s": 0.0}
    wf_ext.data["waveforms"] = wf_sub_sparse
    sa.extensions["waveforms"] = wf_ext

    sa.compute("templates", operators=["average", "std", "median"])

    if channel_noise_levels_uv is not None and len(channel_noise_levels_uv) == n_channels:
        nl_ext = get_extension_class("noise_levels")(sa)
        nl_ext.params = {"return_in_uV": True, "random_slices_kwargs": {"seed": random_seed}}
        nl_ext.run_info = {"run_completed": True, "runtime_s": 0.0}
        nl_ext.data["noise_levels"] = np.asarray(channel_noise_levels_uv, dtype=np.float32)
        sa.extensions["noise_levels"] = nl_ext

    if spike_amplitudes_signed_uv is not None and len(spike_amplitudes_signed_uv) == len(spike_times):
        amp_ext = get_extension_class("spike_amplitudes")(sa)
        amp_ext.params = {}
        amp_ext.run_info = {"run_completed": True, "runtime_s": 0.0}
        amp_ext.data["amplitudes"] = np.asarray(spike_amplitudes_signed_uv, dtype=np.float32)
        sa.extensions["spike_amplitudes"] = amp_ext

    sa.compute("template_similarity")
    sim_ext = sa.get_extension("template_similarity")
    if sim_ext is not None and "template_similarity" in sim_ext.data:
        sim_mat = np.nan_to_num(sim_ext.data["template_similarity"], nan=0.0, posinf=1.0, neginf=0.0)
        np.fill_diagonal(sim_mat, 1.0)
        sim_ext.data["template_similarity"] = sim_mat

    pre_ms = float(effective_pre_thr) / float(sampling_rate) * 1000.0
    baseline_end_ms = max(0.05, min(0.5, pre_ms - 0.15))
    sa.compute(
        "template_metrics",
        metric_names=get_single_channel_template_metric_names(),
        include_multi_channel_metrics=False,
        upsampling_factor=10,
        metric_params={"waveform_baseline_flatness": {"baseline_window_ms": (0.0, baseline_end_ms)}},
    )
    sa.compute("unit_locations")
    sa.compute("correlograms")
    sa.compute("isi_histograms")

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
    if (float(n_total_samples) / float(sampling_rate)) >= 2.0:
        qm_names.append("sliding_rp_violation")
    sa.compute("quality_metrics", metric_names=qm_names)

    if save_outputs:
        save_official_sorting_analyzer(sa, staging_dir=staging_dir)
    return sa


def save_official_sorting_analyzer(sa: sc.SortingAnalyzer, staging_dir: Path) -> None:
    """Persist SortingAnalyzer, Sorting, quality_metrics CSV, and template_metrics CSV to `staging_dir`."""
    sa_dir = staging_dir / "spikeinterface_analyzer"
    so_dir = staging_dir / "spikeinterface_sorting"
    if sa_dir.exists():
        shutil.rmtree(sa_dir)
    if so_dir.exists():
        shutil.rmtree(so_dir)
    sa.save_as(format="binary_folder", folder=sa_dir)
    sa.sorting.save(folder=so_dir)
    sa.get_extension("quality_metrics").get_data().to_csv(staging_dir / "spikeinterface_quality_metrics.csv")
    sa.get_extension("template_metrics").get_data().to_csv(staging_dir / "spikeinterface_template_metrics.csv")


@contextlib.contextmanager
def _si_numpy1_argsort_compat():
    """Shim `np.argsort(..., stable=True)` for `spikeinterface>=0.105` running on `numpy<2.0`."""
    if int(np.__version__.split(".", 1)[0]) >= 2:
        yield
        return
    orig_argsort = np.argsort

    def _compat_argsort(a, axis=-1, kind=None, order=None, **kwargs):
        if "stable" in kwargs:
            stable = kwargs.pop("stable")
            if kind is None and stable is not None:
                kind = "mergesort" if stable else "quicksort"
        return orig_argsort(a, axis=axis, kind=kind, order=order, **kwargs)

    np.argsort = _compat_argsort
    try:
        yield
    finally:
        np.argsort = orig_argsort


def evaluate_official_auto_merge(
    sa: sc.SortingAnalyzer,
    unit_records: list[dict[str, Any]],
    auto_merge_mode: str = "suggest",
) -> tuple[list[dict[str, Any]], list[tuple[int, ...]]]:
    """Run official `spikeinterface.curation.compute_merge_unit_groups` on non-noise units (same-tetrode)."""
    if auto_merge_mode == "none":
        return [], []
    non_noise_ids = [int(r["phy_cid"]) for r in unit_records if int(r.get("local_label", 0)) != 0]
    if len(non_noise_ids) < 2:
        return [], []

    tetrode_map = {int(r["phy_cid"]): int(r["tetrode"]) for r in unit_records}
    n_spk_map = {int(r["phy_cid"]): int(r["n_spikes"]) for r in unit_records}
    with _si_numpy1_argsort_compat():
        sa_neural = sa.select_units(non_noise_ids)
        neural_ids = list(sa_neural.unit_ids)
        id_to_idx = {int(u): idx for idx, u in enumerate(neural_ids)}

        sim_mat = None
        sim_ext = sa_neural.get_extension("template_similarity")
        if sim_ext is not None:
            sim_mat = sim_ext.get_data()

        presets = (
            ("temporal_splits", "similarity_correlograms")
            if auto_merge_mode in ("suggest", "both")
            else (auto_merge_mode,)
        )

        suggestion_rows: list[dict[str, Any]] = []
        seen_pairs: set[tuple[int, int, str]] = set()
        adj: dict[int, set[int]] = {}

        for preset in presets:
            try:
                groups, outs = scur.compute_merge_unit_groups(
                    sa_neural,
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
            g_list = sorted(int(u) for u in grp)
            for i in range(len(g_list)):
                for j in range(i + 1, len(g_list)):
                    ua, ub = g_list[i], g_list[j]
                    if tetrode_map.get(ua) != tetrode_map.get(ub):
                        continue
                    key = (ua, ub, preset)
                    if key in seen_pairs:
                        continue
                    seen_pairs.add(key)
                    ia, ib = id_to_idx.get(ua), id_to_idx.get(ub)
                    cos_v = float(sim_mat[ia, ib]) if (sim_mat is not None and ia is not None and ib is not None) else float("nan")
                    td_v = float(tmpl_diff[ia, ib]) if (tmpl_diff is not None and ia is not None and ib is not None) else float("nan")
                    pd_v = float(pres_dist[ia, ib]) if (pres_dist is not None and ia is not None and ib is not None) else float("nan")
                    suggestion_rows.append(
                        {
                            "cluster_a": ua,
                            "cluster_b": ub,
                            "tetrode": tetrode_map[ua],
                            "preset": preset,
                            "cos_sim": round(cos_v, 4) if np.isfinite(cos_v) else float("nan"),
                            "template_diff": round(td_v, 4) if np.isfinite(td_v) else float("nan"),
                            "presence_dist_s": round(pd_v, 2) if np.isfinite(pd_v) else float("nan"),
                            "n_spikes_a": n_spk_map.get(ua, 0),
                            "n_spikes_b": n_spk_map.get(ub, 0),
                            "status": "suggested",
                        }
                    )
                    adj.setdefault(ua, set()).add(ub)
                    adj.setdefault(ub, set()).add(ua)

    # Connected components -> resolved merge groups (strictly same-tetrode)
    visited: set[int] = set()
    merge_groups: list[tuple[int, ...]] = []
    for node in sorted(adj.keys()):
        if node in visited:
            continue
        comp: list[int] = []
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
            merge_groups.append(tuple(sorted(comp)))

    return suggestion_rows, merge_groups


_BOMBCELL_TO_PHY_GROUP: dict[str, str] = {
    "good": "good",
    "non_soma_good": "good",
    "mua": "mua",
    "non_soma_mua": "mua",
    "noise": "noise",
    "non_soma": "mua",
}


def apply_official_qc_labels(
    sa: sc.SortingAnalyzer,
    unit_records: list[dict[str, Any]],
    curation_method: str = "bombcell",
    qc_preset: str = "allen",
    qc_max_isi: float = 0.5,
    qc_max_amp_cutoff: float = 0.1,
    qc_min_presence: float = 0.9,
    qc_min_snr: float = 2.5,
    curation_thresholds_file: str | None = None,
    unitrefine_noise_model: str | None = None,
    unitrefine_sua_mua_model: str | None = None,
    apply_auto_groups: bool = True,
) -> pd.DataFrame:
    """Label units via official `spikeinterface.curation` (`bombcell` / `threshold` / `unitrefine` / `none`)."""
    qm_df = sa.get_extension("quality_metrics").get_data().copy()
    raw_labels: dict[int, str] = {}

    if curation_method == "bombcell":
        if curation_thresholds_file:
            th = curation_thresholds_file
        else:
            th = scur.bombcell_get_default_thresholds()
            if "sliding_rp_violation" not in qm_df.columns or not qm_df["sliding_rp_violation"].notna().any():
                th["mua"].pop("sliding_rp_violation", None)
                if "rp_contamination" in qm_df.columns:
                    th["mua"]["rp_contamination"] = {"greater": None, "less": 0.1}
        bc_df = scur.bombcell_label_units(sorting_analyzer=sa, thresholds=th)
        col = "bombcell_label" if "bombcell_label" in bc_df.columns else ("label" if "label" in bc_df.columns else bc_df.columns[0])
        for uid, val in bc_df[col].items():
            raw_labels[int(uid)] = str(val)
    elif curation_method == "threshold":
        if curation_thresholds_file:
            th_dict: dict | str = curation_thresholds_file
            lbl_df = scur.threshold_metrics_label_units(
                metrics=qm_df, thresholds=th_dict, pass_label="good", fail_label="mua", operator="and", nan_policy="fail"
            )
            col = "label" if "label" in lbl_df.columns else lbl_df.columns[0]
            for uid, val in lbl_df[col].items():
                raw_labels[int(uid)] = str(val)
        elif qc_preset == "ibl":
            use_sl = "sliding_rp_violation" in qm_df.columns and qm_df["sliding_rp_violation"].notna().any()
            th_ibl: dict[str, dict[str, Any]] = {"amplitude_median": {"greater": 50.0, "less": None, "abs": True}}
            if use_sl:
                th_ibl["sliding_rp_violation"] = {"greater": None, "less": 0.1}
            elif "rp_contamination" in qm_df.columns:
                th_ibl["rp_contamination"] = {"greater": None, "less": 0.1}
            lbl_df = scur.threshold_metrics_label_units(
                metrics=qm_df, thresholds=th_ibl, pass_label="good", fail_label="mua", operator="and", nan_policy="ignore"
            )
            col = "label" if "label" in lbl_df.columns else lbl_df.columns[0]
            has_nc = "noise_cutoff" in qm_df.columns and "noise_ratio" in qm_df.columns
            for uid, val in lbl_df[col].items():
                ok = str(val) == "good"
                if ok and has_nc:
                    nc_v = qm_df.loc[uid, "noise_cutoff"]
                    nc_r = qm_df.loc[uid, "noise_ratio"]
                    if np.isfinite(nc_v) or np.isfinite(nc_r):
                        ok = bool((np.isfinite(nc_v) and nc_v <= 5.0) or (np.isfinite(nc_r) and nc_r <= 0.1))
                raw_labels[int(uid)] = "good" if ok else "mua"
        else:
            isi_col = "isi_violations_ratio" if "isi_violations_ratio" in qm_df.columns else "isi_violation"
            if qc_preset == "allen":
                th_dict = {
                    "presence_ratio": {"greater": 0.9, "less": None},
                    isi_col: {"greater": None, "less": 0.5},
                    "amplitude_cutoff": {"greater": None, "less": 0.1},
                }
            else:
                th_dict = {
                    "presence_ratio": {"greater": float(qc_min_presence), "less": None},
                    isi_col: {"greater": None, "less": float(qc_max_isi)},
                    "amplitude_cutoff": {"greater": None, "less": float(qc_max_amp_cutoff)},
                    "snr": {"greater": float(qc_min_snr), "less": None},
                }
            lbl_df = scur.threshold_metrics_label_units(
                metrics=qm_df, thresholds=th_dict, pass_label="good", fail_label="mua", operator="and", nan_policy="ignore"
            )
            col = "label" if "label" in lbl_df.columns else lbl_df.columns[0]
            for uid, val in lbl_df[col].items():
                raw_labels[int(uid)] = str(val)
    elif curation_method == "unitrefine":
        if unitrefine_noise_model is None and unitrefine_sua_mua_model is None:
            raise ValueError("curation_method='unitrefine' requires --unitrefine-noise-model or --unitrefine-sua-mua-model.")
        ur_df = scur.unitrefine_label_units(
            sorting_analyzer=sa,
            noise_neural_classifier=unitrefine_noise_model,
            sua_mua_classifier=unitrefine_sua_mua_model,
        )
        col = "unitrefine_label" if "unitrefine_label" in ur_df.columns else ("label" if "label" in ur_df.columns else ur_df.columns[0])
        for uid, val in ur_df[col].items():
            raw_labels[int(uid)] = str(val)
    elif curation_method == "none":
        for r in unit_records:
            raw_labels[int(r["phy_cid"])] = "unlabeled"
    else:
        raise ValueError(f"Unsupported --curation-method: {curation_method!r}")

    for r in unit_records:
        cid = int(r["phy_cid"])
        if cid in qm_df.index:
            snr_v = qm_df.loc[cid, "snr"] if "snr" in qm_df.columns else r["snr"]
            if np.isfinite(snr_v):
                r["snr"] = float(snr_v)
            isi_v = qm_df.loc[cid, "isi_violations_ratio"] if "isi_violations_ratio" in qm_df.columns else r["isi_violation_rate"]
            if np.isfinite(isi_v):
                r["isi_violation_rate"] = float(isi_v)

        if int(r.get("local_label", 0)) == 0:
            r["auto_qc"] = "artifact_or_noise"
            r["group"] = "noise"
            continue

        raw_lbl = raw_labels.get(cid, "mua")
        r["auto_qc"] = raw_lbl
        if not apply_auto_groups:
            r["group"] = "unsorted"
        elif curation_method == "bombcell":
            r["group"] = _BOMBCELL_TO_PHY_GROUP.get(raw_lbl, "mua")
        elif curation_method == "unitrefine":
            r["group"] = "good" if raw_lbl in ("sua", "good", "neural") else ("noise" if raw_lbl == "noise" else "mua")
        elif curation_method == "none":
            r["group"] = "unsorted"
        else:
            r["group"] = raw_lbl if raw_lbl in ("good", "mua", "noise") else "mua"

    sa.sorting.set_property("snr", np.array([r["snr"] for r in unit_records], dtype=np.float32))
    sa.sorting.set_property("auto_qc", np.array([r["auto_qc"] for r in unit_records], dtype=object))
    return qm_df


def _stream_100pct_phy_waveforms(
    phy_dir: Path,
    sorted_tetrode_ids: np.ndarray,
    sorted_local_indices: np.ndarray,
    active_tetrodes: list[int],
    temp_buffer_dir: Path,
    tetrode_global_starts: dict[int, int],
    tetrode_event_counts: dict[int, int],
    orig_to_new_order: np.ndarray,
    n_total: int,
    n_pts: int,
    save_raw_copy: bool,
    tetrode_ch_table: np.ndarray | None = None,
) -> None:
    """Stream 100% of aligned waveforms into `_phy_spikes_subset.waveforms.npy` via memmap."""
    sub_wf_path = phy_dir / "_phy_spikes_subset.waveforms.npy"
    sub_wf_mmap = np.lib.format.open_memmap(
        sub_wf_path,
        mode="w+",
        dtype=np.float32,
        shape=(n_total, n_pts, 4),
    )
    try:
        for t_idx in active_tetrodes:
            wf_path = temp_buffer_dir / f"tetrode_{t_idx:02d}_wf.npy"
            if not wf_path.exists():
                continue
            wf_k = np.load(wf_path, mmap_mode="r")
            try:
                n_k = tetrode_event_counts[t_idx]
                start_g = tetrode_global_starts[t_idx]
                dest_idx = orig_to_new_order[start_g : start_g + n_k]
                for c_s in range(0, n_k, 50000):
                    c_e = min(c_s + 50000, n_k)
                    sub_wf_mmap[dest_idx[c_s:c_e]] = wf_k[c_s:c_e]
            finally:
                close_mmap_safely(wf_k)
                del wf_k
            trim_process_memory()
    finally:
        close_mmap_safely(sub_wf_mmap)
        del sub_wf_mmap
        trim_process_memory()

    np.save(phy_dir / "_phy_spikes_subset.spikes.npy", np.arange(n_total, dtype=np.int64))

    sub_ch_mmap = np.lib.format.open_memmap(
        phy_dir / "_phy_spikes_subset.channels.npy",
        mode="w+",
        dtype=np.int32,
        shape=(n_total, 4),
    )
    try:
        for c_s in range(0, n_total, 100000):
            c_e = min(c_s + 100000, n_total)
            t_vec = sorted_tetrode_ids[c_s:c_e].astype(np.int32)
            if tetrode_ch_table is not None:
                sub_ch_mmap[c_s:c_e] = tetrode_ch_table[t_vec]
            else:
                sub_ch_mmap[c_s:c_e] = (4 * t_vec[:, None] + np.arange(4, dtype=np.int32)[None, :]).astype(np.int32)
    finally:
        close_mmap_safely(sub_ch_mmap)
        del sub_ch_mmap
        trim_process_memory()

    if save_raw_copy:
        shutil.copyfile(sub_wf_path, phy_dir / "raw_waveforms.npy")


def verify_phy_in_subprocess(phy_dir: Path, expected_spikes: int, expected_units: int, has_pc: bool) -> None:
    """Validate Phy folder via `phylib.io.model.load_model` inside an isolated subprocess to prevent mmap file locks."""
    params_str = str((phy_dir / "params.py").resolve()).replace("\\", "/")
    verify_code = (
        f"import numpy as np, phylib.io.model; "
        f"m = phylib.io.model.load_model(r'{params_str}'); "
        f"assert m.n_spikes == {expected_spikes}, f'spike mismatch: {{m.n_spikes}} != {expected_spikes}'; "
        f"assert m.n_templates == {expected_units}, f'template mismatch: {{m.n_templates}} != {expected_units}'; "
        f"assert len(m.cluster_ids) == {expected_units}, f'cluster count mismatch: {{len(m.cluster_ids)}} != {expected_units}'; "
        f"assert np.array_equal(m.cluster_ids, np.arange({expected_units})), 'cluster IDs not contiguous 0..K-1'; "
        f"assert m.amplitudes is not None and len(m.amplitudes) == {expected_spikes}, 'amplitudes missing or wrong length'; "
        f"assert np.isfinite(m.amplitudes).all(), 'non-finite amplitudes'; "
        f"assert m.channel_shanks is not None and int(np.max(m.channel_shanks)) >= 0, 'channel_shanks missing'; "
        + ("assert m.features is not None, 'pc_features missing'; " if has_pc else "")
        + "m.close(); "
        + f"print(f'Phylib validation passed: {{m.n_spikes:,}} spikes, {{m.n_templates}} templates, {{len(m.cluster_ids)}} clusters.')"
    )
    res = subprocess.run([sys.executable, "-c", verify_code], capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Phylib staging verification failed:\n{res.stderr}\n{res.stdout}")
    logger.info(f"    {res.stdout.strip()}")


# =============================================================================
# Main Tetrode Snippet Sorting Pipeline
# =============================================================================
def sort_tetrode_spikes_ms5_aligned(
    plx_path: str | Path,
    output_dir: str | Path,
    n_channels: int = 64,
    tetrodes_spec: str | None = None,
    probe_pitch: float = 25.0,
    npca_per_channel: int = 3,
    npca_per_subdivision: int = 10,
    detect_threshold_sigma: float = 0.0,
    min_amplitude_uv: float | None = None,
    detect_sign: int = -1,
    waveform_samples_per_cluster: int = 500,
    all_waveforms: bool = False,
    skip_alignment: bool = False,
    skip_stage1_alignment: bool = False,
    align_target_sample: int | None = None,
    align_search_left: int = 4,
    align_search_right: int = 8,
    align_oversample: int = 5,
    edge_pad_mode: str = "taper",
    max_template_shift: int = 6,
    save_full_waveforms: bool = False,
    apply_auto_groups: bool = True,
    subtract_baseline: bool = True,
    recording_duration_sec: float | None = None,
    tolerance_samples: int = 6,
    apply_car: bool = False,
    car_operator: str = "median",
    online_car_groups: str | None = None,
    block_duration_sec: float = 1800.0,
    classifier_max_snippets: int = 200,
    scheme3_memory_blocks: int = 1,
    large_cluster_classifier: str = "knn",
    normalize_wires: bool = True,
    max_cluster_samples: int = 300000,
    max_threads: int | None = None,
    random_seed: int = 42,
    probe_file: str | None = None,
    channel_groups: str | None = None,
    channel_index_base: int = 0,
    cluster_engine: str = "isosplit6",
    kk_min_clusters: int = 2,
    kk_max_clusters: int = 16,
    kk_penalty_k_log_n: float = 1.0,
    hdbscan_min_cluster_size: int = 30,
    hdbscan_min_samples: int | None = None,
    wc_features: str = "wav",
    wc_max_spk: int = 15000,
    wc_min_clus: int = 20,
    wc_template_type: str = "center",
    feature_window_ms: str = "-0.25,0.65",
    artifact_mad_sigma: float = 12.0,
    artifact_max_uv: float | None = None,
    remove_sync_artifacts: bool = False,
    sync_window_ms: float = 0.5,
    sync_min_tetrodes: int = 4,
    remove_duplicated_spikes: bool = False,
    duplicate_censored_ms: float = 0.3,
    auto_merge_mode: str = "suggest",
    curation_method: str = "bombcell",
    qc_preset: str = "allen",
    qc_max_isi: float = 0.5,
    qc_max_amp_cutoff: float = 0.1,
    qc_min_presence: float = 0.9,
    qc_min_snr: float = 2.5,
    curation_thresholds_file: str | None = None,
    unitrefine_noise_model: str | None = None,
    unitrefine_sua_mua_model: str | None = None,
) -> Path:
    """Run alignment-enhanced official MountainSort5 + SpikeInterface tetrode snippet sorting pipeline."""
    plx_path = Path(plx_path).resolve()
    target_output_dir = Path(output_dir).resolve()
    if not plx_path.exists():
        raise FileNotFoundError(f"Input PLX file not found: {plx_path}")
    if n_channels <= 0 or (not probe_file and not channel_groups and n_channels % 4 != 0):
        raise ValueError(f"--n-channels must be a positive multiple of 4 (unless custom grouping is given), got {n_channels}.")
    if scheme3_memory_blocks < 0:
        raise ValueError(f"--scheme3-memory-blocks must be >= 0, got {scheme3_memory_blocks}.")
    if large_cluster_classifier not in ("knn", "ms5"):
        raise ValueError(
            f"--large-cluster-classifier must be 'knn' or 'ms5', got {large_cluster_classifier!r}."
        )

    tg = _import_tetrode_grouping()
    tetrode_groups, _ = tg.resolve_tetrode_groups(
        n_channels=n_channels,
        probe_file=probe_file,
        channel_groups=channel_groups,
        channel_index_base=channel_index_base,
        min_group_size=2,
        max_group_size=4,
        pitch=probe_pitch,
    )
    layout = tg.build_snippet_phy_layout(tetrode_groups, n_channels=n_channels, pitch=probe_pitch)
    tetrode_slots = layout["tetrode_slots"]
    n_channels_eff = int(layout["n_channels_eff"])

    car_groups_list, chan_to_car_group = parse_online_car_groups(online_car_groups, n_channels=n_channels_eff)

    target_output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_parent = target_output_dir.parent
    staging_dir = Path(tempfile.mkdtemp(prefix=f".staging_{target_output_dir.name}_", dir=str(staging_parent)))
    log_path = staging_dir / "sorting_pipeline.log"
    setup_pipeline_logging(log_file=log_path)

    t_start = time.time()
    n_tetrodes = len(tetrode_groups)
    selected_tetrodes = parse_tetrode_selection(tetrodes_spec, n_tetrodes=n_tetrodes)
    export_all_waveforms = bool(all_waveforms or waveform_samples_per_cluster <= 0)

    logger.info("=" * 70)
    logger.info("  Aligned Tetrode Snippet Sorting Pipeline (Official SI + MS5 Scheme 1/3)")
    logger.info("=" * 70)
    logger.info(f"  Input PLX        : {plx_path}")
    logger.info(f"  Output directory : {target_output_dir}")
    logger.info(f"  Selected tetrodes: {sorted(selected_tetrodes)} ({len(selected_tetrodes)}/{n_tetrodes})")
    if probe_file or channel_groups:
        logger.info(f"  Custom grouping  : {tetrode_groups} (source={'probe_file' if probe_file else f'channel_groups base={channel_index_base}'})")
    logger.info(f"  Edge pad mode    : {edge_pad_mode} | Spline oversample: {align_oversample}x")
    logger.info(f"  Baseline zeroing : {'Enabled' if subtract_baseline else 'Disabled'}")
    logger.info(f"  Wire MAD norm    : {'Enabled (feature-space only)' if normalize_wires else 'Disabled'}")
    if block_duration_sec > 0:
        mem_tag = "unlimited" if scheme3_memory_blocks == 0 else f"{scheme3_memory_blocks} block(s)"
        logger.info(
            f"  MS5 Scheme 3     : Enabled ({block_duration_sec:.0f}s/block, max {classifier_max_snippets} proto/unit, "
            f"memory={mem_tag})"
        )
    else:
        logger.info("  MS5 Scheme 3     : Disabled (single-block Scheme 1/2)")
    logger.info(
        f"  Large-sample clf : {large_cluster_classifier} (> {max_cluster_samples:,} spikes/block)"
    )
    if car_groups_list:
        grp_summary = "; ".join(f"G{i+1}: ch {g[0]}..{g[-1]} ({len(g)}ch)" for i, g in enumerate(car_groups_list))
        logger.info(f"  Online CAR groups: {grp_summary}")
        if apply_car:
            logger.warning(
                "  [Guard] Both --online-car-groups and --apply-car are active; online grouped CAR was already applied prior to snippet capture."
            )
    logger.info(f"  Intra-tetrode CAR: {'Enabled (' + car_operator + ')' if apply_car else 'Disabled (zero-whitening)'}")

    logger.info(f"  Cluster engine   : {cluster_engine} | Feature window: {feature_window_ms}")
    logger.info(
        f"  Artifact guards  : amp_mad_sigma={artifact_mad_sigma} (max_uv={artifact_max_uv}), "
        f"sync_artifacts={remove_sync_artifacts}, dup_peel={remove_duplicated_spikes}"
    )
    logger.info(f"  Auto-merge / QC  : auto_merge={auto_merge_mode} | curation={curation_method} (preset={qc_preset})")

    try:
        return _execute_aligned_pipeline(
            plx_path=plx_path,
            target_output_dir=target_output_dir,
            staging_dir=staging_dir,
            t_start=t_start,
            n_channels=n_channels,
            n_tetrodes=n_tetrodes,
            selected_tetrodes=selected_tetrodes,
            probe_pitch=probe_pitch,
            npca_per_channel=npca_per_channel,
            npca_per_subdivision=npca_per_subdivision,
            detect_threshold_sigma=detect_threshold_sigma,
            min_amplitude_uv=min_amplitude_uv,
            detect_sign=detect_sign,
            waveform_samples_per_cluster=waveform_samples_per_cluster,
            export_all_waveforms=export_all_waveforms,
            skip_alignment=skip_alignment,
            skip_stage1_alignment=skip_stage1_alignment,
            align_target_sample=align_target_sample,
            align_search_left=align_search_left,
            align_search_right=align_search_right,
            align_oversample=align_oversample,
            edge_pad_mode=edge_pad_mode,
            max_template_shift=max_template_shift,
            save_full_waveforms=save_full_waveforms,
            apply_auto_groups=apply_auto_groups,
            subtract_baseline=subtract_baseline,
            recording_duration_sec=recording_duration_sec,
            tolerance_samples=tolerance_samples,
            apply_car=apply_car,
            car_operator=car_operator,
            online_car_groups=online_car_groups,
            car_groups_list=car_groups_list,
            chan_to_car_group=chan_to_car_group,
            block_duration_sec=block_duration_sec,
            classifier_max_snippets=classifier_max_snippets,
            scheme3_memory_blocks=scheme3_memory_blocks,
            large_cluster_classifier=large_cluster_classifier,
            normalize_wires=normalize_wires,
            max_cluster_samples=max_cluster_samples,
            max_threads=max_threads,
            random_seed=random_seed,
            tetrode_groups=tetrode_groups,
            layout=layout,
            tetrode_slots=tetrode_slots,
            n_channels_eff=n_channels_eff,
            probe_file=probe_file,
            channel_groups=channel_groups,
            channel_index_base=channel_index_base,
            cluster_engine=cluster_engine,
            kk_min_clusters=kk_min_clusters,
            kk_max_clusters=kk_max_clusters,
            kk_penalty_k_log_n=kk_penalty_k_log_n,
            hdbscan_min_cluster_size=hdbscan_min_cluster_size,
            hdbscan_min_samples=hdbscan_min_samples,
            wc_features=wc_features,
            wc_max_spk=wc_max_spk,
            wc_min_clus=wc_min_clus,
            wc_template_type=wc_template_type,
            feature_window_ms=feature_window_ms,
            artifact_mad_sigma=artifact_mad_sigma,
            artifact_max_uv=artifact_max_uv,
            remove_sync_artifacts=remove_sync_artifacts,
            sync_window_ms=sync_window_ms,
            sync_min_tetrodes=sync_min_tetrodes,
            remove_duplicated_spikes=remove_duplicated_spikes,
            duplicate_censored_ms=duplicate_censored_ms,
            auto_merge_mode=auto_merge_mode,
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
    except Exception:
        for h in list(logger.handlers):
            if isinstance(h, logging.FileHandler):
                h.close()
                logger.removeHandler(h)
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise


def _execute_aligned_pipeline(
    *,
    plx_path: Path,
    target_output_dir: Path,
    staging_dir: Path,
    t_start: float,
    n_channels: int,
    n_tetrodes: int,
    selected_tetrodes: set[int],
    probe_pitch: float,
    npca_per_channel: int,
    npca_per_subdivision: int,
    detect_threshold_sigma: float,
    min_amplitude_uv: float | None,
    detect_sign: int,
    waveform_samples_per_cluster: int,
    export_all_waveforms: bool,
    skip_alignment: bool,
    skip_stage1_alignment: bool,
    align_target_sample: int | None,
    align_search_left: int,
    align_search_right: int,
    align_oversample: int,
    edge_pad_mode: str,
    max_template_shift: int,
    save_full_waveforms: bool,
    apply_auto_groups: bool,
    subtract_baseline: bool,
    recording_duration_sec: float | None,
    tolerance_samples: int,
    apply_car: bool,
    car_operator: str,
    online_car_groups: str | None,
    car_groups_list: list[list[int]],
    chan_to_car_group: dict[int, int],
    block_duration_sec: float,
    classifier_max_snippets: int,
    scheme3_memory_blocks: int,
    large_cluster_classifier: str,
    normalize_wires: bool,
    max_cluster_samples: int,
    max_threads: int | None,
    random_seed: int,
    tetrode_groups: list[list[int]] | None = None,
    layout: dict[str, Any] | None = None,
    tetrode_slots: list[dict[str, Any]] | None = None,
    n_channels_eff: int | None = None,
    probe_file: str | None = None,
    channel_groups: str | None = None,
    channel_index_base: int = 0,
    cluster_engine: str = "isosplit6",
    kk_min_clusters: int = 2,
    kk_max_clusters: int = 16,
    kk_penalty_k_log_n: float = 1.0,
    hdbscan_min_cluster_size: int = 30,
    hdbscan_min_samples: int | None = None,
    wc_features: str = "wav",
    wc_max_spk: int = 15000,
    wc_min_clus: int = 20,
    wc_template_type: str = "center",
    feature_window_ms: str = "-0.25,0.65",
    artifact_mad_sigma: float = 12.0,
    artifact_max_uv: float | None = None,
    remove_sync_artifacts: bool = False,
    sync_window_ms: float = 0.5,
    sync_min_tetrodes: int = 4,
    remove_duplicated_spikes: bool = False,
    duplicate_censored_ms: float = 0.3,
    auto_merge_mode: str = "suggest",
    curation_method: str = "bombcell",
    qc_preset: str = "allen",
    qc_max_isi: float = 0.5,
    qc_max_amp_cutoff: float = 0.1,
    qc_min_presence: float = 0.9,
    qc_min_snr: float = 2.5,
    curation_thresholds_file: str | None = None,
    unitrefine_noise_model: str | None = None,
    unitrefine_sua_mua_model: str | None = None,
) -> Path:
    if tetrode_groups is None or layout is None or tetrode_slots is None or n_channels_eff is None:
        tg = _import_tetrode_grouping()
        tetrode_groups, _ = tg.resolve_tetrode_groups(
            n_channels=n_channels,
            probe_file=probe_file,
            channel_groups=channel_groups,
            channel_index_base=channel_index_base,
            min_group_size=2,
            max_group_size=4,
            pitch=probe_pitch,
        )
        layout = tg.build_snippet_phy_layout(tetrode_groups, n_channels=n_channels, pitch=probe_pitch)
        tetrode_slots = layout["tetrode_slots"]
        n_channels_eff = int(layout["n_channels_eff"])

    engine_kwargs = {
        "kk_min_clusters": kk_min_clusters,
        "kk_max_clusters": kk_max_clusters,
        "kk_penalty_k_log_n": kk_penalty_k_log_n,
        "hdbscan_min_cluster_size": hdbscan_min_cluster_size,
        "hdbscan_min_samples": hdbscan_min_samples,
        "wc_features": wc_features,
        "wc_max_spk": wc_max_spk,
        "wc_min_clus": wc_min_clus,
        "wc_template_type": wc_template_type,
    }
    # Step 1: Parse PLX headers & determine clock/frame geometry
    plx_hdr = read_plx_binary_header_info(plx_path)
    plx_version = plx_hdr["version"]
    num_points_wave = plx_hdr["n_pts_wave"]
    num_points_pre_thr = plx_hdr["n_pre_thr"]
    ad_freq_hz = float(plx_hdr["ad_freq"])

    reader = neo.rawio.PlexonRawIO(filename=str(plx_path))
    reader.parse_header()

    sampling_rate = float(ad_freq_hz)
    try:
        ss_fs = float(reader._global_ssampling_rate)
        if ss_fs > 0:
            clock_ratio = ss_fs / ad_freq_hz
        else:
            clock_ratio = 1.0
    except Exception:
        clock_ratio = 1.0

    target_sample = (
        int(align_target_sample)
        if align_target_sample is not None
        else max(1, min(num_points_wave - 2, num_points_pre_thr + 1))
    )
    if target_sample < 0 or target_sample >= num_points_wave:
        raise ValueError(f"--align-target-sample {target_sample} out of range [0, {num_points_wave - 1}].")

    run_stage1 = (not skip_alignment) and (not skip_stage1_alignment)
    run_stage2 = not skip_alignment
    effective_pre_thr = target_sample if run_stage1 else num_points_pre_thr

    rec_duration_sec, dur_source = determine_recording_duration(reader, user_duration_sec=recording_duration_sec)
    logger.info(
        f"  PLX v{plx_version} | fs={sampling_rate:.0f} Hz (clock_ratio={clock_ratio:.3f}) | "
        f"Wave={num_points_wave} pts | PreThr={num_points_pre_thr} -> align target={target_sample}"
    )
    if rec_duration_sec is not None:
        logger.info(f"  Recording duration: {rec_duration_sec:.2f} s ({rec_duration_sec / 60:.1f} min) [{dur_source}]")
    else:
        logger.info("  Recording duration: unavailable from metadata; firing rates reported as NaN.")

    # Step 2: Map physical channels 1..N_channels (unit_id == 0 unclassified triggers)
    chan_to_spike_idx: dict[int, int] = {}
    online_sorted_count = 0
    for spike_idx, (ch_id, u_id) in enumerate(reader.internal_unit_ids):
        if u_id == 0 and ch_id not in chan_to_spike_idx:
            chan_to_spike_idx[ch_id] = spike_idx
        elif u_id > 0:
            c = reader.spike_count(0, 0, spike_idx)
            if c > 0:
                online_sorted_count += c
    if online_sorted_count > 0:
        logger.warning(
            f"  PLX contains {online_sorted_count:,} online-sorted tags; sorting unclassified (unit_id == 0) waveforms."
        )

    temp_buffer_dir = staging_dir / "_temp_tetrode_buffers"
    temp_buffer_dir.mkdir(parents=True, exist_ok=True)

    active_tetrodes: list[int] = []
    tetrode_event_counts: dict[int, int] = {}
    tetrode_global_starts: dict[int, int] = {}
    all_spike_times_list: list[np.ndarray] = []
    all_spike_clusters_list: list[np.ndarray] = []
    all_spike_amplitudes_uv_list: list[np.ndarray] = []
    all_spike_amplitudes_signed_uv_list: list[np.ndarray] = []
    all_tetrode_ids_list: list[np.ndarray] = []
    all_local_indices_list: list[np.ndarray] = []

    channel_noise_levels_uv = np.ones(n_channels_eff, dtype=np.float32)
    unit_records: list[dict[str, Any]] = []
    alignment_diag_rows: list[dict[str, Any]] = []
    phy_unit_counter = 0
    global_event_counter = 0
    refractory_samples = int(0.0015 * sampling_rate * clock_ratio)
    feat_slice = parse_feature_window_slice(
        feature_window_ms, n_pts=num_points_wave, sampling_rate=sampling_rate, anchor_sample=target_sample
    )
    logger.info(
        f"  Feature window slice: [{feat_slice[0]}, {feat_slice[1]}) / {num_points_wave} pts "
        f"(spec={feature_window_ms!r})"
    )

    # Pass 0 (optional): Lightweight timestamp-only cross-tetrode synchronous artifact scan
    sync_artifact_masks: dict[int, np.ndarray] = {}
    if remove_sync_artifacts and len(selected_tetrodes) >= int(sync_min_tetrodes):
        pass0_ts: dict[int, np.ndarray] = {}
        for t_idx in range(n_tetrodes):
            if (t_idx + 1) not in selected_tetrodes:
                continue
            slot = tetrode_slots[t_idx]
            phys_chans = [ch for ch in slot["slot_phys_chans"] if ch is not None]
            if any(ch not in chan_to_spike_idx for ch in phys_chans):
                continue
            w_inds = [chan_to_spike_idx[ch] if ch is not None else None for ch in slot["slot_phys_chans"]]
            w_cnts = [reader.spike_count(0, 0, idx) if idx is not None else 0 for idx in w_inds]
            if max(w_cnts) == 0:
                continue
            r_ts = [
                np.asarray(reader.get_spike_timestamps(0, 0, idx), dtype=np.int64)
                if idx is not None
                else np.zeros(0, dtype=np.int64)
                for idx in w_inds
            ]
            if all(idx is not None for idx in w_inds) and len(set(w_cnts)) == 1 and all(
                np.array_equal(r_ts[0], r_ts[w]) for w in range(1, 4)
            ):
                pass0_ts[t_idx] = r_ts[0]
            else:
                merged_ts, _ = match_and_merge_tetrode_spikes_windowed(r_ts, tolerance_samples=tolerance_samples)
                pass0_ts[t_idx] = merged_ts
        sync_ticks = max(0, int(round(float(sync_window_ms) * 1e-3 * sampling_rate * clock_ratio)))
        sync_artifact_masks = detect_cross_tetrode_sync_artifacts(
            pass0_ts, sync_window_ticks=sync_ticks, min_tetrodes=int(sync_min_tetrodes)
        )
        tot_sync = sum(int(np.sum(m)) for m in sync_artifact_masks.values())
        logger.info(
            f"  Pass 0 Sync Guard (win={sync_window_ms} ms, min_tetrodes={sync_min_tetrodes}): "
            f"isolated {tot_sync:,} cross-tetrode synchronous event(s) -> per-tetrode Cluster 0 Noise."
        )
        del pass0_ts

    # Step 3: Per-tetrode disk streaming + Stage 1/Stage 2 Alignment + Official MS5 Clustering
    for t_idx in range(n_tetrodes):
        tetrode_num = t_idx + 1
        if tetrode_num not in selected_tetrodes:
            continue

        slot = tetrode_slots[t_idx]
        phy_chans = list(slot["phy_chans_4"])
        slot_phys_chans = list(slot["slot_phys_chans"])
        phys_chans = [ch for ch in slot_phys_chans if ch is not None]
        if any(ch not in chan_to_spike_idx for ch in phys_chans):
            logger.info(f"  Tetrode {tetrode_num:2d}/{n_tetrodes} (phys {phys_chans}): Missing channel stream. Skipping.")
            continue

        wire_spike_indices = [chan_to_spike_idx[ch] if ch is not None else None for ch in slot_phys_chans]
        wire_counts = [reader.spike_count(0, 0, idx) if idx is not None else 0 for idx in wire_spike_indices]
        if max(wire_counts) == 0:
            logger.info(f"  Tetrode {tetrode_num:2d}/{n_tetrodes}: Silent (0 events).")
            continue

        raw_timestamps = [
            np.asarray(reader.get_spike_timestamps(0, 0, idx), dtype=np.int64)
            if idx is not None
            else np.zeros(0, dtype=np.int64)
            for idx in wire_spike_indices
        ]
        is_synced = (
            all(idx is not None for idx in wire_spike_indices)
            and len(set(wire_counts)) == 1
            and all(np.array_equal(raw_timestamps[0], raw_timestamps[w]) for w in range(1, 4))
        )
        if is_synced:
            t_timestamps = raw_timestamps[0].copy()
            idx_wire_matrix = None
            n_spk = len(t_timestamps)
            logger.info(f"  Tetrode {tetrode_num:2d}/{n_tetrodes}: Synchronized 4-wire stream ({n_spk:,} events).")
        else:
            t_timestamps, idx_wire_matrix = match_and_merge_tetrode_spikes_windowed(
                raw_timestamps,
                tolerance_samples=tolerance_samples,
            )
            n_spk = len(t_timestamps)
            logger.info(
                f"  Tetrode {tetrode_num:2d}/{n_tetrodes}: Plan A union (tol={tolerance_samples}) -> "
                f"{n_spk:,} unified events from {sum(wire_counts):,} triggers (100% preserved)."
            )

        if n_spk == 0:
            continue

        wf_path = temp_buffer_dir / f"tetrode_{t_idx:02d}_wf.npy"
        t_waveforms_4ch = np.lib.format.open_memmap(
            wf_path,
            mode="w+",
            dtype=np.float32,
            shape=(n_spk, num_points_wave, 4),
        )
        pre_pts = min(num_points_pre_thr, 16)

        try:
            wire_gains_uv = [
                get_channel_gain_to_uv(reader, idx, plx_version) if idx is not None else 1.0
                for idx in wire_spike_indices
            ]
            ensure_reader_memmap(reader)
            for w in range(4):
                w_idx = wire_spike_indices[w]
                if w_idx is None:
                    t_waveforms_4ch[:, :, w] = 0.0
                    continue
                wire_raw = reader.get_spike_raw_waveforms(0, 0, w_idx).squeeze(axis=1)
                if wire_raw.shape[1] != num_points_wave:
                    raise ValueError(
                        f"Tetrode {tetrode_num} wire {w}: waveform len {wire_raw.shape[1]} != header {num_points_wave}"
                    )
                gain_w = wire_gains_uv[w]
                if is_synced or idx_wire_matrix is None:
                    for c_s in range(0, n_spk, 50000):
                        c_e = min(c_s + 50000, n_spk)
                        chunk_uv = wire_raw[c_s:c_e].astype(np.float32) * gain_w
                        if subtract_baseline and pre_pts > 0:
                            chunk_uv -= np.median(chunk_uv[:, :pre_pts], axis=1, keepdims=True)
                        t_waveforms_4ch[c_s:c_e, :, w] = chunk_uv
                else:
                    w_active = idx_wire_matrix[:, w] != -1
                    dest_indices = np.flatnonzero(w_active)
                    src_indices = idx_wire_matrix[w_active, w]
                    for c_s in range(0, len(dest_indices), 50000):
                        c_e = min(c_s + 50000, len(dest_indices))
                        chunk_uv = wire_raw[src_indices[c_s:c_e]].astype(np.float32) * gain_w
                        if subtract_baseline and pre_pts > 0:
                            chunk_uv -= np.median(chunk_uv[:, :pre_pts], axis=1, keepdims=True)
                        t_waveforms_4ch[dest_indices[c_s:c_e], :, w] = chunk_uv
                del wire_raw

            t_waveforms_4ch.flush()
            release_reader_memmap(reader)
            del raw_timestamps
            if idx_wire_matrix is not None:
                del idx_wire_matrix

            if apply_car:
                apply_spikeinterface_car_to_snippets(
                    t_waveforms_4ch, sampling_rate=sampling_rate, operator=car_operator
                )
                t_waveforms_4ch.flush()

            # Dead/flat wire detection + Amplitude/Artifact/Sync gating prior to alignment
            alive_wires = detect_dead_wires_mask(t_waveforms_4ch)
            if not np.all(alive_wires):
                logger.info(f"    Dead/flat wires masked in clustering space: {alive_wires.tolist()}")

            keep_mask = np.ones(n_spk, dtype=bool)
            if (min_amplitude_uv is not None and min_amplitude_uv > 0) or (detect_threshold_sigma > 0):
                use_p2p = min_amplitude_uv is not None and min_amplitude_uv > 0
                if use_p2p:
                    thr_uv = float(min_amplitude_uv)
                    gate_mode = "p2p"
                else:
                    pre_end = max(1, min(num_points_pre_thr, 16))
                    n_est = min(n_spk, 50000)
                    est_inds = (np.arange(0, n_est, dtype=np.int64) * n_spk) // n_est
                    est_base = np.concatenate(
                        [
                            np.asarray(t_waveforms_4ch[est_inds[s : s + 10000], :pre_end, :], dtype=np.float32)
                            for s in range(0, n_est, 10000)
                        ],
                        axis=0,
                    )
                    mad_sigma = compute_mad_noise_sigma(est_base)
                    del est_base
                    thr_uv = float(detect_threshold_sigma * mad_sigma)
                    gate_mode = f"{detect_threshold_sigma:.1f}xMAD"

                amp_vec = np.empty(n_spk, dtype=np.float32)
                for c_s in range(0, n_spk, 50000):
                    c_e = min(c_s + 50000, n_spk)
                    c_wf = t_waveforms_4ch[c_s:c_e]
                    if use_p2p:
                        amp_vec[c_s:c_e] = np.max(np.ptp(c_wf, axis=1), axis=1)
                    elif detect_sign < 0:
                        amp_vec[c_s:c_e] = -np.min(c_wf, axis=(1, 2))
                    elif detect_sign > 0:
                        amp_vec[c_s:c_e] = np.max(c_wf, axis=(1, 2))
                    else:
                        amp_vec[c_s:c_e] = np.max(np.abs(c_wf), axis=(1, 2))

                amp_ok = amp_vec >= thr_uv
                del amp_vec
                logger.info(
                    f"    Gate ({gate_mode} >= {thr_uv:.1f} uV): {int(np.sum(amp_ok)):,}/{n_spk:,} supra-threshold."
                )
                keep_mask &= amp_ok

            art_mask, art_info = detect_extreme_amplitude_artifacts(
                t_waveforms_4ch,
                mad_sigma_mult=float(artifact_mad_sigma),
                max_uv=artifact_max_uv,
                alive_mask=alive_wires,
            )
            if art_info["n_artifacts"] > 0:
                logger.info(
                    f"    Artifact Guard (>= {art_info['threshold_uv']:.1f} uV / rail sat): "
                    f"isolated {art_info['n_artifacts']:,} clip(s) -> Cluster 0 Noise."
                )
                keep_mask &= ~art_mask

            sync_mask = sync_artifact_masks.get(t_idx)
            n_sync_tet = 0
            if sync_mask is not None and len(sync_mask) == n_spk:
                n_sync_tet = int(np.sum(sync_mask))
                if n_sync_tet > 0:
                    keep_mask &= ~sync_mask

            n_active = int(np.sum(keep_mask))
            active_inds = np.flatnonzero(keep_mask) if n_active < n_spk else None
            del keep_mask

            n_active_spks = len(active_inds) if active_inds is not None else n_spk

            # Stage 1: Sub-sample CubicSpline rigid 4-wire trough alignment on active spikes
            stage1_diag = {
                "n_aligned": 0,
                "before_trough_median": float("nan"),
                "before_trough_iqr": float("nan"),
                "before_trough_p05": float("nan"),
                "before_trough_p95": float("nan"),
                "after_trough_median": float("nan"),
                "after_trough_iqr": float("nan"),
            }
            if run_stage1 and n_active_spks >= 1:
                t_aln0 = time.time()
                stage1_diag = align_tetrode_snippets_spline(
                    t_waveforms_4ch=t_waveforms_4ch,
                    t_timestamps=t_timestamps,
                    active_inds=active_inds,
                    pre_thr=num_points_pre_thr,
                    target_sample=target_sample,
                    search_left=align_search_left,
                    search_right=align_search_right,
                    oversample=align_oversample,
                    detect_sign=detect_sign,
                    edge_pad_mode=edge_pad_mode,
                    clock_ratio=clock_ratio,
                )
                logger.info(
                    f"    Stage 1 CubicSpline aligned {n_active_spks:,} spikes in {time.time() - t_aln0:.1f}s "
                    f"(trough median {stage1_diag['before_trough_median']:.2f} -> {stage1_diag['after_trough_median']:.2f}, "
                    f"IQR {stage1_diag['before_trough_iqr']:.2f} -> {stage1_diag['after_trough_iqr']:.2f})."
                )

            # Estimate per-wire baseline MAD sigma (used for feature-space diagonal normalization & SI noise_levels)
            wire_mad_scales = estimate_per_wire_baseline_sigma(t_waveforms_4ch, pre_pts=pre_pts)
            for w_i, ch_i in enumerate(phy_chans):
                if 0 <= int(ch_i) < n_channels_eff:
                    channel_noise_levels_uv[int(ch_i)] = float(wire_mad_scales[w_i])
            wire_scales = wire_mad_scales if normalize_wires else None
            if normalize_wires:
                wire_weights = np.where(alive_wires, 1.0 / wire_mad_scales, 0.0).astype(np.float32)
            else:
                wire_weights = np.where(alive_wires, 1.0, 0.0).astype(np.float32)

            car_grp_ids = sorted({chan_to_car_group[ch] for ch in phys_chans if ch in chan_to_car_group})
            car_grp_label = ",".join(f"G{g}" for g in car_grp_ids) if car_grp_ids else "undeclared"
            logger.info(
                f"    Online CAR={car_grp_label} | Wire MAD (uV)=[{', '.join(f'{v:.1f}' for v in wire_mad_scales)}]"
            )

            # Stage 2: Official Clustering + MS5 Scheme 1/3 Drift Tracking
            n_pts_feat = max(1, feat_slice[1] - feat_slice[0])
            npca_joint = max(2, min(npca_per_channel * 4, n_active_spks, n_pts_feat * 4))
            if n_active_spks < 2:
                sub_labels = np.zeros(n_spk, dtype=np.int32)
            else:
                sub_labels = run_official_ms5_scheme3_blocks(
                    t_waveforms_4ch=t_waveforms_4ch,
                    t_timestamps=t_timestamps,
                    active_inds=active_inds,
                    wire_scales=wire_scales,
                    npca_joint=npca_joint,
                    npca_per_subdivision=npca_per_subdivision,
                    max_cluster_samples=max_cluster_samples,
                    max_threads=max_threads,
                    run_stage2=run_stage2,
                    max_template_shift=max_template_shift,
                    edge_pad_mode=edge_pad_mode,
                    detect_sign=detect_sign,
                    target_sample=target_sample,
                    clock_ratio=clock_ratio,
                    block_duration_sec=block_duration_sec,
                    eff_fs=sampling_rate * clock_ratio,
                    classifier_max_snippets=classifier_max_snippets,
                    large_cluster_classifier=large_cluster_classifier,
                    scheme3_memory_blocks=scheme3_memory_blocks,
                    feat_slice=feat_slice,
                    wire_weights=wire_weights,
                    cluster_engine=cluster_engine,
                    random_seed=random_seed,
                    engine_kwargs=engine_kwargs,
                )
                logger.info(f"    Stage 2 ({cluster_engine}): {int(np.max(sub_labels))} active unit(s).")

            np.maximum(t_timestamps, 0, out=t_timestamps)

            # Optional official duplicate spike peeling (< duplicate_censored_ms) -> Cluster 0 Noise
            n_dup_peeled = 0
            if remove_duplicated_spikes and duplicate_censored_ms > 0:
                from spikeinterface.curation.curation_tools import find_duplicated_spikes

                censored_ticks = max(1, int(round(float(duplicate_censored_ms) * 1e-3 * sampling_rate * clock_ratio)))
                for k_pos in [int(k) for k in np.unique(sub_labels) if k > 0]:
                    u_inds = np.flatnonzero(sub_labels == k_pos)
                    if len(u_inds) < 2:
                        continue
                    order_u = np.argsort(t_timestamps[u_inds], kind="mergesort")
                    dup_pos = find_duplicated_spikes(
                        t_timestamps[u_inds[order_u]],
                        censored_period=censored_ticks,
                        method="keep_first_iterative",
                    )
                    if len(dup_pos) > 0:
                        sub_labels[u_inds[order_u[dup_pos]]] = 0
                        n_dup_peeled += int(len(dup_pos))
                if n_dup_peeled > 0:
                    sub_labels = _remap_positive_contiguous(sub_labels)
                    logger.info(
                        f"    Official Duplicate Peeler (<{duplicate_censored_ms} ms): "
                        f"{n_dup_peeled:,} duplicate(s) -> Cluster 0 Noise."
                    )

            # Export final aligned 12D per-wire PC features for Phy FeatureView directly into disk memmap
            feat_path = temp_buffer_dir / f"tetrode_{t_idx:02d}_feat.npy"
            stream_per_wire_pca_memmap(t_waveforms_4ch, feat_path=feat_path, npca_per_channel=npca_per_channel)

            # Map local labels (1..K followed by 0 per-tetrode noise if present) to contiguous global 0..K_total-1
            unique_local = sorted([int(x) for x in np.unique(sub_labels)], key=lambda v: (v == 0, v))
            t_global_clusters = np.empty(n_spk, dtype=np.int32)
            t_amplitudes_uv = np.zeros(n_spk, dtype=np.float32)
            t_amplitudes_signed_uv = np.zeros(n_spk, dtype=np.float32)
            unit_trough_positions: list[int] = []

            for l_lbl in unique_local:
                u_indices = np.flatnonzero(sub_labels == l_lbl)
                n_u = len(u_indices)
                if n_u == 0:
                    continue

                phy_cid = phy_unit_counter
                phy_unit_counter += 1
                t_global_clusters[u_indices] = phy_cid

                mean_sum = np.zeros((num_points_wave, 4), dtype=np.float64)
                for c_s in range(0, n_u, 50000):
                    c_inds = u_indices[c_s : c_s + 50000]
                    mean_sum += np.sum(t_waveforms_4ch[c_inds], axis=0, dtype=np.float64)
                mean_tmpl = (mean_sum / float(n_u)).astype(np.float32)

                p2p_wires = np.ptp(mean_tmpl, axis=0)
                best_wire = int(np.argmax(p2p_wires))
                primary_ch = phy_chans[best_wire]
                p2p_val = float(p2p_wires[best_wire])

                sum_sq = 0.0
                mean_w64 = mean_tmpl[:, best_wire].astype(np.float64)
                for c_s in range(0, n_u, 50000):
                    c_inds = u_indices[c_s : c_s + 50000]
                    diff = t_waveforms_4ch[c_inds, :, best_wire].astype(np.float64) - mean_w64
                    sum_sq += float(np.sum(diff * diff))
                noise_std_w = float(np.sqrt(sum_sq / (n_u * num_points_wave)) + 1e-6)
                snr = float(p2p_val / noise_std_w)

                if detect_sign < 0:
                    unit_is_neg = True
                elif detect_sign > 0:
                    unit_is_neg = False
                else:
                    tmpl_w = mean_tmpl[:, best_wire]
                    unit_is_neg = abs(float(np.min(tmpl_w))) >= abs(float(np.max(tmpl_w)))

                for c_s in range(0, n_u, 50000):
                    c_inds = u_indices[c_s : c_s + 50000]
                    wfs_w = t_waveforms_4ch[c_inds, :, best_wire]
                    if unit_is_neg:
                        signed_uv = np.min(wfs_w, axis=1)
                        amps_uv = np.maximum(0.0, -signed_uv)
                    else:
                        signed_uv = np.max(wfs_w, axis=1)
                        amps_uv = np.maximum(0.0, signed_uv)
                    t_amplitudes_uv[c_inds] = amps_uv.astype(np.float32)
                    t_amplitudes_signed_uv[c_inds] = signed_uv.astype(np.float32)

                u_times = t_timestamps[u_indices]
                if len(u_times) > 1:
                    isis = np.diff(np.sort(u_times))
                    viol_ratio = float(np.sum(isis < refractory_samples) / (len(u_times) - 1))
                else:
                    viol_ratio = 0.0

                if l_lbl == 0:
                    auto_qc = "artifact_or_noise"
                    group_lbl = "noise"
                else:
                    if detect_sign < 0:
                        t_pos = int(np.argmin(mean_tmpl[:, best_wire]))
                    elif detect_sign > 0:
                        t_pos = int(np.argmax(mean_tmpl[:, best_wire]))
                    else:
                        t_pos = int(np.argmax(np.abs(mean_tmpl[:, best_wire])))
                    unit_trough_positions.append(t_pos)
                    auto_qc = "mua"
                    group_lbl = "mua" if apply_auto_groups else "unsorted"

                unit_records.append(
                    {
                        "phy_cid": phy_cid,
                        "tetrode": tetrode_num,
                        "local_label": l_lbl,
                        "phy_chans": list(phy_chans),
                        "primary_ch": primary_ch,
                        "n_spikes": n_u,
                        "p2p_uv": p2p_val,
                        "snr": snr,
                        "isi_violation_rate": viol_ratio,
                        "auto_qc": auto_qc,
                        "group": group_lbl,
                    }
                )

            alignment_diag_rows.append(
                {
                    "tetrode": tetrode_num,
                    "online_car_group": car_grp_label,
                    "wire_mad_uv": ";".join(f"{v:.2f}" for v in wire_mad_scales),
                    "n_events": n_spk,
                    "n_active": n_active_spks,
                    "n_noise": n_spk - n_active_spks,
                    "n_amp_artifacts": art_info["n_artifacts"],
                    "n_sync_artifacts": n_sync_tet,
                    "n_dup_peeled": n_dup_peeled,
                    "before_trough_median": stage1_diag["before_trough_median"],
                    "before_trough_iqr": stage1_diag["before_trough_iqr"],
                    "before_trough_p05": stage1_diag["before_trough_p05"],
                    "before_trough_p95": stage1_diag["before_trough_p95"],
                    "after_stage1_trough_median": stage1_diag["after_trough_median"],
                    "after_stage1_trough_iqr": stage1_diag["after_trough_iqr"],
                    "final_unit_template_trough_min": min(unit_trough_positions) if unit_trough_positions else -1,
                    "final_unit_template_trough_max": max(unit_trough_positions) if unit_trough_positions else -1,
                }
            )

            active_tetrodes.append(t_idx)
            tetrode_event_counts[t_idx] = n_spk
            tetrode_global_starts[t_idx] = global_event_counter
            global_event_counter += n_spk

            all_spike_times_list.append(t_timestamps)
            all_spike_clusters_list.append(t_global_clusters)
            all_spike_amplitudes_uv_list.append(t_amplitudes_uv)
            all_spike_amplitudes_signed_uv_list.append(t_amplitudes_signed_uv)
            all_tetrode_ids_list.append(np.full(n_spk, t_idx, dtype=np.int16))
            all_local_indices_list.append(np.arange(n_spk, dtype=np.int32))
        finally:
            close_mmap_safely(t_waveforms_4ch)
            del t_waveforms_4ch
            release_reader_memmap(reader)
            trim_process_memory()

    if not all_spike_times_list or len(unit_records) == 0:
        raise RuntimeError(f"No valid spikes found on selected tetrodes {sorted(selected_tetrodes)} in {plx_path}")

    # Step 4: Global chronological merge (timestamps in native ss_fs / spike_times frame)
    logger.info("  Assembling chronological global spike stream...")
    raw_spike_times = np.concatenate(all_spike_times_list).astype(np.int64)
    raw_phy_clusters = np.concatenate(all_spike_clusters_list).astype(np.int32)
    raw_amps_uv = np.concatenate(all_spike_amplitudes_uv_list).astype(np.float32)
    raw_amps_signed_uv = np.concatenate(all_spike_amplitudes_signed_uv_list).astype(np.float32)
    raw_tetrode_ids = np.concatenate(all_tetrode_ids_list).astype(np.int16)
    raw_local_indices = np.concatenate(all_local_indices_list).astype(np.int32)
    del (
        all_spike_times_list,
        all_spike_clusters_list,
        all_spike_amplitudes_uv_list,
        all_spike_amplitudes_signed_uv_list,
        all_tetrode_ids_list,
        all_local_indices_list,
    )

    n_total = len(raw_spike_times)
    sort_order = np.argsort(raw_spike_times, kind="mergesort")
    orig_to_new_order = np.empty(n_total, dtype=np.int64)
    orig_to_new_order[sort_order] = np.arange(n_total, dtype=np.int64)

    spike_times = raw_spike_times[sort_order]
    phy_spike_clusters = raw_phy_clusters[sort_order]
    spike_amplitudes_uv = raw_amps_uv[sort_order]
    spike_amplitudes_signed_uv = raw_amps_signed_uv[sort_order]
    sorted_tetrode_ids = raw_tetrode_ids[sort_order]
    sorted_local_indices = raw_local_indices[sort_order]
    del (
        raw_spike_times,
        raw_phy_clusters,
        raw_amps_uv,
        raw_amps_signed_uv,
        raw_tetrode_ids,
        raw_local_indices,
        sort_order,
    )

    eff_fs = float(sampling_rate * clock_ratio)
    n_total_samples = int(spike_times[-1]) + num_points_wave + 1
    if rec_duration_sec is not None and rec_duration_sec > 0:
        n_total_samples = max(n_total_samples, int(round(rec_duration_sec * eff_fs)))
    np.clip(spike_times, 0, n_total_samples - 1, out=spike_times)

    probe = layout["probe"]
    probegroup = layout["probegroup"]
    channel_shanks = layout["channel_shanks"]
    tetrode_ch_table = np.array([s["phy_chans_4"] for s in tetrode_slots], dtype=np.int32)

    if export_all_waveforms:
        sa_wf_max = max(r["n_spikes"] for r in unit_records) if n_total <= 250000 else 2000
        use_si_phy_waveforms = n_total <= 250000
    else:
        sa_wf_max = max(1, int(waveform_samples_per_cluster))
        use_si_phy_waveforms = True

    # Step 5: Official SpikeInterface SortingAnalyzer + Auto-Merge + Official QC + `export_to_phy`
    sa = build_official_sorting_analyzer(
        spike_times=spike_times,
        phy_spike_clusters=phy_spike_clusters,
        sorted_tetrode_ids=sorted_tetrode_ids,
        sorted_local_indices=sorted_local_indices,
        unit_records=unit_records,
        temp_buffer_dir=temp_buffer_dir,
        n_channels=n_channels_eff,
        n_pts=num_points_wave,
        effective_pre_thr=effective_pre_thr,
        sampling_rate=eff_fs,
        n_total_samples=n_total_samples,
        probegroup=probegroup,
        channel_shanks=channel_shanks,
        sa_max_waveforms_per_unit=sa_wf_max,
        random_seed=random_seed,
        staging_dir=staging_dir,
        channel_noise_levels_uv=channel_noise_levels_uv,
        spike_amplitudes_signed_uv=spike_amplitudes_signed_uv,
        save_outputs=False,
    )

    merge_rows, merge_groups = evaluate_official_auto_merge(
        sa=sa,
        unit_records=unit_records,
        auto_merge_mode=auto_merge_mode,
    )
    if merge_rows:
        logger.info(
            f"  Official auto_merge ({auto_merge_mode}): {len(merge_rows)} candidate pair(s) across {len(merge_groups)} group(s)."
        )

    if auto_merge_mode not in ("none", "suggest") and merge_groups:
        cid_to_rec = {int(r["phy_cid"]): r for r in unit_records}
        merged_members: dict[int, tuple[int, ...]] = {}
        old_to_new_cid: dict[int, int] = {}
        merged_sets_by_rep: dict[int, tuple[int, ...]] = {}
        for g in merge_groups:
            rep = min(g)
            merged_sets_by_rep[rep] = g

        new_records: list[dict[str, Any]] = []
        new_cid = 0
        handled: set[int] = set()
        for r in unit_records:
            old_id = int(r["phy_cid"])
            if old_id in handled:
                continue
            if old_id in merged_sets_by_rep:
                grp = merged_sets_by_rep[old_id]
                for g_id in grp:
                    handled.add(g_id)
                    old_to_new_cid[g_id] = new_cid
                merged_members[new_cid] = grp
                g_recs = [cid_to_rec[g_id] for g_id in grp]
                tot_n = sum(gr["n_spikes"] for gr in g_recs)
                best_rec = max(g_recs, key=lambda gr: gr["n_spikes"])
                new_records.append(
                    {
                        "phy_cid": new_cid,
                        "tetrode": best_rec["tetrode"],
                        "local_label": 1,
                        "phy_chans": list(best_rec["phy_chans"]),
                        "primary_ch": best_rec["primary_ch"],
                        "n_spikes": tot_n,
                        "p2p_uv": best_rec["p2p_uv"],
                        "snr": best_rec["snr"],
                        "isi_violation_rate": best_rec["isi_violation_rate"],
                        "auto_qc": "mua",
                        "group": "mua" if apply_auto_groups else "unsorted",
                    }
                )
                new_cid += 1
            elif any(old_id in g for g in merge_groups):
                continue
            else:
                handled.add(old_id)
                old_to_new_cid[old_id] = new_cid
                r_copy = dict(r)
                r_copy["phy_cid"] = new_cid
                new_records.append(r_copy)
                new_cid += 1

        lut = np.zeros(len(unit_records), dtype=np.int32)
        for o_id, n_id in old_to_new_cid.items():
            lut[o_id] = n_id
        phy_spike_clusters = lut[phy_spike_clusters]
        unit_records = new_records
        for mr in merge_rows:
            mr["status"] = "merged"

        with open(staging_dir / "auto_merge_log.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "auto_merge_mode": auto_merge_mode,
                    "merged_groups": [list(g) for g in merge_groups],
                    "n_units_before": len(lut),
                    "n_units_after": len(unit_records),
                },
                f,
                indent=2,
            )

        sa = build_official_sorting_analyzer(
            spike_times=spike_times,
            phy_spike_clusters=phy_spike_clusters,
            sorted_tetrode_ids=sorted_tetrode_ids,
            sorted_local_indices=sorted_local_indices,
            unit_records=unit_records,
            temp_buffer_dir=temp_buffer_dir,
            n_channels=n_channels_eff,
            n_pts=num_points_wave,
            effective_pre_thr=effective_pre_thr,
            sampling_rate=eff_fs,
            n_total_samples=n_total_samples,
            probegroup=probegroup,
            channel_shanks=channel_shanks,
            sa_max_waveforms_per_unit=sa_wf_max,
            random_seed=random_seed,
            staging_dir=staging_dir,
            channel_noise_levels_uv=channel_noise_levels_uv,
            spike_amplitudes_signed_uv=spike_amplitudes_signed_uv,
            save_outputs=False,
        )

    n_units = len(unit_records)
    qm_df = apply_official_qc_labels(
        sa=sa,
        unit_records=unit_records,
        curation_method=curation_method,
        qc_preset=qc_preset,
        qc_max_isi=qc_max_isi,
        qc_max_amp_cutoff=qc_max_amp_cutoff,
        qc_min_presence=qc_min_presence,
        qc_min_snr=qc_min_snr,
        curation_thresholds_file=curation_thresholds_file,
        unitrefine_noise_model=unitrefine_noise_model,
        unitrefine_sua_mua_model=unitrefine_sua_mua_model,
        apply_auto_groups=apply_auto_groups,
    )
    save_official_sorting_analyzer(sa, staging_dir=staging_dir)

    phy_publish_dir = staging_dir / "phy_publish"
    logger.info("  Exporting Phy dataset via official `spikeinterface.exporters.export_to_phy`...")
    se.export_to_phy(
        sa,
        output_folder=phy_publish_dir,
        compute_pc_features=False,
        compute_amplitudes=False,
        add_waveforms=use_si_phy_waveforms,
        copy_binary=False,
        use_relative_path=True,
        remove_if_exists=True,
        additional_properties=["tetrode", "snr", "p2p_uv", "auto_qc"],
    )
    tm_df = sa.get_extension("template_metrics").get_data()
    del sa
    trim_process_memory()

    # Step 6: Augment official Phy folder with zero-scaled physical uV amplitudes, 12D PC features & reports
    if not use_si_phy_waveforms:
        logger.info(f"  Streaming 100% waveforms ({n_total:,} spikes) to Phy subset...")
        _stream_100pct_phy_waveforms(
            phy_dir=phy_publish_dir,
            sorted_tetrode_ids=sorted_tetrode_ids,
            sorted_local_indices=sorted_local_indices,
            active_tetrodes=active_tetrodes,
            temp_buffer_dir=temp_buffer_dir,
            tetrode_global_starts=tetrode_global_starts,
            tetrode_event_counts=tetrode_event_counts,
            orig_to_new_order=orig_to_new_order,
            n_total=n_total,
            n_pts=num_points_wave,
            save_raw_copy=save_full_waveforms,
            tetrode_ch_table=tetrode_ch_table,
        )
    elif save_full_waveforms:
        raw_mmap = np.lib.format.open_memmap(
            phy_publish_dir / "raw_waveforms.npy",
            mode="w+",
            dtype=np.float32,
            shape=(n_total, num_points_wave, 4),
        )
        try:
            for t_idx in active_tetrodes:
                wf_path = temp_buffer_dir / f"tetrode_{t_idx:02d}_wf.npy"
                if not wf_path.exists():
                    continue
                wf_k = np.load(wf_path, mmap_mode="r")
                try:
                    n_k = tetrode_event_counts[t_idx]
                    start_g = tetrode_global_starts[t_idx]
                    dest_idx = orig_to_new_order[start_g : start_g + n_k]
                    for c_s in range(0, n_k, 50000):
                        c_e = min(c_s + 50000, n_k)
                        raw_mmap[dest_idx[c_s:c_e]] = wf_k[c_s:c_e]
                finally:
                    close_mmap_safely(wf_k)
                    del wf_k
        finally:
            close_mmap_safely(raw_mmap)
            del raw_mmap

    # Unlink waveform temp memmaps now that SA & Phy subsets are materialized
    for t_idx in active_tetrodes:
        wf_path = temp_buffer_dir / f"tetrode_{t_idx:02d}_wf.npy"
        if wf_path.exists():
            wf_path.unlink()

    # Stream 12D PC features (N_total, npca_per_channel, 4)
    logger.info("  Streaming pc_features.npy and pc_feature_ind.npy to Phy bundle...")
    pc_mmap = np.lib.format.open_memmap(
        phy_publish_dir / "pc_features.npy",
        mode="w+",
        dtype=np.float32,
        shape=(n_total, npca_per_channel, 4),
    )
    try:
        for t_idx in active_tetrodes:
            feat_path = temp_buffer_dir / f"tetrode_{t_idx:02d}_feat.npy"
            if not feat_path.exists():
                continue
            feat_k = np.load(feat_path, mmap_mode="r")
            try:
                n_k = tetrode_event_counts[t_idx]
                start_g = tetrode_global_starts[t_idx]
                dest_idx = orig_to_new_order[start_g : start_g + n_k]
                for c_s in range(0, n_k, 50000):
                    c_e = min(c_s + 50000, n_k)
                    pc_mmap[dest_idx[c_s:c_e]] = feat_k[c_s:c_e]
            finally:
                close_mmap_safely(feat_k)
                del feat_k
            feat_path.unlink()
            trim_process_memory()
    finally:
        close_mmap_safely(pc_mmap)
        del pc_mmap
        trim_process_memory()

    pc_feature_ind = np.zeros((n_units, 4), dtype=np.int32)
    for r in unit_records:
        pc_feature_ind[r["phy_cid"], :] = r["phy_chans"]
    np.save(phy_publish_dir / "pc_feature_ind.npy", pc_feature_ind)

    # Zero-scaled physical uV amplitudes + identity whitening + shank map + ProbeInterface JSON
    np.save(phy_publish_dir / "amplitudes.npy", spike_amplitudes_uv[:, np.newaxis])
    np.save(phy_publish_dir / "spike_amplitude_uv.npy", spike_amplitudes_uv)
    whitening_eye = np.eye(n_channels_eff, dtype=np.float32)
    np.save(phy_publish_dir / "whitening_mat.npy", whitening_eye)
    np.save(phy_publish_dir / "whitening_mat_inv.npy", whitening_eye)
    np.save(phy_publish_dir / "channel_shanks.npy", channel_shanks)
    pi.write_probeinterface(phy_publish_dir / "probeinterface_probe.json", probegroup)

    if apply_auto_groups:
        with open(phy_publish_dir / "cluster_group.tsv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f, delimiter="\t")
            writer.writerow(["cluster_id", "group"])
            for r in unit_records:
                writer.writerow([r["phy_cid"], r["group"]])

    # Export official SpikeInterface QC/TM columns as cluster_*.tsv for Phy ClusterView
    for df_src, cols_map in (
        (
            qm_df,
            [
                ("isi_violations_ratio", "cluster_isi_violations_ratio.tsv"),
                ("presence_ratio", "cluster_presence_ratio.tsv"),
                ("amplitude_cutoff", "cluster_amplitude_cutoff.tsv"),
                ("rp_contamination", "cluster_rp_contamination.tsv"),
                ("sliding_rp_violation", "cluster_sliding_rp_violation.tsv"),
            ],
        ),
        (tm_df, [("peak_to_trough_duration", "cluster_peak_to_trough_duration.tsv")]),
    ):
        for col_name, tsv_name in cols_map:
            if df_src is not None and col_name in df_src.columns:
                with open(phy_publish_dir / tsv_name, "w", newline="", encoding="utf-8") as f:
                    w = csv.writer(f, delimiter="\t")
                    w.writerow(["cluster_id", col_name])
                    for cid, val in df_src[col_name].items():
                        w.writerow([int(cid), f"{float(val):.5g}" if np.isfinite(val) else "nan"])

    with open(phy_publish_dir / "auto_merge_suggestions.tsv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(
            [
                "cluster_a", "cluster_b", "tetrode", "preset",
                "cos_sim", "template_diff", "presence_dist_s",
                "n_spikes_a", "n_spikes_b", "status",
            ]
        )
        for mr in merge_rows:
            w.writerow([
                mr["cluster_a"], mr["cluster_b"], mr["tetrode"], mr["preset"],
                mr["cos_sim"], mr["template_diff"], mr["presence_dist_s"],
                mr["n_spikes_a"], mr["n_spikes_b"], mr["status"],
            ])

    # Suite reports & SpikeInterface analyzer folders moved into published Phy root
    for item_name in (
        "spikeinterface_analyzer",
        "spikeinterface_sorting",
        "spikeinterface_quality_metrics.csv",
        "spikeinterface_template_metrics.csv",
        "auto_merge_log.json",
    ):
        src_p = staging_dir / item_name
        if not src_p.exists():
            continue
        dst_p = phy_publish_dir / item_name
        if dst_p.exists():
            shutil.rmtree(dst_p) if dst_p.is_dir() else dst_p.unlink()
        shutil.move(str(src_p), str(dst_p))

    with open(phy_publish_dir / "sorting_summary_table.tsv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["cluster_id", "group", "auto_qc", "n_spikes", "ch", "tetrode", "p2p_uv", "snr", "isi_violation_rate", "firing_rate"])
        for r in unit_records:
            fr_str = (
                f"{r['n_spikes'] / rec_duration_sec:.2f}"
                if (rec_duration_sec is not None and rec_duration_sec > 0)
                else "nan"
            )
            writer.writerow(
                [
                    r["phy_cid"],
                    r["group"],
                    r["auto_qc"],
                    r["n_spikes"],
                    r["primary_ch"],
                    r["tetrode"],
                    f"{r['p2p_uv']:.1f}",
                    f"{r['snr']:.2f}",
                    f"{r['isi_violation_rate']:.4f}",
                    fr_str,
                ]
            )

    with open(phy_publish_dir / "alignment_diagnostics.tsv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="\t")
        diag_cols = [
            "tetrode",
            "online_car_group",
            "wire_mad_uv",
            "n_events",
            "n_active",
            "n_noise",
            "n_amp_artifacts",
            "n_sync_artifacts",
            "n_dup_peeled",
            "before_trough_median",
            "before_trough_iqr",
            "before_trough_p05",
            "before_trough_p95",
            "after_stage1_trough_median",
            "after_stage1_trough_iqr",
            "final_unit_template_trough_min",
            "final_unit_template_trough_max",
        ]
        writer.writerow(diag_cols)
        for d in alignment_diag_rows:
            writer.writerow([d[col] for col in diag_cols])

    session_metadata = {
        "pipeline_script": "sort_tetrode_snippets_ms5_aligned.py",
        "timestamp": datetime.now().isoformat(),
        "input_plx": str(plx_path),
        "plx_version": plx_version,
        "sampling_frequency_hz": sampling_rate,
        "spike_timestamp_rate_hz": eff_fs,
        "clock_ratio": clock_ratio,
        "recording_duration_sec": rec_duration_sec,
        "recording_duration_source": dur_source,
        "num_points_wave": num_points_wave,
        "num_points_pre_thr": num_points_pre_thr,
        "align_target_sample": target_sample,
        "effective_pre_thr": effective_pre_thr,
        "parameters": {
            "n_channels": n_channels,
            "tetrodes": sorted(selected_tetrodes),
            "tetrode_channel_groups": tetrode_groups,
            "probe_file": probe_file,
            "channel_groups": channel_groups,
            "channel_index_base": channel_index_base,
            "probe_pitch_um": probe_pitch,
            "npca_per_channel": npca_per_channel,
            "npca_per_subdivision": npca_per_subdivision,
            "detect_threshold_sigma": detect_threshold_sigma,
            "min_amplitude_uv": min_amplitude_uv,
            "detect_sign": detect_sign,
            "subtract_baseline": subtract_baseline,
            "tolerance_samples": tolerance_samples,
            "apply_car": apply_car,
            "car_operator": car_operator,
            "online_car_groups": online_car_groups,
            "online_car_groups_resolved": car_groups_list,
            "block_duration_sec": block_duration_sec,
            "classifier_max_snippets": classifier_max_snippets,
            "scheme3_memory_blocks": scheme3_memory_blocks,
            "large_cluster_classifier": large_cluster_classifier,
            "normalize_wires": normalize_wires,
            "run_stage1_spline_alignment": run_stage1,
            "run_stage2_ms5_alignment": run_stage2,
            "align_search_left": align_search_left,
            "align_search_right": align_search_right,
            "align_oversample": align_oversample,
            "edge_pad_mode": edge_pad_mode,
            "max_template_shift": max_template_shift,
            "waveform_samples_per_cluster": "all" if export_all_waveforms else waveform_samples_per_cluster,
            "all_waveforms": export_all_waveforms,
            "apply_auto_groups": apply_auto_groups,
            "max_cluster_samples": max_cluster_samples,
            "random_seed": random_seed,
            "cluster_engine": cluster_engine,
            "feature_window_ms": feature_window_ms,
            "artifact_mad_sigma": artifact_mad_sigma,
            "artifact_max_uv": artifact_max_uv,
            "remove_sync_artifacts": remove_sync_artifacts,
            "sync_window_ms": sync_window_ms,
            "sync_min_tetrodes": sync_min_tetrodes,
            "remove_duplicated_spikes": remove_duplicated_spikes,
            "duplicate_censored_ms": duplicate_censored_ms,
            "auto_merge_mode": auto_merge_mode,
            "curation_method": curation_method,
            "qc_preset": qc_preset,
        },
        "sorting_summary": {
            "total_events": n_total,
            "n_units_detected": n_units,
            "n_auto_merge_suggestions": len(merge_rows),
            "auto_qc_counts": {
                lbl: sum(1 for r in unit_records if r["auto_qc"] == lbl)
                for lbl in sorted({str(r["auto_qc"]) for r in unit_records})
            },
            "initial_groups_assigned": {
                grp: sum(1 for r in unit_records if r["group"] == grp)
                for grp in ("good", "mua", "unsorted", "noise")
            },
        },
    }
    with open(phy_publish_dir / "sorting_metadata.json", "w", encoding="utf-8") as f:
        json.dump(session_metadata, f, indent=2)

    shutil.rmtree(temp_buffer_dir, ignore_errors=True)

    # Flush logger and copy log before atomic verify + publish
    log_path = staging_dir / "sorting_pipeline.log"
    for h in list(logger.handlers):
        h.flush()
    if log_path.exists():
        shutil.copy2(log_path, phy_publish_dir / "sorting_pipeline.log")

    logger.info("  Step 7: Verifying Phy bundle via `phylib.io.model.load_model` in isolated subprocess...")
    verify_phy_in_subprocess(
        phy_dir=phy_publish_dir,
        expected_spikes=n_total,
        expected_units=n_units,
        has_pc=True,
    )

    for h in list(logger.handlers):
        h.close()
    logger.handlers.clear()

    if target_output_dir.exists():
        shutil.rmtree(target_output_dir)
    shutil.move(str(phy_publish_dir), str(target_output_dir))
    shutil.rmtree(staging_dir, ignore_errors=True)

    elapsed = time.time() - t_start
    print(
        f"[Aligned MS5] Complete in {elapsed:.1f}s ({elapsed / 60:.1f} min) | "
        f"{n_total:,} events across {n_units} clusters -> {target_output_dir}"
    )
    return target_output_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Aligned General-Purpose Tetrode Snippet Sorting (CubicSpline + Official MS5 Scheme 1 + SpikeInterface).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data-path", type=str, required=True, help="Path to Plexon .plx snippet file.")
    parser.add_argument("--output-dir", type=str, default="./tetrode_ms5_aligned_results", help="Output Phy directory.")
    parser.add_argument("--n-channels", type=int, default=64, help="Total channels (multiple of 4).")
    parser.add_argument("--tetrodes", type=str, default=None, help="Optional 1-indexed tetrode subset (e.g. '1,2' or '1-4').")
    parser.add_argument("--probe-pitch", type=float, default=25.0, help="Nominal contact pitch in um for ProbeInterface/Phy layout.")
    parser.add_argument("--npca-per-channel", type=int, default=3, help="PCA components per wire (3*4 = 12D features per tetrode).")
    parser.add_argument("--npca-per-subdivision", type=int, default=10, help="PCA components per MountainSort5 Isosplit6 subdivision.")
    parser.add_argument("--detect-threshold-sigma", type=float, default=0.0, help="MAD noise multiple gating active spikes (>0 routes sub-threshold to per-tetrode Cluster 0 Noise).")
    parser.add_argument("--min-amplitude-uv", type=float, default=None, help="Explicit minimum peak-to-peak uV threshold (overrides --detect-threshold-sigma).")
    parser.add_argument("--detect-sign", type=int, default=-1, choices=[-1, 0, 1], help="Spike detection polarity (-1 negative trough, 0 bidirectional |v|, 1 positive peak).")
    parser.add_argument("--waveform-samples-per-cluster", type=int, default=500, help="Waveforms sampled per cluster for SortingAnalyzer/Phy (<=0 exports 100%%).")
    parser.add_argument("--all-waveforms", action="store_true", default=False, help="Export 100%% of waveforms into _phy_spikes_subset without subsampling.")
    parser.add_argument("--align-target-sample", type=int, default=None, help="Aligned trough sample index (default: auto PreThr + 1, i.e., 17 on 56-pt PLX).")
    parser.add_argument("--align-search-left", type=int, default=4, help="Samples left of PreThr searched for primary trough.")
    parser.add_argument("--align-search-right", type=int, default=8, help="Samples right of PreThr searched for primary trough (avoids late burst spikes).")
    parser.add_argument("--align-oversample", type=int, default=5, help="CubicSpline sub-sample oversampling factor (5 -> 0.2 sample resolution).")
    parser.add_argument("--edge-pad-mode", type=str, default="taper", choices=["taper", "edge", "roll", "zero"], help="Boundary fill mode when alignment shifts waveform endpoints.")
    parser.add_argument("--max-template-shift", type=int, default=6, help="Maximum Stage-2 MS5 template/peak shift in samples.")
    parser.add_argument("--skip-alignment", action="store_true", default=False, help="Disable both Stage-1 spline alignment and Stage-2 MS5 template alignment.")
    parser.add_argument("--skip-stage1-alignment", action="store_true", default=False, help="Skip Stage-1 spline alignment while keeping Stage-2 MS5 alignment.")
    parser.add_argument("--save-full-waveforms", action="store_true", default=False, help="Also save 100%% waveforms in microvolts to raw_waveforms.npy.")
    parser.add_argument("--apply-auto-groups", action=argparse.BooleanOptionalAction, default=True, help="Write automated good/mua/noise groups to cluster_group.tsv.")
    parser.add_argument("--subtract-baseline", action=argparse.BooleanOptionalAction, default=True, help="Zero per-waveform pre-trigger baseline median (0..PreThr).")
    parser.add_argument("--recording-duration-sec", type=float, default=None, help="Explicit recording duration in seconds if absent from file streams.")
    parser.add_argument("--tolerance-samples", type=int, default=6, help="Plan A temporal window in ticks merging 4-wire triggers (100%% retention).")
    parser.add_argument("--apply-car", action=argparse.BooleanOptionalAction, default=False, help="Apply optional intra-tetrode 4-wire CAR/CMR via SpikeInterface (default False).")
    parser.add_argument("--car-operator", type=str, default="median", choices=["median", "average"], help="CAR/CMR operator when --apply-car is enabled.")
    parser.add_argument("--online-car-groups", type=str, default=None, help="Declare 1-indexed online CAR channel groups used prior to snippet capture (e.g. '1-32;33-64').")
    parser.add_argument("--block-duration-sec", type=float, default=1800.0, help="MS5 Scheme 3 drift-tracking block length in seconds (0 disables chunking -> single-block Scheme 1/2).")
    parser.add_argument("--classifier-max-snippets", type=int, default=200, help="Max prototype snippets per unit fed to official MS5 SnippetClassifier (Scheme 3 tracking & --large-cluster-classifier ms5).")
    parser.add_argument("--scheme3-memory-blocks", type=int, default=1, help="Blocks to retain last-seen unit prototypes in Scheme 3 SnippetClassifier (1 = exact official MS5 previous-block-only; >1 = bounded persistence across silent/unsplit blocks; 0 = unlimited).")
    parser.add_argument("--large-cluster-classifier", type=str, default="knn", choices=["knn", "ms5"], help="Classifier extending isosplit6 labels when block spikes exceed --max-cluster-samples ('knn': density-proportional 5000-proto 12D BLAS-KNN; 'ms5': official MS5 SnippetClassifier).")
    parser.add_argument("--normalize-wires", action=argparse.BooleanOptionalAction, default=True, help="Divide each wire by its pre-trigger baseline MAD inside clustering feature space only (Phy stays uV).")
    parser.add_argument("--max-cluster-samples", type=int, default=300000, help="Max spikes clustered natively by isosplit6 before large-cluster classifier extension.")
    parser.add_argument("--max-threads", type=int, default=None, help="Maximum BLAS/OpenMP/KNN threads.")
    parser.add_argument("--random-seed", type=int, default=42, help="Random seed for reproducible uniform waveform sampling.")
    parser.add_argument("--probe-file", type=str, default=None, help="Optional official ProbeInterface .json or .prb file defining custom tetrode channel groups.")
    parser.add_argument("--channel-groups", type=str, default=None, help="Optional custom tetrode channel groups e.g. '1,2,4,5;0,3,6,7'.")
    parser.add_argument("--channel-index-base", type=int, default=0, choices=[0, 1], help="Channel index base for --channel-groups (0 for 0-based, 1 for Plexon 1-based).")
    parser.add_argument("--cluster-engine", type=str, default="isosplit6", choices=["isosplit6", "klustakwik", "hdbscan", "waveclus3_spc"], help="Zero-MATLAB clustering backend.")
    parser.add_argument("--kk-min-clusters", type=int, default=2, help="KlustaKwik MinClusters.")
    parser.add_argument("--kk-max-clusters", type=int, default=16, help="KlustaKwik MaxClusters.")
    parser.add_argument("--kk-penalty-k-log-n", type=float, default=1.0, help="KlustaKwik PenaltyKLogN BIC penalty.")
    parser.add_argument("--hdbscan-min-cluster-size", type=int, default=30, help="HDBSCAN min_cluster_size (-1 noise halo -> Cluster 0 Noise).")
    parser.add_argument("--hdbscan-min-samples", type=int, default=None, help="HDBSCAN min_samples (None = min_cluster_size).")
    parser.add_argument("--wc-features", type=str, default="wav", choices=["wav", "pca"], help="Wave_clus 3.0 SPC feature space ('wav' Haar+KS or 'pca').")
    parser.add_argument("--wc-max-spk", type=int, default=15000, help="Wave_clus 3.0 SPC Monte-Carlo max_spk subsample size.")
    parser.add_argument("--wc-min-clus", type=int, default=20, help="Wave_clus 3.0 SPC minimum cluster size.")
    parser.add_argument("--wc-template-type", type=str, default="center", choices=["center", "nn", "mahal", "ml"], help="Wave_clus 3.0 force_membership template matcher.")
    parser.add_argument("--feature-window-ms", type=str, default="-0.25,0.65", help="Core waveform window around aligned trough in ms for clustering PCA/Wavelet ('none' = full snippet).")
    parser.add_argument("--artifact-mad-sigma", type=float, default=12.0, help="Extreme peak amplitude MAD multiple (with >=500 uV floor) routed to Cluster 0 Noise before PCA (<=0 disables).")
    parser.add_argument("--artifact-max-uv", type=float, default=None, help="Explicit hard peak uV ceiling above which clips route to Cluster 0 Noise before PCA.")
    parser.add_argument("--remove-sync-artifacts", action=argparse.BooleanOptionalAction, default=False, help="Isolate cross-tetrode synchronous chewing/motion artifacts -> Cluster 0 Noise (OFF by default to protect SWR bursts).")
    parser.add_argument("--sync-window-ms", type=float, default=0.5, help="Coincidence window in ms for --remove-sync-artifacts.")
    parser.add_argument("--sync-min-tetrodes", type=int, default=4, help="Minimum distinct tetrodes firing within --sync-window-ms to flag as sync artifact.")
    parser.add_argument("--remove-duplicated-spikes", action=argparse.BooleanOptionalAction, default=False, help="Route intra-unit <0.3 ms duplicate triggers via official SI find_duplicated_spikes -> Cluster 0 Noise.")
    parser.add_argument("--duplicate-censored-ms", type=float, default=0.3, help="Refractory duplicate window in ms when --remove-duplicated-spikes is enabled.")
    parser.add_argument("--auto-merge-mode", type=str, default="suggest", choices=["suggest", "none", "temporal_splits", "similarity_correlograms", "x_contaminations", "both"], help="Official SI compute_merge_unit_groups mode ('suggest' exports auto_merge_suggestions.tsv for Phy Alt+P).")
    parser.add_argument("--curation-method", type=str, default="bombcell", choices=["bombcell", "threshold", "unitrefine", "none"], help="Official SI automated QC labeler.")
    parser.add_argument("--qc-preset", type=str, default="allen", choices=["allen", "ibl", "custom"], help="Threshold preset when --curation-method threshold is active.")
    parser.add_argument("--qc-max-isi", type=float, default=0.5, help="Max ISI violations ratio for custom threshold QC.")
    parser.add_argument("--qc-max-amp-cutoff", type=float, default=0.1, help="Max amplitude cutoff for custom threshold QC.")
    parser.add_argument("--qc-min-presence", type=float, default=0.9, help="Min presence ratio for custom threshold QC.")
    parser.add_argument("--qc-min-snr", type=float, default=2.5, help="Min SNR for custom threshold QC.")
    parser.add_argument("--curation-thresholds-file", type=str, default=None, help="Optional JSON thresholds file for official SI Bombcell/Threshold curation.")
    parser.add_argument("--unitrefine-noise-model", type=str, default=None, help="HuggingFace repo/path for official SI UnitRefine noise/neural model.")
    parser.add_argument("--unitrefine-sua-mua-model", type=str, default=None, help="HuggingFace repo/path for official SI UnitRefine SUA/MUA model.")

    args = parser.parse_args()
    try:
        sort_tetrode_spikes_ms5_aligned(
            plx_path=args.data_path,
            output_dir=args.output_dir,
            n_channels=args.n_channels,
            tetrodes_spec=args.tetrodes,
            probe_pitch=args.probe_pitch,
            npca_per_channel=args.npca_per_channel,
            npca_per_subdivision=args.npca_per_subdivision,
            detect_threshold_sigma=args.detect_threshold_sigma,
            min_amplitude_uv=args.min_amplitude_uv,
            detect_sign=args.detect_sign,
            waveform_samples_per_cluster=args.waveform_samples_per_cluster,
            all_waveforms=args.all_waveforms,
            skip_alignment=args.skip_alignment,
            skip_stage1_alignment=args.skip_stage1_alignment,
            align_target_sample=args.align_target_sample,
            align_search_left=args.align_search_left,
            align_search_right=args.align_search_right,
            align_oversample=args.align_oversample,
            edge_pad_mode=args.edge_pad_mode,
            max_template_shift=args.max_template_shift,
            save_full_waveforms=args.save_full_waveforms,
            apply_auto_groups=args.apply_auto_groups,
            subtract_baseline=args.subtract_baseline,
            recording_duration_sec=args.recording_duration_sec,
            tolerance_samples=args.tolerance_samples,
            apply_car=args.apply_car,
            car_operator=args.car_operator,
            online_car_groups=args.online_car_groups,
            block_duration_sec=args.block_duration_sec,
            classifier_max_snippets=args.classifier_max_snippets,
            scheme3_memory_blocks=args.scheme3_memory_blocks,
            large_cluster_classifier=args.large_cluster_classifier,
            normalize_wires=args.normalize_wires,
            max_cluster_samples=args.max_cluster_samples,
            max_threads=args.max_threads,
            random_seed=args.random_seed,
            probe_file=args.probe_file,
            channel_groups=args.channel_groups,
            channel_index_base=args.channel_index_base,
            cluster_engine=args.cluster_engine,
            kk_min_clusters=args.kk_min_clusters,
            kk_max_clusters=args.kk_max_clusters,
            kk_penalty_k_log_n=args.kk_penalty_k_log_n,
            hdbscan_min_cluster_size=args.hdbscan_min_cluster_size,
            hdbscan_min_samples=args.hdbscan_min_samples,
            wc_features=args.wc_features,
            wc_max_spk=args.wc_max_spk,
            wc_min_clus=args.wc_min_clus,
            wc_template_type=args.wc_template_type,
            feature_window_ms=args.feature_window_ms,
            artifact_mad_sigma=args.artifact_mad_sigma,
            artifact_max_uv=args.artifact_max_uv,
            remove_sync_artifacts=args.remove_sync_artifacts,
            sync_window_ms=args.sync_window_ms,
            sync_min_tetrodes=args.sync_min_tetrodes,
            remove_duplicated_spikes=args.remove_duplicated_spikes,
            duplicate_censored_ms=args.duplicate_censored_ms,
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
        )
    except Exception as exc:
        logger.error(f"Fatal unhandled pipeline error: {exc}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
