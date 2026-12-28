"""Standalone Phy dataset loader (live controller or disk) + Clusterless & behavior parsers."""

from __future__ import annotations

import ast
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .base import BehaviorAttachments, CuratedDataset, ExportOptions, SessionMetadata

logger = logging.getLogger("phy.plugins.invivo_export.loader")

_TRIAL_EVENT_COLUMNS: tuple[str, ...] = (
    "block_trial_id",
    "task_type",
    "correct",
    "iti_sec",
    "sample_begin",
    "sample_reward",
    "sample_end",
    "choice_begin",
    "choice_reward",
    "choice_end",
)


def prefill_session_metadata(phy_dir: Path) -> tuple[SessionMetadata, dict[str, Any] | None]:
    """Read sibling `run_manifest.json` or `sorting_metadata.json` to prefill metadata."""
    meta = SessionMetadata(session_id=phy_dir.parent.name or "unknown_session")
    manifest: dict[str, Any] | None = None
    for cand in (
        phy_dir.parent / "run_manifest.json",
        phy_dir / "run_manifest.json",
        phy_dir.parent / "sorting_metadata.json",
    ):
        if cand.is_file():
            try:
                manifest = json.loads(cand.read_text(encoding="utf-8"))
                break
            except Exception as exc:
                logger.debug(f"Failed to parse manifest {cand}: {exc}")

    if manifest:
        meta.subject_id = str(manifest.get("subject_id") or meta.subject_id)
        meta.session_id = str(manifest.get("session_id") or meta.session_id)
        meta.lab_name = str(manifest.get("lab_name") or meta.lab_name)
        meta.experimenter = str(manifest.get("experimenter") or meta.experimenter)
        meta.brain_region = str(manifest.get("brain_region") or meta.brain_region)
        meta.species = str(manifest.get("species") or meta.species)
        if manifest.get("session_datetime"):
            meta.session_start_time = str(manifest["session_datetime"])
        elif manifest.get("timestamp"):
            meta.session_start_time = str(manifest["timestamp"])
    return meta, manifest


def parse_dlc_csv(path: Path, fps: float = 30.0) -> dict[str, Any]:
    """Load a DeepLabCut 3-row MultiIndex CSV (`scorer / bodypart / coords`)."""
    if fps <= 0:
        raise ValueError(f"dlc_fps must be positive, got {fps}")
    df = pd.read_csv(path, header=[0, 1, 2], index_col=0)
    bodyparts: list[str] = []
    for bp in df.columns.get_level_values(1):
        s = str(bp)
        if s not in bodyparts:
            bodyparts.append(s)

    coords: dict[str, np.ndarray] = {}
    for bp in bodyparts:
        arr = np.column_stack(
            [
                df.xs((bp, "x"), level=[1, 2], axis=1).iloc[:, 0].to_numpy(dtype=np.float64),
                df.xs((bp, "y"), level=[1, 2], axis=1).iloc[:, 0].to_numpy(dtype=np.float64),
                df.xs((bp, "likelihood"), level=[1, 2], axis=1).iloc[:, 0].to_numpy(dtype=np.float64),
            ]
        )
        coords[bp] = arr
    timestamps_sec = np.arange(len(df), dtype=np.float64) / float(fps)
    return {
        "file_path": str(path),
        "fps_hz": float(fps),
        "timestamps_sec": timestamps_sec,
        "bodyparts": bodyparts,
        "coords": coords,
    }


def parse_trial_events_csv(path: Path) -> pd.DataFrame:
    """Load either the lab 10-col headerless trial CSV (`Dat_data_m.csv`) or a headered CSV/TSV."""
    sep = "\t" if path.suffix.lower() == ".tsv" else ","
    probe_df = pd.read_csv(path, sep=sep, header=None, nrows=2)
    first_row_numeric = True
    for val in probe_df.iloc[0]:
        try:
            float(val)
        except (TypeError, ValueError):
            first_row_numeric = False
            break

    if first_row_numeric and probe_df.shape[1] == len(_TRIAL_EVENT_COLUMNS):
        df = pd.read_csv(path, sep=sep, header=None, names=list(_TRIAL_EVENT_COLUMNS))
    else:
        df = pd.read_csv(path, sep=sep)

    if "start_time" not in df.columns and "sample_begin" in df.columns:
        df["start_time"] = pd.to_numeric(df["sample_begin"], errors="coerce")
    if "stop_time" not in df.columns and "choice_end" in df.columns:
        df["stop_time"] = pd.to_numeric(df["choice_end"], errors="coerce")
    return df


def parse_ttl_events_csv(path: Path) -> pd.DataFrame:
    """Load generic TTL / event timestamps CSV or TSV."""
    sep = "\t" if path.suffix.lower() == ".tsv" else ","
    return pd.read_csv(path, sep=sep)


def load_behavior_attachments(beh: BehaviorAttachments) -> dict[str, Any]:
    """Parse optional external behavior/TTL files when provided."""
    out: dict[str, Any] = {}
    if beh.dlc_csv:
        p = Path(beh.dlc_csv)
        if not p.is_file():
            raise FileNotFoundError(f"DLC CSV not found: {p}")
        out["dlc"] = parse_dlc_csv(p, fps=float(beh.dlc_fps))
    if beh.trial_events_csv:
        p = Path(beh.trial_events_csv)
        if not p.is_file():
            raise FileNotFoundError(f"Trial events CSV not found: {p}")
        out["trials"] = parse_trial_events_csv(p)
    if beh.ttl_events_csv:
        p = Path(beh.ttl_events_csv)
        if not p.is_file():
            raise FileNotFoundError(f"TTL events CSV not found: {p}")
        out["ttl"] = parse_ttl_events_csv(p)
    return out


def compute_acg_and_isi(
    times_sec: np.ndarray,
    window_ms: float = 100.0,
    bin_ms: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute symmetric ACG (`[-W/2, +W/2]`) and positive ISI (`[0, W]`) histograms."""
    t = np.sort(np.asarray(times_sec, dtype=np.float64))
    n_acg_bins = max(2, int(round(window_ms / bin_ms)))
    if n_acg_bins % 2 == 0:
        n_acg_bins += 1
    half_ms = 0.5 * n_acg_bins * bin_ms
    acg_edges_ms = np.linspace(-half_ms, half_ms, n_acg_bins + 1)
    acg_centers_ms = 0.5 * (acg_edges_ms[:-1] + acg_edges_ms[1:])

    isi_edges_ms = np.arange(0.0, window_ms + bin_ms * 0.5, bin_ms)
    isi_centers_ms = 0.5 * (isi_edges_ms[:-1] + isi_edges_ms[1:])

    acg_counts = np.zeros(n_acg_bins, dtype=np.int64)
    isi_counts = np.zeros(len(isi_centers_ms), dtype=np.int64)
    if len(t) < 2:
        return acg_counts, acg_centers_ms, isi_counts, isi_centers_ms

    # ISI
    isis_ms = np.diff(t) * 1000.0
    isi_counts, _ = np.histogram(isis_ms, bins=isi_edges_ms)

    # Exact fast ACG via sliding shift window (cap at 50k spikes for O(N) GUI responsiveness)
    if len(t) > 50000:
        t_sub = t[:50000]
    else:
        t_sub = t
    half_sec = half_ms / 1000.0
    diffs_list: list[np.ndarray] = []
    shift = 1
    n = len(t_sub)
    while shift < n:
        dt = t_sub[shift:] - t_sub[:-shift]
        mask = dt <= half_sec
        if not np.any(mask):
            break
        diffs_list.append(dt[mask] * 1000.0)
        shift += 1
    if diffs_list:
        pos_diffs = np.concatenate(diffs_list)
        all_diffs = np.concatenate([-pos_diffs, pos_diffs])
        acg_counts, _ = np.histogram(all_diffs, bins=acg_edges_ms)
    return acg_counts, acg_centers_ms, isi_counts, isi_centers_ms


def _parse_params_py(params_path: Path) -> dict[str, Any]:
    """Safely parse Phy `params.py` assignments without arbitrary code execution."""
    out: dict[str, Any] = {}
    tree = ast.parse(params_path.read_text(encoding="utf-8"), filename=str(params_path))
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                out[node.targets[0].id] = ast.literal_eval(node.value)
            except (ValueError, SyntaxError):
                pass
    return out


def _resolve_raw_dat_path(phy_dir: Path, params: dict[str, Any]) -> Path | None:
    dat_spec = params.get("dat_path")
    if isinstance(dat_spec, (list, tuple)) and dat_spec:
        dat_spec = dat_spec[0]
    if not dat_spec or not isinstance(dat_spec, str):
        return None
    p = Path(dat_spec)
    if not p.is_absolute():
        p = (phy_dir / p).resolve()
    return p if p.is_file() else None


def _read_optional_tsv(path: Path) -> pd.DataFrame | None:
    if not path.is_file():
        return None
    try:
        return pd.read_csv(path, sep="\t")
    except Exception:
        return None


def _extract_waveforms_from_raw(
    dat_path: Path,
    dtype_str: str,
    n_channels_dat: int,
    channel_map: np.ndarray,
    spike_samples: np.ndarray,
    n_pre: int = 20,
    n_post: int = 40,
    gain_to_uV: float = 1.0,
) -> np.ndarray:
    """Read `(M, T, C)` raw waveforms for a small sampled subset of spikes."""
    dtype = np.dtype(dtype_str)
    itemsize = dtype.itemsize
    n_total_samples = dat_path.stat().st_size // (itemsize * n_channels_dat)
    mm = np.memmap(dat_path, dtype=dtype, mode="r", shape=(n_total_samples, n_channels_dat))
    try:
        win = n_pre + n_post
        out = np.zeros((len(spike_samples), win, len(channel_map)), dtype=np.float32)
        for i, s in enumerate(spike_samples):
            s_int = int(s)
            start = s_int - n_pre
            end = s_int + n_post
            if start >= 0 and end <= n_total_samples:
                out[i] = mm[start:end, channel_map].astype(np.float32) * float(gain_to_uV)
            else:
                lo = max(0, start)
                hi = min(n_total_samples, end)
                if hi > lo:
                    out[i, (lo - start) : (hi - start), :] = (
                        mm[lo:hi, channel_map].astype(np.float32) * float(gain_to_uV)
                    )
        return out
    finally:
        del mm


def extract_clusterless_marks(
    phy_dir: Path,
    model: Any | None,
    params: dict[str, Any],
    spike_samples: np.ndarray,
    spike_clusters: np.ndarray,
    sample_rate: float,
    channel_map: np.ndarray,
    channel_shanks: np.ndarray,
    keep_all_events: bool,
    selected_spike_mask: np.ndarray,
    batch_size: int = 50000,
) -> dict[int, dict[str, Any]]:
    """Extract per-shank Tetrode 4-ch peak amplitude marks (`[N_s, C_s]`, Deng et al. 2015)."""
    mask = np.ones(len(spike_samples), dtype=bool) if keep_all_events else selected_spike_mask
    idx_keep = np.flatnonzero(mask)
    samples_keep = spike_samples[idx_keep]
    times_keep = samples_keep.astype(np.float64) / float(sample_rate)
    clusters_keep = spike_clusters[idx_keep]

    gain_uV = float(params.get("gain_to_uV", 1.0) or 1.0)
    raw_wfs_path = phy_dir / "raw_waveforms.npy"
    dat_path = _resolve_raw_dat_path(phy_dir, params)
    n_ch_dat = int(params.get("n_channels_dat", len(channel_map)))
    dtype_str = str(params.get("dtype", "int16"))

    marks_all: np.ndarray | None = None
    source_desc = "templates_x_amplitudes"

    if raw_wfs_path.is_file():
        rw = np.load(raw_wfs_path, mmap_mode="r")
        if rw.shape[0] == len(spike_samples):
            marks_all = np.zeros((len(idx_keep), rw.shape[2]), dtype=np.float32)
            for s0 in range(0, len(idx_keep), batch_size):
                sub_idx = idx_keep[s0 : s0 + batch_size]
                chunk = np.asarray(rw[sub_idx], dtype=np.float32)
                marks_all[s0 : s0 + len(sub_idx)] = np.max(np.abs(chunk), axis=1)
            source_desc = "raw_waveforms.npy"
            del rw

    if marks_all is None and dat_path is not None:
        dtype = np.dtype(dtype_str)
        n_total = dat_path.stat().st_size // (dtype.itemsize * n_ch_dat)
        mm = np.memmap(dat_path, dtype=dtype, mode="r", shape=(n_total, n_ch_dat))
        try:
            marks_all = np.zeros((len(idx_keep), len(channel_map)), dtype=np.float32)
            n_pre, n_post = 12, 20
            for i, s in enumerate(samples_keep):
                lo = max(0, int(s) - n_pre)
                hi = min(n_total, int(s) + n_post)
                if hi > lo:
                    seg = mm[lo:hi, channel_map].astype(np.float32) * gain_uV
                    marks_all[i] = np.max(np.abs(seg), axis=0)
            source_desc = "recording.dat"
        finally:
            del mm

    if marks_all is None:
        # Fallback: template spatial profile scaled by per-spike amplitude
        amps_path = phy_dir / "amplitudes.npy"
        tmps_path = phy_dir / "templates.npy"
        stmp_path = phy_dir / "spike_templates.npy"
        amps = np.load(amps_path).reshape(-1) if amps_path.is_file() else np.ones(len(spike_samples), dtype=np.float32)
        marks_all = np.zeros((len(idx_keep), len(channel_map)), dtype=np.float32)
        if tmps_path.is_file() and stmp_path.is_file():
            tmps = np.load(tmps_path)
            stmp = np.load(stmp_path).reshape(-1)
            tmp_peak = np.max(np.abs(tmps), axis=1)  # (K, C)
            marks_all = tmp_peak[stmp[idx_keep]] * amps[idx_keep, None]
        else:
            marks_all[:, 0] = amps[idx_keep]
        source_desc = "templates_x_amplitudes"

    unique_shanks = sorted(set(int(x) for x in channel_shanks))
    per_shank: dict[int, dict[str, Any]] = {}
    for sh in unique_shanks:
        ch_idx = np.flatnonzero(channel_shanks == sh)
        if len(ch_idx) == 0:
            continue
        sh_marks = marks_all[:, ch_idx]
        # Assign spike to shank whose channels carry largest peak amplitude
        best_sh_per_spike = channel_shanks[np.argmax(marks_all, axis=1)]
        sp_mask = best_sh_per_spike == sh
        per_shank[sh] = {
            "shank_id": int(sh),
            "channel_indices": ch_idx.astype(np.int32),
            "channel_ids": channel_map[ch_idx].astype(np.int32),
            "times_sec": times_keep[sp_mask],
            "samples": samples_keep[sp_mask],
            "cluster_ids": clusters_keep[sp_mask],
            "marks_uV": sh_marks[sp_mask],
            "source": source_desc,
        }
    return per_shank


def _build_dataset_common(
    phy_dir: Path,
    params: dict[str, Any],
    sample_rate: float,
    duration_sec: float,
    channel_map: np.ndarray,
    channel_positions: np.ndarray,
    channel_shanks: np.ndarray,
    channel_groups: np.ndarray,
    whitening_mat: np.ndarray | None,
    spike_samples: np.ndarray,
    spike_clusters: np.ndarray,
    spike_templates: np.ndarray,
    amplitudes: np.ndarray,
    unit_table_all: pd.DataFrame,
    templates_arr: np.ndarray | None,
    pc_features_arr: np.ndarray | None,
    pc_feature_ind: np.ndarray | None,
    options: ExportOptions,
    controller: Any | None = None,
    model: Any | None = None,
) -> CuratedDataset:
    """Filter selected units and assemble Tier 1/2/3 payloads safely."""
    selected_groups = set(options.groups)
    unit_table = unit_table_all.copy()
    if "group" not in unit_table.columns:
        unit_table["group"] = "unsorted"
    unit_table["group"] = unit_table["group"].fillna("unsorted").astype(str)

    if options.selected_cluster_ids is not None:
        keep_ids = set(int(c) for c in options.selected_cluster_ids)
        unit_table = unit_table[unit_table["cluster_id"].isin(keep_ids)]
    elif selected_groups:
        unit_table = unit_table[unit_table["group"].isin(selected_groups)]

    unit_table = unit_table.sort_values("cluster_id").reset_index(drop=True)
    unit_ids = [int(c) for c in unit_table["cluster_id"].tolist()]

    # Merge sibling metrics (L_Ratio, IsolationDistance, sorting_summary_table.tsv)
    for aux_name in ("cluster_L_Ratio.tsv", "cluster_IsolationDistance.tsv"):
        aux_df = _read_optional_tsv(phy_dir / aux_name)
        if aux_df is not None and "cluster_id" in aux_df.columns:
            unit_table = unit_table.merge(aux_df, on="cluster_id", how="left", suffixes=("", "_aux"))

    summary_df = _read_optional_tsv(phy_dir.parent / "sorting_summary_table.tsv")
    if summary_df is not None and "cluster_id" in summary_df.columns:
        new_cols = [c for c in summary_df.columns if c not in unit_table.columns]
        if new_cols:
            unit_table = unit_table.merge(summary_df[["cluster_id", *new_cols]], on="cluster_id", how="left")

    spike_times_sec = spike_samples.astype(np.float64) / float(sample_rate)
    if duration_sec <= 0 and len(spike_times_sec) > 0:
        duration_sec = float(np.max(spike_times_sec))

    # Build unit_spike_indices once
    unit_spike_indices: dict[int, np.ndarray] = {}
    keep_spike_mask = np.zeros(len(spike_clusters), dtype=bool)
    for uid in unit_ids:
        idx = np.flatnonzero(spike_clusters == uid)
        unit_spike_indices[uid] = idx
        keep_spike_mask[idx] = True

    # Ensure firing_rate and n_spikes exist on unit_table
    if "n_spikes" not in unit_table.columns:
        unit_table["n_spikes"] = [len(unit_spike_indices[uid]) for uid in unit_ids]
    if "fr" not in unit_table.columns and "firing_rate" not in unit_table.columns:
        denom = max(float(duration_sec), 1e-6)
        unit_table["firing_rate"] = [len(unit_spike_indices[uid]) / denom for uid in unit_ids]

    is_zero_whitened = False
    if whitening_mat is not None and whitening_mat.ndim == 2 and whitening_mat.shape[0] == whitening_mat.shape[1]:
        is_zero_whitened = bool(np.allclose(whitening_mat, np.eye(whitening_mat.shape[0]), atol=1e-5))

    meta_auto, source_manifest = prefill_session_metadata(phy_dir)
    if options.session_meta.subject_id == "unknown_subject" and meta_auto.subject_id != "unknown_subject":
        options.session_meta.subject_id = meta_auto.subject_id
    if options.session_meta.session_id == "unknown_session" and meta_auto.session_id != "unknown_session":
        options.session_meta.session_id = meta_auto.session_id
    if options.session_meta.brain_region == "unknown" and meta_auto.brain_region != "unknown":
        options.session_meta.brain_region = meta_auto.brain_region

    ds = CuratedDataset(
        phy_dir=phy_dir,
        sample_rate=float(sample_rate),
        duration_sec=float(duration_sec),
        n_channels=int(len(channel_map)),
        channel_map=channel_map,
        channel_positions=channel_positions,
        channel_shanks=channel_shanks,
        channel_groups=channel_groups,
        whitening_mat=whitening_mat,
        unit_ids=unit_ids,
        unit_table=unit_table,
        spike_times_sec=spike_times_sec,
        spike_samples=spike_samples,
        spike_clusters=spike_clusters,
        spike_templates=spike_templates,
        amplitudes=amplitudes,
        unit_spike_indices=unit_spike_indices,
        source_manifest=source_manifest,
        is_zero_whitened=is_zero_whitened,
        model=model,
    )

    dat_path = _resolve_raw_dat_path(phy_dir, params)
    raw_wfs_path = phy_dir / "raw_waveforms.npy"
    raw_wfs_mmap = np.load(raw_wfs_path, mmap_mode="r") if raw_wfs_path.is_file() else None
    n_ch_dat = int(params.get("n_channels_dat", len(channel_map)))
    dtype_str = str(params.get("dtype", "int16"))
    gain_uV = float(params.get("gain_to_uV", 1.0) or 1.0)

    rng = np.random.default_rng(42)
    max_sp = max(1, int(options.max_spikes_per_unit))

    try:
        for uid in unit_ids:
            idx = unit_spike_indices[uid]
            t_u = spike_times_sec[idx]

            # Tier 2: ACG & ISI
            if options.include_acg_isi:
                acg_c, acg_bins, isi_c, isi_bins = compute_acg_and_isi(
                    t_u, window_ms=float(options.acg_window_ms), bin_ms=float(options.acg_bin_ms)
                )
                ds.acg[uid] = acg_c
                ds.isi_hist[uid] = isi_c
                if ds.acg_bins_ms is None:
                    ds.acg_bins_ms = acg_bins
                    ds.isi_bins_ms = isi_bins

            # Subsample spike indices for single-spike waveforms / PC / SD
            sub_idx = idx
            if len(idx) > max_sp:
                pick = np.sort(rng.choice(len(idx), size=max_sp, replace=False))
                sub_idx = idx[pick]

            need_sampled = bool(options.include_sampled_waveforms)
            need_mean = bool(options.include_waveforms_mean)

            if need_sampled and len(sub_idx) > 0:
                if raw_wfs_mmap is not None and raw_wfs_mmap.shape[0] == len(spike_samples):
                    wfs_sub = np.asarray(raw_wfs_mmap[sub_idx], dtype=np.float32)
                elif dat_path is not None:
                    wfs_sub = _extract_waveforms_from_raw(
                        dat_path, dtype_str, n_ch_dat, channel_map, spike_samples[sub_idx], gain_to_uV=gain_uV
                    )
                else:
                    wfs_sub = np.empty((0, 0, len(channel_map)), dtype=np.float32)
                if wfs_sub.size > 0:
                    ds.sampled_waveforms[uid] = wfs_sub
                    ds.sampled_spike_times[uid] = spike_times_sec[sub_idx]

            if need_mean:
                mean_wf: np.ndarray | None = None
                sd_wf: np.ndarray | None = None
                wf_ch = np.arange(len(channel_map), dtype=np.int32)
                if uid in ds.sampled_waveforms:
                    w = ds.sampled_waveforms[uid]
                    mean_wf = np.mean(w, axis=0)
                    sd_wf = np.std(w, axis=0)
                elif controller is not None and hasattr(controller, "_get_mean_waveforms"):
                    try:
                        mw = controller._get_mean_waveforms(uid)
                        data = getattr(mw, "data", None) if mw is not None else None
                        if data is not None and data.ndim == 3 and data.shape[0] > 0:
                            mean_wf = np.nan_to_num(data[0], nan=0.0).astype(np.float32)
                            ch_ids = getattr(mw, "channel_ids", None)
                            if ch_ids is not None and len(ch_ids) > 0:
                                wf_ch = np.asarray(ch_ids[0], dtype=np.int32)
                    except Exception:
                        mean_wf = None
                if mean_wf is None and templates_arr is not None and len(idx) > 0:
                    tmps_u = spike_templates[idx]
                    valid_t = tmps_u[tmps_u < templates_arr.shape[0]]
                    if len(valid_t) > 0:
                        # Amplitude-weighted mean across templates assigned to this curated unit
                        vals, counts = np.unique(valid_t, return_counts=True)
                        weights = counts.astype(np.float32) / float(np.sum(counts))
                        mean_wf = np.tensordot(weights, templates_arr[vals], axes=(0, 0)).astype(np.float32)
                if mean_wf is not None:
                    ds.waveform_mean[uid] = mean_wf
                    ds.waveform_sd[uid] = sd_wf if sd_wf is not None else np.zeros_like(mean_wf)
                    ds.waveform_channels[uid] = wf_ch

            if options.include_pc_features and pc_features_arr is not None and len(sub_idx) > 0:
                valid_pc = sub_idx[sub_idx < pc_features_arr.shape[0]]
                if len(valid_pc) > 0:
                    ds.pc_features_sampled[uid] = np.asarray(pc_features_arr[valid_pc], dtype=np.float32)

        if options.include_clusterless_marks:
            ds.clusterless_marks = extract_clusterless_marks(
                phy_dir=phy_dir,
                model=model,
                params=params,
                spike_samples=spike_samples,
                spike_clusters=spike_clusters,
                sample_rate=sample_rate,
                channel_map=channel_map,
                channel_shanks=channel_shanks,
                keep_all_events=bool(options.clusterless_keep_all_events),
                selected_spike_mask=keep_spike_mask,
            )

        ds.behavior_data = load_behavior_attachments(options.behavior)
    finally:
        if raw_wfs_mmap is not None:
            del raw_wfs_mmap

    return ds


def load_from_controller(controller: Any, options: ExportOptions) -> CuratedDataset:
    """Build `CuratedDataset` directly from a live Phy `TemplateController`."""
    model = controller.model
    phy_dir = Path(model.dir_path)
    params = _parse_params_py(phy_dir / "params.py") if (phy_dir / "params.py").is_file() else {}

    spike_clusters = np.asarray(controller.supervisor.clustering.spike_clusters, dtype=np.int64)
    spike_samples = np.asarray(model.spike_samples, dtype=np.int64)
    spike_templates = np.asarray(model.spike_templates, dtype=np.int64)
    amplitudes = np.asarray(model.amplitudes, dtype=np.float32).reshape(-1)
    sample_rate = float(model.sample_rate)
    duration_sec = float(getattr(model, "duration", 0.0) or 0.0)

    channel_map = np.asarray(model.channel_mapping, dtype=np.int32)
    channel_positions = np.asarray(model.channel_positions, dtype=np.float32)
    channel_shanks = (
        np.asarray(model.channel_shanks, dtype=np.int32)
        if getattr(model, "channel_shanks", None) is not None
        else np.zeros(len(channel_map), dtype=np.int32)
    )
    cg_path = phy_dir / "channel_groups.npy"
    channel_groups = np.load(cg_path).astype(np.int32) if cg_path.is_file() else channel_shanks.copy()
    wm_path = phy_dir / "whitening_mat.npy"
    whitening_mat = np.load(wm_path) if wm_path.is_file() else None

    rows: list[dict[str, Any]] = []
    for d in controller.supervisor.cluster_info:
        row = dict(d)
        row["cluster_id"] = int(row.pop("id"))
        rows.append(row)
    unit_table_all = pd.DataFrame(rows) if rows else pd.DataFrame({"cluster_id": [], "group": []})

    tmps_path = phy_dir / "templates.npy"
    templates_arr = np.load(tmps_path) if tmps_path.is_file() else None
    pc_path = phy_dir / "pc_features.npy"
    pc_ind_path = phy_dir / "pc_feature_ind.npy"
    pc_features_arr = np.load(pc_path, mmap_mode="r") if pc_path.is_file() else None
    pc_feature_ind = np.load(pc_ind_path) if pc_ind_path.is_file() else None

    try:
        return _build_dataset_common(
            phy_dir=phy_dir,
            params=params,
            sample_rate=sample_rate,
            duration_sec=duration_sec,
            channel_map=channel_map,
            channel_positions=channel_positions,
            channel_shanks=channel_shanks,
            channel_groups=channel_groups,
            whitening_mat=whitening_mat,
            spike_samples=spike_samples,
            spike_clusters=spike_clusters,
            spike_templates=spike_templates,
            amplitudes=amplitudes,
            unit_table_all=unit_table_all,
            templates_arr=templates_arr,
            pc_features_arr=pc_features_arr,
            pc_feature_ind=pc_feature_ind,
            options=options,
            controller=controller,
            model=model,
        )
    finally:
        if pc_features_arr is not None:
            del pc_features_arr


def load_from_phy_dir(phy_dir: str | Path, options: ExportOptions) -> CuratedDataset:
    """Build `CuratedDataset` headlessly from a Phy directory on disk (zero GUI required)."""
    phy_path = Path(phy_dir).resolve()
    if phy_path.is_file() and phy_path.name == "params.py":
        phy_path = phy_path.parent
    params_path = phy_path / "params.py"
    if not params_path.is_file():
        raise FileNotFoundError(f"params.py not found in Phy directory: {phy_path}")
    params = _parse_params_py(params_path)

    model = None
    pc_features_arr = None
    try:
        try:
            from phylib.io.model import load_model

            model = load_model(str(params_path))
            sample_rate = float(model.sample_rate)
            duration_sec = float(getattr(model, "duration", 0.0) or 0.0)
            spike_samples = np.asarray(model.spike_samples, dtype=np.int64)
            spike_clusters = np.asarray(model.spike_clusters, dtype=np.int64)
            spike_templates = np.asarray(model.spike_templates, dtype=np.int64)
            amplitudes = np.asarray(model.amplitudes, dtype=np.float32).reshape(-1)
            channel_map = np.asarray(model.channel_mapping, dtype=np.int32)
            channel_positions = np.asarray(model.channel_positions, dtype=np.float32)
            channel_shanks = (
                np.asarray(model.channel_shanks, dtype=np.int32)
                if getattr(model, "channel_shanks", None) is not None
                else np.zeros(len(channel_map), dtype=np.int32)
            )
        except ImportError:
            sample_rate = float(params.get("sample_rate", 30000.0))
            duration_sec = 0.0
            spike_samples = np.load(phy_path / "spike_times.npy").reshape(-1).astype(np.int64)
            sc_file = phy_path / "spike_clusters.npy"
            st_file = phy_path / "spike_templates.npy"
            spike_templates = np.load(st_file).reshape(-1).astype(np.int64) if st_file.is_file() else np.zeros(len(spike_samples), dtype=np.int64)
            spike_clusters = np.load(sc_file).reshape(-1).astype(np.int64) if sc_file.is_file() else spike_templates.copy()
            amp_file = phy_path / "amplitudes.npy"
            amplitudes = np.load(amp_file).reshape(-1).astype(np.float32) if amp_file.is_file() else np.ones(len(spike_samples), dtype=np.float32)
            cm_file = phy_path / "channel_map.npy"
            cp_file = phy_path / "channel_positions.npy"
            cs_file = phy_path / "channel_shanks.npy"
            channel_map = np.load(cm_file).reshape(-1).astype(np.int32) if cm_file.is_file() else np.arange(int(params.get("n_channels_dat", 1)), dtype=np.int32)
            channel_positions = np.load(cp_file).astype(np.float32) if cp_file.is_file() else np.zeros((len(channel_map), 2), dtype=np.float32)
            channel_shanks = np.load(cs_file).reshape(-1).astype(np.int32) if cs_file.is_file() else np.zeros(len(channel_map), dtype=np.int32)

        cg_file = phy_path / "channel_groups.npy"
        channel_groups = np.load(cg_file).reshape(-1).astype(np.int32) if cg_file.is_file() else channel_shanks.copy()
        wm_file = phy_path / "whitening_mat.npy"
        whitening_mat = np.load(wm_file) if wm_file.is_file() else None

        info_df = _read_optional_tsv(phy_path / "cluster_info.tsv")
        grp_df = _read_optional_tsv(phy_path / "cluster_group.tsv")
        unique_cids = np.unique(spike_clusters)
        if info_df is not None and "cluster_id" in info_df.columns:
            unit_table_all = info_df.copy()
            if grp_df is not None and "cluster_id" in grp_df.columns and "group" in grp_df.columns:
                grp_map = dict(zip(grp_df["cluster_id"].astype(int), grp_df["group"].astype(str)))
                unit_table_all["group"] = [grp_map.get(int(c), str(g)) for c, g in zip(unit_table_all["cluster_id"], unit_table_all.get("group", ["unsorted"] * len(unit_table_all)))]
        elif grp_df is not None and "cluster_id" in grp_df.columns:
            grp_map = dict(zip(grp_df["cluster_id"].astype(int), grp_df["group"].astype(str)))
            unit_table_all = pd.DataFrame({
                "cluster_id": unique_cids.astype(int),
                "group": [grp_map.get(int(c), "unsorted") for c in unique_cids],
            })
        else:
            unit_table_all = pd.DataFrame({
                "cluster_id": unique_cids.astype(int),
                "group": ["unsorted"] * len(unique_cids),
            })

        tmps_path = phy_path / "templates.npy"
        templates_arr = np.load(tmps_path) if tmps_path.is_file() else None
        pc_path = phy_path / "pc_features.npy"
        pc_ind_path = phy_path / "pc_feature_ind.npy"
        pc_features_arr = np.load(pc_path, mmap_mode="r") if pc_path.is_file() else None
        pc_feature_ind = np.load(pc_ind_path) if pc_ind_path.is_file() else None

        return _build_dataset_common(
            phy_dir=phy_path,
            params=params,
            sample_rate=sample_rate,
            duration_sec=duration_sec,
            channel_map=channel_map,
            channel_positions=channel_positions,
            channel_shanks=channel_shanks,
            channel_groups=channel_groups,
            whitening_mat=whitening_mat,
            spike_samples=spike_samples,
            spike_clusters=spike_clusters,
            spike_templates=spike_templates,
            amplitudes=amplitudes,
            unit_table_all=unit_table_all,
            templates_arr=templates_arr,
            pc_features_arr=pc_features_arr,
            pc_feature_ind=pc_feature_ind,
            options=options,
            controller=None,
            model=None,
        )
    finally:
        if pc_features_arr is not None:
            del pc_features_arr
        if model is not None and hasattr(model, "close"):
            model.close()
