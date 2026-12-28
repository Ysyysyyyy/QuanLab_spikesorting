"""Modular Manual Curation, Denoising, Official QC & Phy UX Guard Plugins for Phy 2.1.0.

Provides two sibling plugins alongside `TetrodeReclusterPlugin`:
1. `InVivoCurationPlugin`:
   - `Alt+A`: Amplitude Cutoff / MAD-IQR Stripper (full-spike precision, bypasses 10k display subsampling)
   - `Alt+R`: Waveform Template Match & L2 Residual Stripper
   - `Alt+I`: Isolation Forest Halo Outlier Stripper
   - `Alt+L`: Local Outlier Factor (LOF) Density Stripper
   - `Alt+D`: Duplicate Detection (<0.3 ms) & Cross-Channel Sync Artifact Peeler
   - `Alt+O`: Direct HDBSCAN / OPTICS Density Split (sklearn built-in)
   - `Alt+S`: Time-Drift & Epoch Window Splitter
   - `Alt+P`: Pairwise Merge Readiness Inspector (CCG + template similarity + drift relay + Merge action)
   - `Alt+J`: Official QC Suite Inspector (Bombcell / IBL / Allen OpenScope / CellExplorer, on-demand)
2. `InVivoPhyUXGuardPlugin`:
   - Restores visible `group` column in `ClusterView` / `SimilarityView`
   - `Ctrl+Shift+C`: `ClusterView` Column Manager (Minimal / Standard / All presets + persistent prefs)
   - `AmplitudeView` `KeyError` guard after split/merge/undo + relaxed zoom bounds `(-2, -1e4, +2, +1e4)`
"""

from __future__ import annotations

import ast
import contextlib
import inspect
import json
import logging
import os
from pathlib import Path
import sys
import time
import traceback
from typing import Any, Sequence

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

try:
    from phy import IPlugin, connect
except ImportError:
    class IPlugin:
        pass

    def connect(*args, **kwargs):
        def decorator(f):
            return f

        return decorator

from invivo_tetrode_plugins import (  # noqa: E402
    ParamSpec,
    _cap_output_clusters,
    _compute_burst_index,
    _compute_isi_viol,
    _compute_t2p_ms,
    _extend_subsample_labels_knn,
    _extract_cluster_features,
    _get_busy_cursor_ctx,
    _get_live_spike_ids,
    _get_union_best_channels,
    _normalize_cluster_ids,
    _prompt_engine_params,
    _remap_contiguous_labels,
    _safe_split,
    _sanitize_feature_matrix,
)

logger = logging.getLogger("phy.plugins.invivo_curation")


# =============================================================================
# Declarative Parameter Specifications (Full-Parameter Dialogs)
# =============================================================================
AMP_CUTOFF_SPECS: tuple[ParamSpec, ...] = (
    ParamSpec("method", "截断方式 (method)", "choice", "mad", choices=("mad", "iqr", "percentile", "manual"),
              tooltip="mad: median ± k*1.4826*MAD; iqr: [Q1-k*IQR, Q3+k*IQR]; percentile: 分位数; manual: 手动上下限"),
    ParamSpec("lower_mult", "下界倍数 (lower_mult)", "float", 4.0, 0.5, 20.0, 0.5, 2,
              tooltip="用于 mad / iqr 下界倍数（越大越宽松）"),
    ParamSpec("upper_mult", "上界倍数 (upper_mult)", "float", 4.0, 0.5, 20.0, 0.5, 2,
              tooltip="用于 mad / iqr 上界倍数（越小越严格剔除高幅伪影）"),
    ParamSpec("lower_pct", "下分位数 (lower_pct %)", "float", 0.5, 0.0, 49.0, 0.1, 2),
    ParamSpec("upper_pct", "上分位数 (upper_pct %)", "float", 99.5, 51.0, 100.0, 0.1, 2),
    ParamSpec("manual_min", "手动下限 (manual_min)", "float", -1e9, -1e9, 1e9, 10.0, 2),
    ParamSpec("manual_max", "手动上限 (manual_max)", "float", 1e9, -1e9, 1e9, 10.0, 2),
    ParamSpec("use_abs", "按绝对值截断 (use_abs)", "bool", False,
              tooltip="先取 |amplitude| 再判断阈值（适合双向/倒置幅度）"),
)

WAVEFORM_RESIDUAL_SPECS: tuple[ParamSpec, ...] = (
    ParamSpec("mode", "判定模式 (mode)", "choice", "either",
              choices=("either", "corr", "l2", "ptp", "all", "any_all3"),
              tooltip="either: 低相关性或高L2残差即剥离; all: corr与L2均不达标; any_all3: 含峰峰值zscore"),
    ParamSpec("min_corr", "最小模板相关系数 (min_corr)", "float", 0.65, -1.0, 0.99, 0.05, 3),
    ParamSpec("max_rel_l2", "最大归一化L2残差 (max_rel_l2)", "float", 0.85, 0.1, 5.0, 0.05, 3),
    ParamSpec("max_ptp_z", "最大峰峰值MAD-Z (max_ptp_z)", "float", 4.5, 1.0, 20.0, 0.5, 2),
    ParamSpec("template_method", "模板估计 (template_method)", "choice", "median", choices=("median", "mean")),
)

ISOLATION_FOREST_SPECS: tuple[ParamSpec, ...] = (
    ParamSpec("contamination", "异常比例 (contamination, <=0=auto)", "float", 0.05, 0.0, 0.49, 0.01, 3),
    ParamSpec("n_estimators", "树数量 (n_estimators)", "int", 200, 50, 1000, 50),
    ParamSpec("max_samples", "每棵树样本数 (max_samples, 0=auto)", "int", 256, 0, 10000, 64),
    ParamSpec("max_features", "特征采样比例 (max_features)", "float", 1.0, 0.2, 1.0, 0.1, 2),
    ParamSpec("standardize", "特征标准化 (standardize)", "bool", True),
    ParamSpec("random_state", "随机种子 (random_state)", "int", 42, 0, 999999, 1),
)

LOF_SPECS: tuple[ParamSpec, ...] = (
    ParamSpec("n_neighbors", "近邻数 (n_neighbors)", "int", 25, 5, 200, 5),
    ParamSpec("contamination", "异常比例 (contamination, <=0=auto)", "float", 0.05, 0.0, 0.49, 0.01, 3),
    ParamSpec("metric", "距离度量 (metric)", "choice", "minkowski", choices=("minkowski", "euclidean", "cosine")),
    ParamSpec("standardize", "特征标准化 (standardize)", "bool", True),
    ParamSpec("max_lof_samples", "最大拟合样本 (max_lof_samples)", "int", 50000, 2000, 200000, 5000),
)

DUP_SYNC_PEEL_SPECS: tuple[ParamSpec, ...] = (
    ParamSpec("peel_duplicates", "剥离重复检测脉冲 (peel_duplicates)", "bool", True),
    ParamSpec("dup_ms", "重复窗口 (dup_ms)", "float", 0.30, 0.05, 2.0, 0.05, 2),
    ParamSpec("dup_method", "重复剥离策略 (dup_method)", "choice", "closest_centroid",
              choices=("closest_centroid", "si_keep_first", "si_keep_last"),
              tooltip="closest_centroid: 保留距特征中心最近; si_keep_first/last: 调用官方 spikeinterface.curation.find_duplicated_spikes"),
    ParamSpec("peel_sync", "剥离跨通道同步伪影 (peel_sync)", "bool", True),
    ParamSpec("sync_ms", "同步窗口 (sync_ms)", "float", 0.50, 0.1, 5.0, 0.1, 2),
    ParamSpec("min_sync_shanks", "最少同步Shank数 (min_sync_shanks)", "int", 3, 2, 64, 1),
    ParamSpec("centroid_method", "中心估计 (centroid_method)", "choice", "median", choices=("median", "mean")),
)

DIRECT_DENSITY_SPECS: tuple[ParamSpec, ...] = (
    ParamSpec("algorithm", "密度算法 (algorithm)", "choice", "hdbscan", choices=("hdbscan", "optics")),
    ParamSpec("min_cluster_size", "最小簇大小 (0=自动)", "int", 0, 0, 5000, 10),
    ParamSpec("min_samples", "核心邻域样本 (0=自动)", "int", 0, 0, 1000, 5),
    ParamSpec("cluster_selection_epsilon", "HDBSCAN合并阈值 (epsilon)", "float", 0.0, 0.0, 5.0, 0.05, 3),
    ParamSpec("cluster_selection_method", "HDBSCAN选簇策略", "choice", "eom", choices=("eom", "leaf")),
    ParamSpec("xi", "OPTICS陡度阈值 (xi)", "float", 0.05, 0.01, 0.5, 0.01, 3),
    ParamSpec("standardize", "特征标准化 (standardize)", "bool", True),
    ParamSpec("max_output_clusters", "最大输出子簇数 (0=不限制)", "int", 4, 0, 32, 1),
    ParamSpec("max_samples", "最大拟合样本 (KNN扩展)", "int", 50000, 2000, 200000, 5000),
    ParamSpec("random_state", "随机种子 (random_state)", "int", 42, 0, 999999, 1),
)

TIME_DRIFT_SPECS: tuple[ParamSpec, ...] = (
    ParamSpec("mode", "拆分模式 (mode)", "choice", "epoch_window",
              choices=("epoch_window", "time_cut", "time_feature_cluster"),
              tooltip="epoch_window: 剥离[t_start, t_end]时段; time_cut: 按t_start一刀两断; time_feature_cluster: 时间+特征联合聚类"),
    ParamSpec("t_start_sec", "起始时间 (t_start_sec, s)", "float", 0.0, 0.0, 1e6, 10.0, 2),
    ParamSpec("t_end_sec", "结束时间 (t_end_sec, s)", "float", 60.0, 0.0, 1e6, 10.0, 2),
    ParamSpec("n_clusters", "联合聚类簇数 (n_clusters)", "int", 2, 2, 12, 1),
    ParamSpec("time_weight", "时间特征权重 (time_weight)", "float", 1.5, 0.1, 10.0, 0.2, 2),
    ParamSpec("method", "联合聚类器 (method)", "choice", "gmm", choices=("gmm", "kmeans")),
    ParamSpec("random_state", "随机种子 (random_state)", "int", 42, 0, 999999, 1),
)


# =============================================================================
# Pure Algorithm Kernels (Headless & Unit-Testable)
# =============================================================================
def _strip_amplitude_outliers(
    amplitudes: np.ndarray,
    method: str = "mad",
    lower_mult: float = 4.0,
    upper_mult: float = 4.0,
    lower_pct: float = 0.5,
    upper_pct: float = 99.5,
    manual_min: float = -1e9,
    manual_max: float = 1e9,
    use_abs: bool = False,
) -> np.ndarray:
    """Strip extreme amplitude outliers across 100% of live spikes (bypasses display subsampling)."""
    amps = np.asarray(amplitudes, dtype=np.float64).ravel()
    n = len(amps)
    labels = np.zeros(n, dtype=np.int32)
    if n < 4:
        return labels

    vals = np.abs(amps) if use_abs else amps.copy()
    finite_mask = np.isfinite(vals)
    if not np.any(finite_mask):
        return labels

    v_fin = vals[finite_mask]
    m = str(method).lower()
    if m == "mad":
        med = float(np.median(v_fin))
        mad = float(np.median(np.abs(v_fin - med)))
        sigma = 1.4826 * mad
        if sigma <= 1e-12:
            sigma = float(np.std(v_fin))
        if sigma <= 1e-12:
            return labels
        lo = med - float(lower_mult) * sigma
        hi = med + float(upper_mult) * sigma
    elif m == "iqr":
        q25, q75 = np.percentile(v_fin, [25.0, 75.0])
        iqr = float(q75 - q25)
        if iqr <= 1e-12:
            iqr = float(np.std(v_fin))
        if iqr <= 1e-12:
            return labels
        lo = float(q25) - float(lower_mult) * iqr
        hi = float(q75) + float(upper_mult) * iqr
    elif m == "percentile":
        lo = float(np.percentile(v_fin, min(float(lower_pct), float(upper_pct))))
        hi = float(np.percentile(v_fin, max(float(lower_pct), float(upper_pct))))
    elif m == "manual":
        lo = float(min(manual_min, manual_max))
        hi = float(max(manual_min, manual_max))
    else:
        raise ValueError(f"Unsupported amplitude cutoff method: {method}")

    out_mask = (~finite_mask) | (vals < lo) | (vals > hi)
    n_out = int(np.sum(out_mask))
    if 0 < n_out < n:
        labels[out_mask] = 1
    return labels


def _extract_per_spike_waveforms_for_qc(
    controller: Any,
    cluster_ids: Sequence[int],
    spike_ids: np.ndarray,
    max_trace_channels: int = 8,
) -> tuple[np.ndarray | None, str]:
    """Extract per-spike waveforms for all `spike_ids` via raw_waveforms -> subset -> traces."""
    model = getattr(controller, "model", None)
    if model is None or len(spike_ids) == 0:
        return None, "none"

    sids = np.asarray(spike_ids, dtype=np.int64).ravel()
    dir_path = getattr(model, "dir_path", None)

    # 1. Full raw_waveforms.npy (if saved by snippet sorters)
    if dir_path is not None:
        raw_path = Path(dir_path) / "raw_waveforms.npy"
        if raw_path.is_file():
            try:
                mm = np.load(raw_path, mmap_mode="r")
                try:
                    if mm.ndim >= 2 and int(mm.shape[0]) > int(np.max(sids)):
                        arr = np.asarray(mm[sids], dtype=np.float32)
                        return arr, "raw_waveforms.npy"
                finally:
                    m = getattr(mm, "_mmap", None)
                    if m is not None:
                        m.close()
            except Exception as exc:
                logger.debug(f"raw_waveforms.npy read skipped: {exc}")

        # 2. _phy_spikes_subset.waveforms.npy when 100% of spike_ids are present
        sub_sp_path = Path(dir_path) / "_phy_spikes_subset.spikes.npy"
        sub_wf_path = Path(dir_path) / "_phy_spikes_subset.waveforms.npy"
        if sub_sp_path.is_file() and sub_wf_path.is_file():
            try:
                sub_sp = np.asarray(np.load(sub_sp_path), dtype=np.int64).ravel()
                order = np.argsort(sub_sp)
                sub_sp_sorted = sub_sp[order]
                pos = np.searchsorted(sub_sp_sorted, sids)
                valid = (pos < len(sub_sp_sorted)) & (sub_sp_sorted[np.minimum(pos, max(len(sub_sp_sorted) - 1, 0))] == sids)
                if np.all(valid):
                    mm_wf = np.load(sub_wf_path, mmap_mode="r")
                    try:
                        orig_idx = order[pos]
                        arr = np.asarray(mm_wf[orig_idx], dtype=np.float32)
                        return arr, "_phy_spikes_subset.waveforms.npy"
                    finally:
                        m = getattr(mm_wf, "_mmap", None)
                        if m is not None:
                            m.close()
            except Exception as exc:
                logger.debug(f"_phy_spikes_subset read skipped: {exc}")

    # 3. Direct chunked extraction from model.traces on best channels
    traces = getattr(model, "traces", None)
    spike_samples = getattr(model, "spike_samples", None)
    if traces is not None and spike_samples is not None and len(spike_samples) > int(np.max(sids)):
        try:
            n_total_samples, n_ch = int(traces.shape[0]), int(traces.shape[1])
            ch_ids = _get_union_best_channels(controller, list(cluster_ids))[:max_trace_channels]
            ch_ids = ch_ids[(ch_ids >= 0) & (ch_ids < n_ch)]
            if len(ch_ids) == 0:
                ch_ids = np.arange(min(4, n_ch), dtype=np.int64)

            templates = getattr(model, "templates", None)
            n_win = int(templates.shape[1]) if templates is not None and templates.ndim >= 2 else 60
            n_before = max(1, n_win // 3)
            n_after = n_win - n_before

            times = np.asarray(spike_samples[sids], dtype=np.int64)
            out = np.zeros((len(sids), n_win, len(ch_ids)), dtype=np.float32)
            for idx, st in enumerate(times):
                s0 = int(st) - n_before
                s1 = int(st) + n_after
                dst0 = 0
                dst1 = n_win
                if s0 < 0:
                    dst0 = -s0
                    s0 = 0
                if s1 > n_total_samples:
                    dst1 -= (s1 - n_total_samples)
                    s1 = n_total_samples
                if s1 > s0 and dst1 > dst0:
                    seg = np.asarray(traces[s0:s1][:, ch_ids], dtype=np.float32)
                    out[idx, dst0:dst1, :] = seg - np.median(seg, axis=0, keepdims=True)
            return out, "model.traces"
        except Exception as exc:
            logger.debug(f"model.traces waveform extraction failed: {exc}")

    return None, "none"


def _strip_waveform_residual_outliers(
    waveforms: np.ndarray,
    min_corr: float = 0.65,
    max_rel_l2: float = 0.85,
    max_ptp_z: float = 4.5,
    template_method: str = "median",
    mode: str = "either",
) -> np.ndarray:
    """Strip spikes whose multi-channel waveform deviates from the unit template."""
    wfs = np.asarray(waveforms, dtype=np.float64)
    n = int(wfs.shape[0])
    labels = np.zeros(n, dtype=np.int32)
    if n < 5 or wfs.ndim < 2:
        return labels

    flat = wfs.reshape(n, -1)
    np.nan_to_num(flat, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    if n > 20000:
        sub_idx = (np.arange(20000, dtype=np.int64) * n) // 20000
        ref = flat[sub_idx]
    else:
        ref = flat

    tmpl = np.mean(ref, axis=0) if str(template_method) == "mean" else np.median(ref, axis=0)
    tmpl_centered = tmpl - np.mean(tmpl)
    tmpl_norm_c = float(np.linalg.norm(tmpl_centered))
    tmpl_norm = float(np.linalg.norm(tmpl))
    if tmpl_norm <= 1e-12 or tmpl_norm_c <= 1e-12:
        return labels

    flat_centered = flat - np.mean(flat, axis=1, keepdims=True)
    flat_norms_c = np.linalg.norm(flat_centered, axis=1)
    denom = np.maximum(flat_norms_c * tmpl_norm_c, 1e-12)
    corr = (flat_centered @ tmpl_centered) / denom
    rel_l2 = np.linalg.norm(flat - tmpl[None, :], axis=1) / tmpl_norm

    ptps = np.ptp(flat, axis=1)
    med_ptp = float(np.median(ptps))
    sigma_ptp = 1.4826 * float(np.median(np.abs(ptps - med_ptp)))
    if sigma_ptp <= 1e-12:
        sigma_ptp = float(np.std(ptps))
    ptp_z = np.abs(ptps - med_ptp) / max(sigma_ptp, 1e-12)

    bad_corr = corr < float(min_corr)
    bad_l2 = rel_l2 > float(max_rel_l2)
    bad_ptp = ptp_z > float(max_ptp_z)

    m = str(mode).lower()
    if m == "corr":
        out_mask = bad_corr
    elif m == "l2":
        out_mask = bad_l2
    elif m == "ptp":
        out_mask = bad_ptp
    elif m == "all":
        out_mask = bad_corr & bad_l2
    elif m == "any_all3":
        out_mask = bad_corr | bad_l2 | bad_ptp
    else:
        out_mask = bad_corr | bad_l2

    n_out = int(np.sum(out_mask))
    if 0 < n_out < n:
        labels[out_mask] = 1
    return labels


def _strip_isolation_forest(
    features: np.ndarray,
    contamination: float = 0.05,
    n_estimators: int = 200,
    max_samples: int = 256,
    max_features: float = 1.0,
    standardize: bool = True,
    random_state: int = 42,
) -> np.ndarray:
    """Non-parametric Isolation Forest halo outlier stripper (handles skewed/bursting clusters)."""
    from sklearn.ensemble import IsolationForest
    from sklearn.preprocessing import StandardScaler

    n = int(features.shape[0])
    labels = np.zeros(n, dtype=np.int32)
    if n < 10:
        return labels

    X = _sanitize_feature_matrix(features)
    if X is None:
        return labels
    if standardize:
        X = StandardScaler().fit_transform(X)

    contam: str | float = "auto" if float(contamination) <= 0.0 else min(max(float(contamination), 1e-4), 0.49)
    ms: str | int = "auto" if int(max_samples) <= 0 else min(int(max_samples), n)
    clf = IsolationForest(
        n_estimators=int(n_estimators),
        max_samples=ms,
        contamination=contam,
        max_features=min(max(float(max_features), 0.1), 1.0),
        n_jobs=1,
        random_state=int(random_state),
    )
    preds = clf.fit_predict(X)
    out_mask = preds == -1
    if 0 < int(np.sum(out_mask)) < n:
        labels[out_mask] = 1
    return labels


def _strip_local_outlier_factor(
    features: np.ndarray,
    n_neighbors: int = 25,
    contamination: float = 0.05,
    metric: str = "minkowski",
    standardize: bool = True,
    max_lof_samples: int = 50000,
) -> np.ndarray:
    """Local density-ratio outlier stripper (ideal for curved manifolds & sparse inter-cluster bridges)."""
    from sklearn.neighbors import LocalOutlierFactor
    from sklearn.preprocessing import StandardScaler

    n = int(features.shape[0])
    labels = np.zeros(n, dtype=np.int32)
    if n < 10:
        return labels

    X = _sanitize_feature_matrix(features)
    if X is None:
        return labels
    if standardize:
        X = StandardScaler().fit_transform(X)

    contam: str | float = "auto" if float(contamination) <= 0.0 else min(max(float(contamination), 1e-4), 0.49)
    k = max(2, min(int(n_neighbors), n - 1))

    if int(max_lof_samples) > 0 and n > int(max_lof_samples):
        n_fit = int(max_lof_samples)
        fit_inds = (np.arange(n_fit, dtype=np.int64) * n) // n_fit
        k = max(2, min(int(n_neighbors), n_fit - 1))
        lof = LocalOutlierFactor(
            n_neighbors=k,
            contamination=contam,
            metric=str(metric),
            novelty=True,
            n_jobs=1,
        )
        lof.fit(X[fit_inds])
        preds = np.empty(n, dtype=np.int32)
        for s in range(0, n, 50000):
            e = min(s + 50000, n)
            preds[s:e] = lof.predict(X[s:e])
    else:
        lof = LocalOutlierFactor(
            n_neighbors=k,
            contamination=contam,
            metric=str(metric),
            novelty=False,
            n_jobs=1,
        )
        preds = lof.fit_predict(X)

    out_mask = preds == -1
    if 0 < int(np.sum(out_mask)) < n:
        labels[out_mask] = 1
    return labels


def _peel_duplicate_and_sync_artifacts(
    spike_samples: np.ndarray,
    features: np.ndarray | None,
    all_spike_samples: np.ndarray | None = None,
    all_spike_shanks: np.ndarray | None = None,
    sr: float = 20000.0,
    dup_ms: float = 0.30,
    dup_method: str = "closest_centroid",
    peel_duplicates: bool = True,
    peel_sync: bool = True,
    sync_ms: float = 0.50,
    min_sync_shanks: int = 3,
    centroid_method: str = "median",
) -> np.ndarray:
    """Peel sub-0.3 ms duplicate detections (optionally via official SpikeInterface) and cross-shank sync artifacts."""
    n = int(len(spike_samples))
    labels = np.zeros(n, dtype=np.int32)
    if n < 2 or sr <= 0.0:
        return labels

    peeled = np.zeros(n, dtype=bool)
    samples = np.asarray(spike_samples, dtype=np.int64).ravel()

    if peel_duplicates:
        order = np.argsort(samples, kind="mergesort")
        s_ord = samples[order]
        dup_win = max(1, int(round(float(dup_ms) / 1000.0 * float(sr))))
        dm = str(dup_method).lower()

        if dm in ("si_keep_first", "si_keep_last"):
            si_method = "keep_first_iterative" if dm == "si_keep_first" else "keep_last_iterative"
            try:
                from spikeinterface.curation import find_duplicated_spikes

                dup_idx_ord = find_duplicated_spikes(s_ord, censored_period=dup_win, method=si_method)
                peeled[order[np.asarray(dup_idx_ord, dtype=np.int64)]] = True
            except Exception:
                p_ord = np.zeros(n, dtype=bool)
                if dm == "si_keep_first":
                    for i in range(n - 1):
                        if p_ord[i]:
                            continue
                        j = i + 1
                        while j < n and (s_ord[j] - s_ord[i]) <= dup_win:
                            p_ord[j] = True
                            j += 1
                else:
                    for i in range(n - 1, 0, -1):
                        if p_ord[i]:
                            continue
                        j = i - 1
                        while j >= 0 and (s_ord[i] - s_ord[j]) <= dup_win:
                            p_ord[j] = True
                            j -= 1
                peeled[order[p_ord]] = True
        else:
            X = _sanitize_feature_matrix(features) if features is not None else None
            if X is None:
                dists = np.zeros(n, dtype=np.float64)
            else:
                center = np.mean(X, axis=0) if centroid_method == "mean" else np.median(X, axis=0)
                dists = np.linalg.norm(X - center[None, :], axis=1)

            d_ord = dists[order]
            p_ord = np.zeros(n, dtype=bool)
            for i in range(n - 1):
                if p_ord[i]:
                    continue
                j = i + 1
                while j < n and (s_ord[j] - s_ord[i]) <= dup_win:
                    if not p_ord[j]:
                        if d_ord[j] >= d_ord[i]:
                            p_ord[j] = True
                        else:
                            p_ord[i] = True
                            break
                    j += 1
            peeled[order[p_ord]] = True

    if peel_sync and all_spike_samples is not None and all_spike_shanks is not None and len(all_spike_samples) == len(all_spike_shanks):
        g_samples = np.asarray(all_spike_samples, dtype=np.int64).ravel()
        g_shanks = np.asarray(all_spike_shanks, dtype=np.int64).ravel()
        if len(np.unique(g_shanks)) >= int(min_sync_shanks):
            g_ord = np.argsort(g_samples, kind="mergesort")
            gs = g_samples[g_ord]
            gsh = g_shanks[g_ord]
            sync_win = max(1, int(round(float(sync_ms) / 1000.0 * float(sr))))
            lefts = np.searchsorted(gs, samples - sync_win, side="left")
            rights = np.searchsorted(gs, samples + sync_win, side="right")
            req = int(min_sync_shanks)
            for idx in range(n):
                if peeled[idx]:
                    continue
                lo = int(lefts[idx])
                hi = int(rights[idx])
                if hi - lo >= req:
                    if len(np.unique(gsh[lo:hi])) >= req:
                        peeled[idx] = True

    n_peeled = int(np.sum(peeled))
    if 0 < n_peeled < n:
        labels[peeled] = 1
    return labels


def _recluster_direct_density(
    features: np.ndarray,
    algorithm: str = "hdbscan",
    min_cluster_size: int = 0,
    min_samples: int = 0,
    cluster_selection_epsilon: float = 0.0,
    cluster_selection_method: str = "eom",
    xi: float = 0.05,
    standardize: bool = True,
    max_output_clusters: int = 4,
    max_samples: int = 50000,
    random_state: int = 42,
) -> np.ndarray:
    """Fast direct density split in PC space using official sklearn HDBSCAN or OPTICS."""
    from sklearn.preprocessing import StandardScaler

    n_total = int(features.shape[0])
    if n_total < 20:
        return np.zeros(n_total, dtype=np.int32)

    X = _sanitize_feature_matrix(features)
    if X is None:
        return np.zeros(n_total, dtype=np.int32)
    if standardize:
        X = StandardScaler().fit_transform(X)

    if int(max_samples) > 0 and n_total > int(max_samples):
        n_fit = int(max_samples)
        fit_inds = (np.arange(n_fit, dtype=np.int64) * n_total) // n_fit
        X_fit = X[fit_inds]
    else:
        fit_inds = None
        X_fit = X

    n_fit = int(X_fit.shape[0])
    mcs = int(min_cluster_size) if int(min_cluster_size) > 0 else max(15, min(max(40, int(n_fit * 0.04)), n_fit // 3))
    mcs = max(2, min(mcs, n_fit - 1))
    ms = int(min_samples) if int(min_samples) > 0 else max(5, mcs // 4)
    ms = max(1, min(ms, mcs))

    alg = str(algorithm).lower()
    if alg == "optics":
        from sklearn.cluster import OPTICS

        model = OPTICS(min_samples=ms, xi=float(xi), min_cluster_size=mcs, n_jobs=1)
        raw_sub = model.fit_predict(X_fit)
    else:
        try:
            from sklearn.cluster import HDBSCAN as SklearnHDBSCAN

            hdb_kwargs: dict[str, Any] = {
                "min_cluster_size": mcs,
                "min_samples": ms,
                "cluster_selection_epsilon": float(cluster_selection_epsilon),
                "cluster_selection_method": str(cluster_selection_method),
                "allow_single_cluster": False,
                "n_jobs": 1,
            }
            if "copy" in inspect.signature(SklearnHDBSCAN.__init__).parameters:
                hdb_kwargs["copy"] = True
            model = SklearnHDBSCAN(**hdb_kwargs)
            raw_sub = model.fit_predict(X_fit)
        except ImportError:
            import hdbscan  # type: ignore[import-not-found]

            model = hdbscan.HDBSCAN(
                min_cluster_size=mcs,
                min_samples=ms,
                cluster_selection_epsilon=float(cluster_selection_epsilon),
                cluster_selection_method=str(cluster_selection_method),
                allow_single_cluster=False,
                core_dist_n_jobs=1,
            )
            raw_sub = model.fit_predict(X_fit)

    unique_non_noise = [int(lbl) for lbl in np.unique(raw_sub) if lbl != -1]
    if len(unique_non_noise) < 2 and not (-1 in raw_sub and len(unique_non_noise) == 1):
        return np.zeros(n_total, dtype=np.int32)

    fit_labels = _cap_output_clusters(raw_sub, max_output_clusters=int(max_output_clusters), noise_val=-1)
    if fit_inds is not None:
        return _remap_contiguous_labels(_extend_subsample_labels_knn(X, fit_inds, fit_labels))
    return fit_labels


def _split_time_drift_or_epoch(
    spike_times_sec: np.ndarray,
    features: np.ndarray | None,
    mode: str = "epoch_window",
    t_start_sec: float = 0.0,
    t_end_sec: float = 60.0,
    n_clusters: int = 2,
    time_weight: float = 1.5,
    method: str = "gmm",
    random_state: int = 42,
) -> np.ndarray:
    """Split spikes by explicit time window, cut point, or joint (Time + PC) drift clustering."""
    t = np.asarray(spike_times_sec, dtype=np.float64).ravel()
    n = len(t)
    labels = np.zeros(n, dtype=np.int32)
    if n < 2:
        return labels

    m = str(mode).lower()
    if m == "epoch_window":
        lo = min(float(t_start_sec), float(t_end_sec))
        hi = max(float(t_start_sec), float(t_end_sec))
        mask = (t >= lo) & (t <= hi)
        if 0 < int(np.sum(mask)) < n:
            labels[mask] = 1
        return labels

    if m == "time_cut":
        mask = t >= float(t_start_sec)
        if 0 < int(np.sum(mask)) < n:
            labels[mask] = 1
        return labels

    # time_feature_cluster
    from sklearn.preprocessing import StandardScaler

    t_std = float(np.std(t))
    t_col = ((t - float(np.mean(t))) / max(t_std, 1e-9) * float(time_weight)).reshape(-1, 1)
    X = _sanitize_feature_matrix(features) if features is not None else None
    if X is not None:
        X_s = StandardScaler().fit_transform(X)
        Z = np.hstack([X_s, t_col])
    else:
        Z = t_col

    k = max(2, min(int(n_clusters), n // 2))
    if str(method).lower() == "kmeans":
        from sklearn.cluster import KMeans

        raw = KMeans(n_clusters=k, n_init=10, random_state=int(random_state)).fit_predict(Z)
    else:
        from sklearn.mixture import GaussianMixture

        raw = GaussianMixture(n_components=k, covariance_type="full", reg_covar=1e-4, random_state=int(random_state)).fit_predict(Z)
    return _remap_contiguous_labels(raw)


def _compute_ccg_official(
    t_a_samples: np.ndarray,
    t_b_samples: np.ndarray,
    sr: float,
    window_ms: float = 50.0,
    bin_ms: float = 1.0,
    same_cluster: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact CCG/ACG using official `phylib.stats.ccg.correlograms` (zero truncation)."""
    bin_s = float(bin_ms) / 1000.0
    win_s = 2.0 * float(window_ms) / 1000.0
    half_bins = max(1, int(round(float(window_ms) / float(bin_ms))))
    edges = np.linspace(-half_bins * float(bin_ms), half_bins * float(bin_ms), 2 * half_bins + 1)
    ta_s = np.asarray(t_a_samples, dtype=np.float64).ravel() / float(sr)
    tb_s = np.asarray(t_b_samples, dtype=np.float64).ravel() / float(sr)
    if len(ta_s) == 0 or len(tb_s) == 0 or sr <= 0.0:
        return np.zeros(2 * half_bins, dtype=np.int64), edges

    try:
        from phylib.stats.ccg import correlograms

        if same_cluster:
            st = np.sort(ta_s)
            sc = np.zeros(len(st), dtype=np.int32)
            ccg_mat = correlograms(st, sc, cluster_ids=np.array([0], dtype=np.int32), sample_rate=float(sr),
                                  bin_size=bin_s, window_size=win_s, symmetrize=True)
            raw_sym = np.asarray(ccg_mat[0, 0], dtype=np.int64)
            # Exclude zero-lag self-pairs (center bin of odd-length phylib array)
            mid = len(raw_sym) // 2
            raw_sym[mid] = max(0, int(raw_sym[mid]) - len(st))
        else:
            st = np.concatenate([ta_s, tb_s])
            sc = np.concatenate([np.zeros(len(ta_s), dtype=np.int32), np.ones(len(tb_s), dtype=np.int32)])
            order = np.argsort(st, kind="mergesort")
            st = st[order]
            sc = sc[order]
            ccg_mat = correlograms(st, sc, cluster_ids=np.array([0, 1], dtype=np.int32), sample_rate=float(sr),
                                  bin_size=bin_s, window_size=win_s, symmetrize=True)
            raw_sym = np.asarray(ccg_mat[0, 1], dtype=np.int64)

        edges_phylib = np.linspace(-len(raw_sym) * 0.5 * float(bin_ms), len(raw_sym) * 0.5 * float(bin_ms), len(raw_sym) + 1)
        return raw_sym, edges_phylib
    except Exception:
        # Pure-NumPy fallback only when `phylib` is absent (minimal CI)
        ta = np.sort(ta_s * 1000.0)
        tb = np.sort(tb_s * 1000.0)
        w = float(half_bins * bin_ms)
        lefts = np.searchsorted(tb, ta - w, side="left")
        rights = np.searchsorted(tb, ta + w, side="right")
        diffs_list: list[np.ndarray] = []
        for i in range(len(ta)):
            lo, hi = int(lefts[i]), int(rights[i])
            if hi > lo:
                d = tb[lo:hi] - ta[i]
                if same_cluster:
                    d = d[d != 0.0]
                if len(d):
                    diffs_list.append(d)
        counts = np.zeros(2 * half_bins, dtype=np.int64)
        if diffs_list:
            counts, _ = np.histogram(np.concatenate(diffs_list), bins=edges)
        return counts, edges


def _compute_merge_diagnostics(
    controller: Any,
    cluster_ids: Sequence[int],
    refr_ms: float = 1.5,
    ccg_window_ms: float = 50.0,
    ccg_bin_ms: float = 1.0,
) -> dict[str, Any]:
    """Quantify template similarity, official phylib CCG dip, SpikeInterface Q-score gain, & presence distance."""
    cids = _normalize_cluster_ids(cluster_ids)
    if len(cids) < 2:
        raise ValueError("Select at least 2 clusters for merge diagnostics.")

    model = getattr(controller, "model", None)
    sr = float(getattr(model, "sample_rate", 20000.0) or 20000.0)
    spike_samples_all = getattr(model, "spike_samples", None)
    if spike_samples_all is None:
        raise ValueError("Controller model has no spike_samples.")

    duration_s = float(getattr(model, "duration", 0.0) or 0.0)
    per_cluster_samples: dict[int, np.ndarray] = {}
    per_cluster_wf: dict[int, np.ndarray | None] = {}
    indiv_isi: dict[int, float] = {}
    indiv_rp_contam: dict[int, float] = {}
    indiv_fr: dict[int, float] = {}
    t_max_s = max(duration_s, 1.0)

    for cid in cids:
        sids = _get_live_spike_ids(controller, [cid])
        smp = np.sort(np.asarray(spike_samples_all[sids], dtype=np.int64))
        per_cluster_samples[cid] = smp
        if len(smp):
            t_max_s = max(t_max_s, float(smp[-1]) / sr)
        indiv_isi[cid] = _compute_isi_viol(smp, sr=sr, refr_ms=refr_ms) if len(smp) >= 2 else 0.0
        wf_flat = None
        if hasattr(controller, "_get_mean_waveforms"):
            try:
                mw = controller._get_mean_waveforms(cid)
                data = getattr(mw, "data", None) if mw is not None else None
                if data is not None and data.ndim == 3 and data.shape[0] > 0:
                    wf_flat = np.nan_to_num(np.asarray(data[0], dtype=np.float64), nan=0.0).ravel()
            except Exception:
                wf_flat = None
        per_cluster_wf[cid] = wf_flat

    total_samples = max(1, int(round(t_max_s * sr)))
    t_r_s = float(refr_ms) / 1000.0
    t_c_s = 0.0002

    def _rp_contam_val(smp_arr: np.ndarray) -> float:
        n_sp = int(len(smp_arr))
        if n_sp < 2:
            return 0.0
        n_v = int(np.sum((np.diff(smp_arr) / sr) < t_r_s))
        try:
            from spikeinterface.metrics.quality.misc_metrics import _compute_rp_contamination_one_unit

            c_val = float(_compute_rp_contamination_one_unit(n_v, n_sp, total_samples, int(round(t_c_s * sr)), int(round(t_r_s * sr))))
            return c_val if np.isfinite(c_val) else 0.0
        except Exception:
            viol_t = 2.0 * n_sp * max(t_r_s - t_c_s, 1e-6)
            return min(1.0, float((n_v / max(viol_t, 1e-12)) / max(n_sp / t_max_s, 1e-12)))

    for cid in cids:
        smp = per_cluster_samples[cid]
        indiv_fr[cid] = float(len(smp) / t_max_s)
        indiv_rp_contam[cid] = _rp_contam_val(smp)

    # Pairwise comparisons using official phylib CCG, SI auto_merge Q = f(1 - k*C), and Wasserstein presence distance
    k_q = 1.0 + 1.5  # Official SpikeInterface auto_merge default (firing_contamination_balance=1.5)
    primary = max(cids, key=lambda c: len(per_cluster_samples[c]))
    pair_rows: list[dict[str, Any]] = []
    edges_t = np.linspace(0.0, t_max_s, max(10, min(200, int(round(t_max_s / 2.0)) + 1)))
    t_centers = 0.5 * (edges_t[:-1] + edges_t[1:])

    try:
        from scipy.stats import wasserstein_distance
    except Exception:
        wasserstein_distance = None

    for i, ca in enumerate(cids):
        for cb in cids[i + 1 :]:
            ccg, edges = _compute_ccg_official(
                per_cluster_samples[ca], per_cluster_samples[cb], sr=sr,
                window_ms=ccg_window_ms, bin_ms=ccg_bin_ms, same_cluster=False,
            )
            centers = 0.5 * (edges[:-1] + edges[1:])
            refr_mask = np.abs(centers) <= float(refr_ms)
            base_mask = (np.abs(centers) >= 20.0) & (np.abs(centers) <= float(ccg_window_ms))
            refr_mean = float(np.mean(ccg[refr_mask])) if np.any(refr_mask) else 0.0
            base_mean = float(np.mean(ccg[base_mask])) if np.any(base_mask) else 0.0
            dip_ratio = round(refr_mean / base_mean, 3) if base_mean > 0 else 0.0

            pos_b = float(np.sum(ccg[(centers > 1.0) & (centers <= 10.0)]))
            neg_b = float(np.sum(ccg[(centers < -1.0) & (centers >= -10.0)]))
            burst_asym = round((pos_b - neg_b) / (pos_b + neg_b + 1.0), 3)

            wfa, wfb = per_cluster_wf.get(ca), per_cluster_wf.get(cb)
            if wfa is not None and wfb is not None and len(wfa) == len(wfb):
                na, nb = float(np.linalg.norm(wfa)), float(np.linalg.norm(wfb))
                cos_sim = round(float(np.dot(wfa, wfb) / max(na * nb, 1e-12)), 4)
                l1_sim = round(float(1.0 - np.sum(np.abs(wfa - wfb)) / max(np.sum(np.abs(wfa)) + np.sum(np.abs(wfb)), 1e-12)), 4)
            else:
                cos_sim, l1_sim = float("nan"), float("nan")

            ha, _ = np.histogram(per_cluster_samples[ca] / sr, bins=edges_t)
            hb, _ = np.histogram(per_cluster_samples[cb] / sr, bins=edges_t)
            ha_f, hb_f = ha.astype(np.float64), hb.astype(np.float64)
            t_overlap = round(float(np.dot(ha_f, hb_f) / max(np.linalg.norm(ha_f) * np.linalg.norm(hb_f), 1e-12)), 3)
            if wasserstein_distance is not None and np.sum(ha_f) > 0 and np.sum(hb_f) > 0:
                pres_dist = round(float(wasserstein_distance(t_centers, t_centers, ha_f, hb_f)), 2)
            else:
                pres_dist = float("nan")

            comb = np.sort(np.concatenate([per_cluster_samples[ca], per_cluster_samples[cb]]))
            comb_isi = _compute_isi_viol(comb, sr=sr, refr_ms=refr_ms) if len(comb) >= 2 else 0.0
            comb_rp = round(_rp_contam_val(comb), 4)
            q_a = indiv_fr[ca] * (1.0 - k_q * indiv_rp_contam[ca])
            q_b = indiv_fr[cb] * (1.0 - k_q * indiv_rp_contam[cb])
            q_new = (len(comb) / t_max_s) * (1.0 - k_q * comb_rp)
            q_gain = round(float(q_new - max(q_a, q_b)), 3)

            pair_rows.append(
                {
                    "pair": f"{ca} + {cb}",
                    "n_a": int(len(per_cluster_samples[ca])),
                    "n_b": int(len(per_cluster_samples[cb])),
                    "cos_sim": cos_sim,
                    "l1_sim": l1_sim,
                    "ccg_dip_ratio": dip_ratio,
                    "burst_asym": burst_asym,
                    "time_overlap": t_overlap,
                    "presence_dist_s": pres_dist,
                    "q_gain": q_gain,
                    "merged_rp_contam": comb_rp,
                    "merged_isi_viol": comb_isi,
                }
            )

    all_comb = np.sort(np.concatenate([per_cluster_samples[c] for c in cids]))
    merged_isi = _compute_isi_viol(all_comb, sr=sr, refr_ms=refr_ms) if len(all_comb) >= 2 else 0.0
    merged_rp = round(_rp_contam_val(all_comb), 4)
    q_gain_all = round(float((len(all_comb) / t_max_s) * (1.0 - k_q * merged_rp) - max(indiv_fr[c] * (1.0 - k_q * indiv_rp_contam[c]) for c in cids)), 3)
    max_indiv = max(indiv_isi.values()) if indiv_isi else 0.0
    mean_dip = float(np.mean([r["ccg_dip_ratio"] for r in pair_rows]))
    min_cos = float(np.nanmin([r["cos_sim"] for r in pair_rows])) if any(np.isfinite(r["cos_sim"]) for r in pair_rows) else float("nan")
    min_overlap = float(np.min([r["time_overlap"] for r in pair_rows]))

    if q_gain_all > 0 and merged_isi <= max(0.015, max_indiv * 1.25) and mean_dip < 0.45 and (not np.isfinite(min_cos) or min_cos >= 0.85):
        verdict = "Strong Merge Candidate (Q_gain > 0 + 模板高相似 + phylib CCG 不应期凹陷)"
    elif merged_isi <= 0.03 and (min_overlap < 0.4 or any(abs(r["burst_asym"]) > 0.35 for r in pair_rows)):
        verdict = "Possible Drift / Burst Split (可能为电极漂移接力或 Burst 衰减分裂，建议复核波形)"
    else:
        verdict = "Do Not Merge (Q_gain <= 0 或合并后污染升高/缺乏同一神经元证据)"

    return {
        "cluster_ids": cids,
        "primary": primary,
        "individual_isi_viol": indiv_isi,
        "merged_isi_viol": merged_isi,
        "merged_rp_contam": merged_rp,
        "q_gain": q_gain_all,
        "merged_spikes": int(len(all_comb)),
        "pairs": pair_rows,
        "verdict": verdict,
    }


def _compute_official_template_metrics_for_cluster(
    wf_2d: np.ndarray,
    sr: float,
    channel_locations: np.ndarray | None = None,
    upsampling_factor: int = 10,
) -> dict[str, float]:
    """Compute official SpikeInterface `template.metrics` (10x upsampled, Bombcell-compatible)."""
    out: dict[str, float] = {}
    if wf_2d.ndim != 2 or wf_2d.shape[0] < 5 or wf_2d.shape[1] == 0 or sr <= 0.0:
        return out

    wfs = np.nan_to_num(np.asarray(wf_2d, dtype=np.float64), nan=0.0)
    ptps = np.ptp(wfs, axis=0)
    if float(np.max(ptps)) <= 1e-12:
        return {
            "num_positive_peaks": 0,
            "num_negative_peaks": 0,
            "peak_to_trough_duration": float("nan"),
            "waveform_baseline_flatness": float("nan"),
            "peak_after_to_trough_ratio": float("nan"),
        }

    main_ch = int(np.argmax(ptps))
    main_wf = wfs[:, main_ch]

    try:
        from scipy.signal import resample_poly
        from spikeinterface.metrics.template.metrics import (
            get_exp_decay,
            get_number_of_peaks,
            get_peak_to_trough_duration,
            get_trough_and_peak_idx,
            get_waveform_baseline_flatness,
            get_waveform_ratios,
            get_waveform_widths,
        )

        up = max(1, int(upsampling_factor))
        wf_up = resample_poly(main_wf, up=up, down=1) if up > 1 else main_wf
        sr_up = float(sr) * up

        peaks_info = get_trough_and_peak_idx(
            wf_up,
            sr_up,
            min_thresh_detect_peaks_troughs=0.3,
            edge_exclusion_ms=0.09,
            min_peak_trough_distance_ratio=0.2,
            min_extremum_distance_samples=3,
        )
        n_pos, n_neg = get_number_of_peaks(peaks_info)
        p2t_s = float(get_peak_to_trough_duration(peaks_info, sr_up))
        ratios = get_waveform_ratios(wf_up, peaks_info)
        widths = get_waveform_widths(peaks_info, sr_up)
        out["num_positive_peaks"] = int(n_pos)
        out["num_negative_peaks"] = int(n_neg)
        out["peak_to_trough_duration"] = p2t_s
        trough_idx = int(np.argmax(np.abs(wf_up)))
        trough_ms = float(trough_idx) / float(sr_up) * 1000.0
        baseline_end_ms = max(0.05, min(0.5, trough_ms - 0.15)) if trough_ms < 0.65 else 0.5
        flatness = float(get_waveform_baseline_flatness(wf_up, sr_up, baseline_window_ms=(0.0, baseline_end_ms)))
        out["waveform_baseline_flatness"] = flatness
        out.update({k: float(v) for k, v in ratios.items()})
        out.update({k: float(v) for k, v in widths.items()})

        if channel_locations is not None and channel_locations.shape[0] == wfs.shape[1] and wfs.shape[1] >= 8:
            try:
                ed = float(
                    get_exp_decay(
                        wfs,
                        np.asarray(channel_locations[:, :2], dtype=np.float64),
                        sampling_frequency=float(sr),
                        peak_function="ptp",
                        min_r2=0.5,
                        linear_fit=False,
                    )
                )
                out["exp_decay"] = ed
            except Exception:
                pass
    except Exception as exc:
        logger.debug(f"Official template.metrics skipped: {exc}")
    return out


def _fit_cellexplorer_acg_triple_exp(spike_samples: np.ndarray, sr: float) -> tuple[float, float]:
    """Exact CellExplorer `fit_ACG.m` (Petersen et al., Neuron 2021) triple-exponential fit on 0.5 ms ACG."""
    n_spk = int(len(spike_samples))
    if n_spk < 30 or sr <= 0.0:
        return float("nan"), float("nan")

    counts, edges = _compute_ccg_official(spike_samples, spike_samples, sr=sr, window_ms=50.0, bin_ms=0.5, same_cluster=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    pos_mask = centers > 0.0
    x = centers[pos_mask]
    bin_s = 0.0005
    y = counts[pos_mask].astype(np.float64) / max(n_spk * bin_s, 1e-12)
    if len(x) < 10 or float(np.max(y)) <= 0.0:
        return float("nan"), float("nan")

    def _triple_exp(t, a, b, c, d, e, f, g, h):
        return np.maximum(c * (np.exp(-(t - f) / a) - d * np.exp(-(t - f) / b)) + h * np.exp(-(t - f) / g) + e, 0.0)

    try:
        from scipy.optimize import curve_fit

        y_max = max(float(np.max(y)), 1.0)
        y_tail = float(np.mean(y[-10:])) if len(y) >= 10 else float(np.mean(y))
        p0 = [20.0, 2.0, y_max, 0.8, y_tail, 1.0, 4.0, y_max * 0.2]
        lb = [1.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0]
        ub = [500.0, 100.0, y_max * 20.0 + 10.0, 10.0, y_max * 5.0 + 10.0, 20.0, 50.0, y_max * 20.0 + 10.0]
        popt, _ = curve_fit(_triple_exp, x, y, p0=p0, bounds=(lb, ub), maxfev=5000)
        y_hat = _triple_exp(x, *popt)
        ss_res = float(np.sum((y - y_hat) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
        return round(float(popt[1]), 3), round(float(r2), 4)
    except Exception:
        return float("nan"), float("nan")


def _compute_official_qc_table(
    controller: Any,
    cluster_ids: Sequence[int] | None = None,
    max_sliding_rp_clusters: int = 200,
) -> tuple[Any, dict[str, Any]]:
    """Compute official Bombcell / IBL / Allen OpenScope / CellExplorer QC metrics & labels."""
    import pandas as pd

    clustering = getattr(getattr(controller, "supervisor", None), "clustering", None)
    model = getattr(controller, "model", None)
    if clustering is None or model is None:
        raise ValueError("Controller supervisor/model not ready.")

    all_cids = list(getattr(clustering, "cluster_ids", []))
    cids = _normalize_cluster_ids(cluster_ids) if cluster_ids is not None else [int(c) for c in all_cids]
    if not cids:
        return pd.DataFrame(), {"criteria": {}}

    sr = float(getattr(model, "sample_rate", 20000.0) or 20000.0)
    duration_s = float(getattr(model, "duration", 0.0) or 0.0)
    spike_samples_all = np.asarray(getattr(model, "spike_samples", []), dtype=np.int64)
    if duration_s <= 0.0 and len(spike_samples_all):
        duration_s = max(1.0, float(np.max(spike_samples_all)) / sr)
    total_samples = max(1, int(round(duration_s * sr)))
    amps_all = getattr(model, "amplitudes", None)

    # Check optional official SpikeInterface APIs
    si_misc = None
    si_cur = None
    si_numpy_sorting = None
    try:
        from spikeinterface.core import NumpySorting as _NumpySorting
        import spikeinterface.curation as _si_cur
        import spikeinterface.metrics.quality.misc_metrics as _si_misc

        si_misc = _si_misc
        si_cur = _si_cur
        si_numpy_sorting = _NumpySorting
    except Exception:
        pass

    # Pre-load any cluster_* labels/TSV metrics already attached to supervisor
    sup = getattr(controller, "supervisor", None)
    cluster_meta = getattr(sup, "cluster_meta", None)
    meta_fields = [f for f in getattr(cluster_meta, "fields", ()) if f != "group"] if cluster_meta else []

    bin_dur_s = min(60.0, max(1.0, duration_s / 10.0)) if duration_s > 0 else 1.0
    bin_edges = np.linspace(0.0, max(total_samples, 2), max(2, int(round(duration_s / bin_dur_s)) + 1))

    rows: list[dict[str, Any]] = []
    compute_sliding = si_misc is not None and si_numpy_sorting is not None and len(cids) <= int(max_sliding_rp_clusters)

    for cid in cids:
        sids = _get_live_spike_ids(controller, [cid])
        smp = np.sort(spike_samples_all[sids]) if len(sids) and len(spike_samples_all) > int(np.max(sids)) else np.zeros(0, dtype=np.int64)
        n_spk = int(len(smp))
        fr = float(n_spk / duration_s) if duration_s > 0 else 0.0
        cur_group = (cluster_meta.get("group", cid) if cluster_meta else None) or "unsorted"

        # Presence ratio (official SI misc_metrics.presence_ratio when available)
        if n_spk == 0:
            pres = 0.0
        elif si_misc is not None and hasattr(si_misc, "presence_ratio"):
            pres = float(si_misc.presence_ratio(smp, bin_edges=bin_edges, bin_n_spikes_thres=0))
        else:
            h, _ = np.histogram(smp, bins=bin_edges)
            pres = float(np.sum(h > 0) / max(len(bin_edges) - 1, 1))

        # ISI violations & Hill RP contamination (official SI misc_metrics)
        t_r_s = 0.0015
        t_c_s = 0.0002
        if n_spk >= 2:
            if si_misc is not None and hasattr(si_misc, "isi_violations"):
                isi_ratio, _, n_v = si_misc.isi_violations([smp / sr], total_duration_s=duration_s, isi_threshold_s=t_r_s, min_isi_s=t_c_s)
                n_v = int(n_v)
                isi_ratio = float(isi_ratio)
            else:
                isis = np.diff(smp) / sr
                n_v = int(np.sum(isis < t_r_s))
                viol_t = 2.0 * n_spk * (t_r_s - t_c_s)
                isi_ratio = float((n_v / max(viol_t, 1e-12)) / max(n_spk / max(duration_s, 1e-9), 1e-12))
            if si_misc is not None and hasattr(si_misc, "_compute_rp_contamination_one_unit"):
                rp_cont = float(
                    si_misc._compute_rp_contamination_one_unit(
                        n_v, n_spk, total_samples, int(round(t_c_s * sr)), int(round(t_r_s * sr))
                    )
                )
            else:
                rp_cont = float(min(1.0, isi_ratio))
            isi_viol_frac = round(float(n_v / n_spk), 5)
        else:
            isi_ratio = float("nan")
            rp_cont = float("nan")
            isi_viol_frac = 0.0

        # Sliding RP violation (official IBL metric via SI)
        sliding_rp = float("nan")
        if compute_sliding and n_spk >= 20 and duration_s >= 2.0:
            try:
                one_sort = si_numpy_sorting.from_samples_and_labels([smp], [np.zeros(n_spk, dtype=np.int32)], sampling_frequency=sr)
                sliding_rp = float(si_misc.slidingRP_violations(one_sort, duration=duration_s, window_size_s=min(1.0, duration_s / 2.0)))
            except Exception:
                sliding_rp = float("nan")

        # Amplitude median, cutoff & IBL noise cutoff (both cutoff & ratio!)
        amp_med = float("nan")
        amp_cut = float("nan")
        noise_cut = float("nan")
        noise_cut_ratio = float("nan")
        if amps_all is not None and n_spk > 0 and len(amps_all) > int(np.max(sids)):
            ua = np.asarray(amps_all[sids], dtype=np.float64)
            ua = ua[np.isfinite(ua)]
            if len(ua):
                amp_med = float(np.median(ua))
                if si_misc is not None and hasattr(si_misc, "amplitude_cutoff") and len(ua) >= 500:
                    try:
                        amp_cut = float(si_misc.amplitude_cutoff(ua, num_histogram_bins=100))
                    except Exception:
                        amp_cut = float("nan")
                if si_misc is not None and hasattr(si_misc, "_noise_cutoff") and len(ua) >= 50:
                    try:
                        nc_val, nc_ratio = si_misc._noise_cutoff(ua, n_bins=min(100, max(10, len(ua) // 5)))
                        noise_cut = float(nc_val)
                        noise_cut_ratio = float(nc_ratio)
                    except Exception:
                        noise_cut = float("nan")
                        noise_cut_ratio = float("nan")

        # Live official SpikeInterface template.metrics (10x upsampled) for full Bombcell + t2p
        tm_dict: dict[str, float] = {}
        t2p = 0.0
        if hasattr(controller, "_get_mean_waveforms"):
            try:
                mw = controller._get_mean_waveforms(cid)
                data = getattr(mw, "data", None) if mw is not None else None
                if data is not None and data.ndim == 3 and data.shape[0] > 0 and data.shape[1] >= 3 and data.shape[2] > 0:
                    wf_2d = np.nan_to_num(np.asarray(data[0], dtype=np.float64), nan=0.0)
                    ch_locs = getattr(model, "channel_positions", None)
                    tm_dict = _compute_official_template_metrics_for_cluster(wf_2d, sr=sr, channel_locations=ch_locs, upsampling_factor=10)
                    p2t_s = tm_dict.get("peak_to_trough_duration", float("nan"))
                    if isinstance(p2t_s, float) and np.isfinite(p2t_s) and p2t_s > 0.0:
                        t2p = round(p2t_s * 1000.0, 3)
                    else:
                        best_ch = int(np.argmax(np.ptp(wf_2d, axis=0)))
                        t2p = _compute_t2p_ms(wf_2d[:, best_ch], sr=sr)
            except Exception:
                t2p = 0.0

        burst_idx = _compute_burst_index(smp, sr=sr) if n_spk >= 10 else 0.0
        tau_rise, acg_r2 = _fit_cellexplorer_acg_triple_exp(smp, sr=sr)

        row: dict[str, Any] = {
            "cluster_id": cid,
            "cur_group": cur_group,
            "num_spikes": n_spk,
            "firing_rate": round(fr, 3),
            "presence_ratio": round(pres, 4),
            "isi_viol_frac": isi_viol_frac,
            "isi_violations_ratio": round(isi_ratio, 4) if np.isfinite(isi_ratio) else float("nan"),
            "rp_contamination": round(rp_cont, 4) if np.isfinite(rp_cont) else float("nan"),
            "sliding_rp_violation": round(sliding_rp, 4) if np.isfinite(sliding_rp) else float("nan"),
            "amplitude_median": round(amp_med, 3) if np.isfinite(amp_med) else float("nan"),
            "amplitude_cutoff": round(amp_cut, 4) if np.isfinite(amp_cut) else float("nan"),
            "noise_cutoff": round(noise_cut, 3) if np.isfinite(noise_cut) else float("nan"),
            "noise_cutoff_ratio": round(noise_cut_ratio, 4) if np.isfinite(noise_cut_ratio) else float("nan"),
            "t2p_ms": t2p,
            "peak_to_trough_duration": round(t2p / 1000.0, 6) if t2p > 0 else float("nan"),
            "burst_idx": burst_idx,
            "acg_tau_rise_ms": tau_rise,
            "acg_fit_r2": acg_r2,
        }
        for k_tm, v_tm in tm_dict.items():
            if k_tm not in row or (isinstance(row[k_tm], float) and not np.isfinite(row[k_tm])):
                row[k_tm] = v_tm
        # Merge any pre-computed disk/supervisor metrics (e.g., snr, isolation_distance, l_ratio, drift_ptp)
        for mf in meta_fields:
            if mf not in row or (isinstance(row[mf], float) and not np.isfinite(row[mf])):
                val = cluster_meta.get(mf, cid)
                if val is not None:
                    row[mf] = val
        rows.append(row)

    df = pd.DataFrame(rows).set_index("cluster_id")
    numeric_cols = [
        "num_spikes", "firing_rate", "presence_ratio", "isi_violations_ratio", "rp_contamination",
        "sliding_rp_violation", "amplitude_median", "amplitude_cutoff", "noise_cutoff", "noise_cutoff_ratio",
        "peak_to_trough_duration", "snr", "isolation_distance", "l_ratio", "drift_ptp", "exp_decay",
        "num_positive_peaks", "num_negative_peaks", "waveform_baseline_flatness",
        "peak_after_to_trough_ratio", "peak_before_to_trough_ratio", "peak_before_to_peak_after_ratio",
        "main_peak_to_trough_ratio", "peak_before_width", "trough_width", "peak_after_width",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # -------------------------------------------------------------------------
    # Official Standard 1: Bombcell (`spikeinterface.curation.bombcell_label_units`)
    # -------------------------------------------------------------------------
    bc_labels = pd.Series("unknown", index=df.index, dtype=object)
    bc_active: dict[str, Any] = {}
    bc_active_names: list[str] = []
    bc_skipped_names: list[str] = []
    if si_cur is not None and hasattr(si_cur, "bombcell_label_units"):
        th = si_cur.bombcell_get_default_thresholds()
        if not df["sliding_rp_violation"].notna().any():
            th["mua"].pop("sliding_rp_violation", None)
            th["mua"]["rp_contamination"] = {"greater": None, "less": 0.1}
        med_amp_all = float(df["amplitude_median"].abs().median()) if df["amplitude_median"].notna().any() else 0.0
        if med_amp_all < 10.0:
            th["mua"].pop("amplitude_median", None)
        for sec in ("noise", "mua", "non-somatic"):
            sec_d = th.get(sec, {})
            for k in list(sec_d.keys()):
                if k not in df.columns or not df[k].notna().any():
                    sec_d.pop(k, None)
                    bc_skipped_names.append(f"{sec}.{k}")
                else:
                    bc_active_names.append(f"{sec}.{k}")
        bc_active = th
        bc_res = si_cur.bombcell_label_units(external_metrics=df, thresholds=th)
        bc_col = "bombcell_label" if "bombcell_label" in bc_res.columns else ("label" if "label" in bc_res.columns else bc_res.columns[0])
        bc_labels = bc_res[bc_col]

    # -------------------------------------------------------------------------
    # Official Standard 2: IBL (`brainbox` dual-condition noise_cutoff + slidingRP + amp)
    # -------------------------------------------------------------------------
    ibl_rules: list[str] = []
    use_sliding_ibl = bool(df["sliding_rp_violation"].notna().any())
    use_rp_ibl = (not use_sliding_ibl) and bool(df["rp_contamination"].notna().any())
    use_nc_ibl = bool(df["noise_cutoff"].notna().any())
    use_amp_ibl = bool(df["amplitude_median"].notna().any() and float(df["amplitude_median"].abs().median()) >= 10.0)
    if use_sliding_ibl:
        ibl_rules.append("sliding_rp_violation <= 0.1")
    elif use_rp_ibl:
        ibl_rules.append("rp_contamination <= 0.1 (fallback)")
    if use_nc_ibl:
        ibl_rules.append("(noise_cutoff <= 5.0 OR noise_cutoff_ratio <= 0.1)")
    if use_amp_ibl:
        ibl_rules.append("|amplitude_median| >= 50 uV")

    ibl_vals: list[str] = []
    for _, r in df.iterrows():
        ok = True
        if use_sliding_ibl:
            v = r["sliding_rp_violation"]
            ok &= (np.isfinite(v) and v <= 0.1)
        elif use_rp_ibl:
            v = r["rp_contamination"]
            if np.isfinite(v):
                ok &= (v <= 0.1)
        if use_nc_ibl:
            nc_v = r["noise_cutoff"]
            nc_r = r["noise_cutoff_ratio"]
            if np.isfinite(nc_v) or np.isfinite(nc_r):
                ok &= ((np.isfinite(nc_v) and nc_v <= 5.0) or (np.isfinite(nc_r) and nc_r <= 0.1))
        if use_amp_ibl:
            av = r["amplitude_median"]
            if np.isfinite(av):
                ok &= (abs(av) >= 50.0)
        ibl_vals.append("good" if ok else "mua")
    ibl_labels = pd.Series(ibl_vals, index=df.index, dtype=object)

    # -------------------------------------------------------------------------
    # Official Standard 3: Allen OpenScope (`threshold_metrics_label_units`)
    # -------------------------------------------------------------------------
    allen_th: dict[str, dict[str, Any]] = {"presence_ratio": {"greater": 0.9, "less": None}}
    if df["isi_violations_ratio"].notna().any():
        allen_th["isi_violations_ratio"] = {"greater": None, "less": 0.5}
    if df["amplitude_cutoff"].notna().any():
        allen_th["amplitude_cutoff"] = {"greater": None, "less": 0.1}

    if si_cur is not None and hasattr(si_cur, "threshold_metrics_label_units"):
        allen_labels = si_cur.threshold_metrics_label_units(
            df, allen_th, pass_label="good", fail_label="mua", nan_policy="ignore"
        )["label"]
    else:
        allen_labels = pd.Series("good", index=df.index, dtype=object)

    # -------------------------------------------------------------------------
    # Standard 4: CellExplorer (`fit_ACG.m` exact triple-exp port, Petersen et al. Neuron 2021)
    # -------------------------------------------------------------------------
    ce_types: list[str] = []
    for _, r in df.iterrows():
        t2p_v = float(r.get("t2p_ms", 0.0) or 0.0)
        tau_v = float(r.get("acg_tau_rise_ms", float("nan")))
        r2_v = float(r.get("acg_fit_r2", float("nan")))
        if 0.0 < t2p_v <= 0.425:
            ce_types.append("Narrow Interneuron")
        elif t2p_v > 0.425 and np.isfinite(tau_v) and tau_v > 6.0 and (not np.isfinite(r2_v) or r2_v >= 0.4):
            ce_types.append("Wide Interneuron")
        elif t2p_v > 0.425:
            ce_types.append("Pyramidal Cell")
        else:
            ce_types.append("Unknown")

    df["bombcell_label"] = bc_labels.values
    df["ibl_label"] = ibl_labels.values
    df["allen_label"] = allen_labels.values
    df["cellexplorer_type"] = ce_types
    return df, {
        "bombcell": bc_active,
        "bombcell_active_metrics": bc_active_names,
        "bombcell_skipped_metrics": bc_skipped_names,
        "ibl": ibl_rules,
        "allen": allen_th,
    }


# =============================================================================
# Column Manager Preferences & Presets (`Ctrl+Shift+C`)
# =============================================================================
COLUMN_PREFS_PATH = Path.home() / ".phy" / "invivo_column_prefs.json"

COLUMN_PRESETS: dict[str, set[str] | None] = {
    "minimal": {"id", "group", "sh", "ch", "n_spikes", "fr", "amp", "isi_viol", "cell_type", "similarity"},
    "standard": {
        "id", "group", "sh", "ch", "depth", "n_spikes", "fr", "amp",
        "snr", "isi_viol", "t2p_ms", "burst_idx", "cell_type", "similarity",
    },
    "all": None,
}


def load_column_prefs(path: Path | None = None) -> dict[str, Any] | None:
    p = path or COLUMN_PREFS_PATH
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def save_column_prefs(hidden_columns: Sequence[str], preset: str = "custom", path: Path | None = None) -> Path:
    p = path or COLUMN_PREFS_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {"preset": str(preset), "hidden_columns": sorted({str(c) for c in hidden_columns if c not in ("id", "similarity")})}
    p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return p


def _apply_hidden_columns_to_table(table_widget: Any, hidden_set: set[str]) -> None:
    cols = list(getattr(table_widget, "columns", ()) or ())
    tv = getattr(table_widget, "table_view", None)
    if not cols or tv is None or not hasattr(tv, "setColumnHidden"):
        return
    for idx, col in enumerate(cols):
        hide = (col in hidden_set) and (col not in ("id", "similarity"))
        tv.setColumnHidden(idx, bool(hide))


def _compute_hidden_set_for_preset(columns: Sequence[str], preset: str) -> set[str]:
    keep = COLUMN_PRESETS.get(preset)
    if keep is None:
        return set()
    return {c for c in columns if c not in keep and c not in ("id", "similarity")}


# =============================================================================
# Live Official SpikeInterface Auto-Merge Engine (`auto_merge_suggestions.tsv`)
# =============================================================================
DEFAULT_AUTOMERGE_PREFS_PATH = Path.home() / ".phy" / "invivo_automerge_prefs.json"
AUTOMERGE_VALID_MODES = ("realtime", "on_save", "manual")
AUTOMERGE_VALID_PRESETS = ("both", "all", "similarity_correlograms", "temporal_splits", "x_contaminations")
AUTOMERGE_DEFAULT_PREFS: dict[str, Any] = {
    "update_mode": "realtime",
    "preset": "both",
    "exclude_noise": True,
    "exclude_mua": False,
    "debounce_ms": 1500,
}


def load_automerge_prefs(path: Path | None = None) -> dict[str, Any]:
    """Load persisted live auto-merge preferences from `~/.phy/invivo_automerge_prefs.json`."""
    p = path or DEFAULT_AUTOMERGE_PREFS_PATH
    prefs = dict(AUTOMERGE_DEFAULT_PREFS)
    if p.is_file():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                if data.get("update_mode") in AUTOMERGE_VALID_MODES:
                    prefs["update_mode"] = data["update_mode"]
                if data.get("preset") in AUTOMERGE_VALID_PRESETS:
                    prefs["preset"] = data["preset"]
                if "exclude_noise" in data:
                    prefs["exclude_noise"] = bool(data["exclude_noise"])
                if "exclude_mua" in data:
                    prefs["exclude_mua"] = bool(data["exclude_mua"])
                if "debounce_ms" in data:
                    prefs["debounce_ms"] = max(200, min(10000, int(data["debounce_ms"])))
        except Exception as exc:
            logger.debug(f"Could not read automerge prefs from {p}: {exc}")
    return prefs


def save_automerge_prefs(prefs: dict[str, Any], path: Path | None = None) -> Path:
    """Persist live auto-merge preferences to `~/.phy/invivo_automerge_prefs.json`."""
    p = path or DEFAULT_AUTOMERGE_PREFS_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    clean = {
        "update_mode": prefs.get("update_mode", "realtime") if prefs.get("update_mode") in AUTOMERGE_VALID_MODES else "realtime",
        "preset": prefs.get("preset", "both") if prefs.get("preset") in AUTOMERGE_VALID_PRESETS else "both",
        "exclude_noise": bool(prefs.get("exclude_noise", True)),
        "exclude_mua": bool(prefs.get("exclude_mua", False)),
        "debounce_ms": max(200, min(10000, int(prefs.get("debounce_ms", 1500)))),
    }
    p.write_text(json.dumps(clean, indent=2, ensure_ascii=False), encoding="utf-8")
    return p


def _ensure_si_numpy1_argsort_compat() -> None:
    """Thread-safe one-time `np.argsort(..., stable=True)` compat for SpikeInterface>=0.105 on NumPy 1.x."""
    if tuple(int(x) for x in np.__version__.split(".")[:2]) >= (2, 0):
        return
    if getattr(np.argsort, "_invivo_stable_compat", False):
        return

    orig_argsort = np.argsort

    def _argsort_compat(a, axis=-1, kind=None, order=None, *, stable=None):
        if stable is not None and kind is None:
            kind = "stable" if stable else "quicksort"
        return orig_argsort(a, axis=axis, kind=kind, order=order)

    _argsort_compat._invivo_stable_compat = True  # type: ignore[attr-defined]
    np.argsort = _argsort_compat


@contextlib.contextmanager
def _si_numpy1_compat():
    """Ensure NumPy 1.x argsort compat is installed without cross-thread global mutation."""
    _ensure_si_numpy1_argsort_compat()
    yield


def _parse_params_py_dat_info(dir_path: Path) -> dict[str, Any]:
    """Parse `params.py` safely via AST to resolve `dat_path`, `dtype`, `n_channels_dat`, and `offset`."""
    info: dict[str, Any] = {"dat_path": None, "dtype": "int16", "n_channels_dat": 0, "offset": 0}
    params_py = dir_path / "params.py"
    if not params_py.is_file():
        return info
    try:
        tree = ast.parse(params_py.read_text(encoding="utf-8"), filename=str(params_py))
        parsed: dict[str, Any] = {}
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                try:
                    parsed[node.targets[0].id] = ast.literal_eval(node.value)
                except Exception:
                    pass
        if "dtype" in parsed and parsed["dtype"]:
            info["dtype"] = str(parsed["dtype"])
        if "n_channels_dat" in parsed and parsed["n_channels_dat"]:
            info["n_channels_dat"] = int(parsed["n_channels_dat"])
        if "offset" in parsed and parsed["offset"] is not None:
            info["offset"] = int(parsed["offset"])
        raw_dp = parsed.get("dat_path")
        if isinstance(raw_dp, (list, tuple)) and raw_dp:
            raw_dp = raw_dp[0]
        if isinstance(raw_dp, str) and raw_dp.strip():
            cand = Path(raw_dp)
            if not cand.is_absolute():
                cand = (dir_path / cand).resolve()
            if cand.is_file():
                info["dat_path"] = cand
    except Exception as exc:
        logger.debug(f"Could not parse params.py at {params_py}: {exc}")
    if info["dat_path"] is None and (dir_path / "recording.dat").is_file():
        info["dat_path"] = (dir_path / "recording.dat").resolve()
    return info


def _capture_live_automerge_snapshot(
    controller: Any,
    exclude_noise: bool = True,
    exclude_mua: bool = False,
    generation: int = 0,
) -> dict[str, Any]:
    """Capture a thread-safe copy of live Phy clustering, metadata, and file paths on the Qt main thread."""
    model = getattr(controller, "model", None)
    sup = getattr(controller, "supervisor", None)
    clustering = getattr(sup, "clustering", None)
    if model is None or clustering is None:
        raise RuntimeError("Phy controller model/clustering is unavailable.")

    dir_path = Path(getattr(model, "dir_path", ".")).resolve()
    sr = float(getattr(model, "sample_rate", 20000.0) or 20000.0)
    spike_samples = np.asarray(getattr(model, "spike_samples", np.zeros(0, dtype=np.int64)), dtype=np.int64).copy()
    spike_clusters = np.asarray(getattr(clustering, "spike_clusters", np.zeros(0, dtype=np.int64)), dtype=np.int64).copy()
    live_cids = [int(c) for c in getattr(clustering, "cluster_ids", np.unique(spike_clusters))]
    dur_s = float(getattr(model, "duration", 0.0) or 0.0)
    if dur_s <= 0.0 and len(spike_samples) > 0:
        dur_s = float(np.max(spike_samples) + 1) / sr

    cmeta = getattr(sup, "cluster_meta", None)
    cluster_groups: dict[int, str] = {}
    for cid in live_cids:
        grp = "unsorted"
        if cmeta is not None and hasattr(cmeta, "get"):
            try:
                val = cmeta.get("group", cid)
                if val is not None and str(val).strip():
                    grp = str(val).strip().lower()
            except Exception:
                pass
        cluster_groups[cid] = grp

    ch_pos = getattr(model, "channel_positions", None)
    if ch_pos is None and (dir_path / "channel_positions.npy").is_file():
        ch_pos = np.load(dir_path / "channel_positions.npy")
    ch_pos_arr = np.asarray(ch_pos, dtype=np.float32).copy() if ch_pos is not None else np.zeros((0, 2), dtype=np.float32)

    n_ch = int(ch_pos_arr.shape[0]) if ch_pos_arr.ndim == 2 and ch_pos_arr.shape[0] > 0 else int(
        getattr(model, "n_channels", 0) or 0
    )
    if n_ch == 0 and (dir_path / "channel_map.npy").is_file():
        n_ch = int(len(np.load(dir_path / "channel_map.npy")))
    if ch_pos_arr.shape[0] != n_ch and n_ch > 0:
        ch_pos_arr = np.column_stack([np.zeros(n_ch, dtype=np.float32), np.arange(n_ch, dtype=np.float32) * 25.0])

    ch_shanks = getattr(model, "channel_shanks", None)
    if ch_shanks is None:
        for cand_name in ("channel_shanks.npy", "channel_groups.npy"):
            if (dir_path / cand_name).is_file():
                ch_shanks = np.load(dir_path / cand_name)
                break
    ch_shanks_arr = (
        np.asarray(ch_shanks, dtype=np.int32).ravel()[:n_ch].copy()
        if ch_shanks is not None and len(ch_shanks) >= n_ch
        else np.zeros(n_ch, dtype=np.int32)
    )

    ch_map = getattr(model, "channel_mapping", None)
    if ch_map is None and (dir_path / "channel_map.npy").is_file():
        ch_map = np.load(dir_path / "channel_map.npy")
    ch_map_arr = (
        np.asarray(ch_map, dtype=np.int32).ravel()[:n_ch].copy()
        if ch_map is not None and len(ch_map) >= n_ch
        else np.arange(n_ch, dtype=np.int32)
    )

    dat_info = _parse_params_py_dat_info(dir_path)
    if dat_info["dat_path"] is None:
        dp = getattr(model, "dat_path", None)
        if dp:
            cand = Path(dp[0] if isinstance(dp, (list, tuple)) else dp)
            if not cand.is_absolute():
                cand = (dir_path / cand).resolve()
            if cand.is_file():
                dat_info["dat_path"] = cand
    if dat_info["n_channels_dat"] <= 0:
        dat_info["n_channels_dat"] = int(getattr(model, "n_channels_dat", 0) or (int(np.max(ch_map_arr)) + 1 if len(ch_map_arr) else n_ch))

    static_templates = getattr(model, "templates", None)
    n_win = int(static_templates.shape[1]) if static_templates is not None and getattr(static_templates, "ndim", 0) >= 2 else 0
    if n_win <= 0:
        for wf_name in ("raw_waveforms.npy", "_phy_spikes_subset.waveforms.npy"):
            wf_p = dir_path / wf_name
            if wf_p.is_file():
                try:
                    mm = np.load(wf_p, mmap_mode="r")
                    try:
                        if mm.ndim == 3 and mm.shape[1] >= 10:
                            n_win = int(mm.shape[1])
                    finally:
                        m_obj = getattr(mm, "_mmap", None)
                        if m_obj is not None:
                            m_obj.close()
                    if n_win > 0:
                        break
                except Exception:
                    pass
    if n_win <= 0:
        n_win = max(20, int(round(0.003 * sr)))

    if n_win <= 64 and sr >= 35000.0:
        nbefore = min(n_win - 2, max(1, int(round(0.0004 * sr))))
    else:
        nbefore = min(n_win - 2, max(1, int(round(0.001 * sr))))

    st_arr = getattr(model, "spike_templates", None)
    spike_templates_copy = np.asarray(st_arr, dtype=np.int32).ravel().copy() if st_arr is not None and len(st_arr) == len(spike_samples) else None
    static_tmpl_copy = np.asarray(static_templates, dtype=np.float32).copy() if static_templates is not None else None
    tmpl_ind_copy = np.load(dir_path / "template_ind.npy").copy() if (dir_path / "template_ind.npy").is_file() else None
    w_inv_copy = np.load(dir_path / "whitening_mat_inv.npy").astype(np.float32).copy() if (dir_path / "whitening_mat_inv.npy").is_file() else None

    gain_to_uv: float | None = None
    meta_path = dir_path.parent / "sorting_metadata.json"
    if meta_path.is_file():
        try:
            meta_json = json.loads(meta_path.read_text(encoding="utf-8"))
            g_val = (meta_json.get("parameters") or {}).get("gain_to_uv")
            if g_val is not None and float(g_val) > 0:
                gain_to_uv = float(g_val)
        except Exception:
            pass

    return {
        "dir_path": dir_path,
        "sample_rate": sr,
        "spike_samples": spike_samples,
        "spike_clusters": spike_clusters,
        "live_cids": live_cids,
        "duration_sec": dur_s,
        "cluster_groups": cluster_groups,
        "n_channels": n_ch,
        "channel_positions": ch_pos_arr,
        "channel_shanks": ch_shanks_arr,
        "channel_mapping": ch_map_arr,
        "dat_info": dat_info,
        "n_win": n_win,
        "nbefore": nbefore,
        "spike_templates": spike_templates_copy,
        "static_templates": static_tmpl_copy,
        "template_ind": tmpl_ind_copy,
        "whitening_mat_inv": w_inv_copy,
        "gain_to_uv": gain_to_uv,
        "exclude_noise": bool(exclude_noise),
        "exclude_mua": bool(exclude_mua),
        "generation": int(generation),
    }


def _resolve_unit_wire_channels(
    sids: np.ndarray,
    n_wires: int,
    n_ch: int,
    ch_shanks: np.ndarray,
    sub_sp_sorted: np.ndarray | None,
    sub_sp_order: np.ndarray | None,
    sub_ch: np.ndarray | None,
    spike_templates: np.ndarray | None,
    template_ind: np.ndarray | None,
) -> np.ndarray | None:
    """Resolve physical `(n_wires,)` channel indices for a sparse/tetrode-snippet cluster."""
    if n_wires == n_ch:
        return np.arange(n_ch, dtype=np.int64)
    if sub_sp_sorted is not None and sub_ch is not None and len(sub_sp_sorted) > 0:
        pos = np.searchsorted(sub_sp_sorted, sids[: min(len(sids), 64)])
        valid = (pos < len(sub_sp_sorted)) & (sub_sp_sorted[np.minimum(pos, len(sub_sp_sorted) - 1)] == sids[: min(len(sids), 64)])
        if np.any(valid):
            orig_i = sub_sp_order[pos[valid][0]]
            chs = np.asarray(sub_ch[orig_i], dtype=np.int64).ravel()
            chs = chs[(chs >= 0) & (chs < n_ch)]
            if len(chs) == n_wires:
                return chs
    if spike_templates is not None and template_ind is not None and len(spike_templates) > int(sids[0]):
        tid = int(spike_templates[int(sids[0])])
        if 0 <= tid < len(template_ind):
            chs = np.asarray(template_ind[tid], dtype=np.int64).ravel()
            chs = chs[(chs >= 0) & (chs < n_ch)]
            if len(chs) == n_wires:
                return chs
    return None


def _build_dense_precomputed_templates(snapshot: dict[str, Any]) -> np.ndarray | None:
    """Scatter sparse `templates.npy` (+ `template_ind.npy`) into dense `(n_tmpl, n_win, n_ch)` and unwhiten if needed."""
    raw_t = snapshot.get("static_templates")
    if raw_t is None or raw_t.ndim != 3 or raw_t.shape[0] == 0:
        return None
    n_t, n_w, n_tc = raw_t.shape
    n_ch = int(snapshot["n_channels"])
    t_ind = snapshot.get("template_ind")
    if n_tc == n_ch:
        dense = raw_t.astype(np.float32, copy=True)
    elif t_ind is not None and t_ind.shape[0] == n_t and t_ind.shape[1] == n_tc:
        dense = np.zeros((n_t, n_w, n_ch), dtype=np.float32)
        for tid in range(n_t):
            chs = np.asarray(t_ind[tid], dtype=np.int64)
            valid = (chs >= 0) & (chs < n_ch)
            if np.any(valid):
                dense[tid][:, chs[valid]] = raw_t[tid][:, valid]
    else:
        return None

    w_inv = snapshot.get("whitening_mat_inv")
    if w_inv is not None and w_inv.shape == (n_ch, n_ch):
        if not np.allclose(w_inv, np.eye(n_ch, dtype=np.float32), atol=1e-3):
            dense = np.einsum("twc,dc->twd", dense, w_inv).astype(np.float32)
    return dense


def _compute_live_templates_from_snapshot(
    snapshot: dict[str, Any],
    template_cache: dict[tuple[int, int, int, int, int], tuple[np.ndarray, str]] | None = None,
    max_spikes_per_unit: int = 150,
    progress_cb: Any = None,
) -> tuple[list[int], np.ndarray, dict[str, Any], dict[int, tuple[int, int, int, int, int]]]:
    """Compute live per-cluster `(n_win, n_ch)` mean templates incrementally.

    - Unchanged or purely-merged clusters reuse official precomputed `templates.npy` in <1 ms (zero HDD seeks).
    - Split / reclustered / stripped clusters recompute via official `si.read_binary` / `raw_waveforms.npy` / `_phy_spikes_subset`.
    """
    dir_path: Path = snapshot["dir_path"]
    spike_clusters: np.ndarray = snapshot["spike_clusters"]
    cluster_groups: dict[int, str] = snapshot["cluster_groups"]
    n_ch: int = snapshot["n_channels"]
    n_win: int = snapshot["n_win"]
    nbefore: int = snapshot["nbefore"]
    ch_shanks: np.ndarray = snapshot["channel_shanks"]
    ch_map: np.ndarray = snapshot["channel_mapping"]
    ch_pos: np.ndarray = snapshot["channel_positions"]
    spike_samples: np.ndarray = snapshot["spike_samples"]
    spike_templates: np.ndarray | None = snapshot.get("spike_templates")

    active_cids: list[int] = []
    n_excluded = 0
    for cid in snapshot["live_cids"]:
        grp = cluster_groups.get(cid, "unsorted")
        if snapshot["exclude_noise"] and grp == "noise":
            n_excluded += 1
            continue
        if snapshot["exclude_mua"] and grp == "mua":
            n_excluded += 1
            continue
        active_cids.append(cid)

    if not active_cids or n_ch <= 0:
        return [], np.zeros((0, n_win, max(1, n_ch)), dtype=np.float32), {
            "source": "none",
            "cache_hits": 0,
            "recomputed": 0,
            "n_excluded": n_excluded,
        }, {}

    cid_to_sids: dict[int, np.ndarray] = {}
    cid_to_sig: dict[int, tuple[int, int, int, int, int]] = {}
    active_set = set(active_cids)
    mask_act = np.isin(spike_clusters, np.asarray(active_cids, dtype=np.int64))
    act_idx = np.flatnonzero(mask_act)
    act_cls = spike_clusters[act_idx]
    order = np.argsort(act_cls, kind="mergesort")
    sorted_cls = act_cls[order]
    sorted_idx = act_idx[order]
    uniq_cls, starts, counts = np.unique(sorted_cls, return_index=True, return_counts=True)
    for uc, st_i, cnt in zip(uniq_cls, starts, counts):
        c_int = int(uc)
        if c_int not in active_set or int(cnt) <= 0:
            continue
        sids = np.sort(sorted_idx[st_i : st_i + cnt])
        cid_to_sids[c_int] = sids
        cid_to_sig[c_int] = (c_int, int(len(sids)), int(sids[0]), int(sids[-1]), int(np.sum(sids)))

    active_cids = [c for c in active_cids if c in cid_to_sids]
    if not active_cids:
        return [], np.zeros((0, n_win, n_ch), dtype=np.float32), {
            "source": "none",
            "cache_hits": 0,
            "recomputed": 0,
            "n_excluded": n_excluded,
        }, {}

    if template_cache is not None:
        valid_sigs = set(cid_to_sig.values())
        for stale_k in [k for k in list(template_cache.keys()) if k not in valid_sigs]:
            del template_cache[stale_k]

    dense_pre_tmpls = _build_dense_precomputed_templates(snapshot)
    tmpl_total_counts: np.ndarray | None = None
    if dense_pre_tmpls is not None and spike_templates is not None:
        valid_st = spike_templates[spike_templates >= 0]
        if len(valid_st) > 0:
            tmpl_total_counts = np.bincount(valid_st, minlength=dense_pre_tmpls.shape[0])

    templates_out = np.zeros((len(active_cids), n_win, n_ch), dtype=np.float32)
    cache_hits = 0
    recomputed = 0
    sources_used: list[str] = []
    misses: list[tuple[int, int]] = []

    for out_i, cid in enumerate(active_cids):
        sig = cid_to_sig[cid]
        if template_cache is not None and sig in template_cache:
            cached_arr, cached_src = template_cache[sig]
            if cached_arr.shape == (n_win, n_ch):
                templates_out[out_i] = cached_arr
                sources_used.append(cached_src)
                cache_hits += 1
                continue

        sids = cid_to_sids[cid]
        # Fast official path: if every spike_template inside `cid` is >=98% intact (unchanged or pure merge),
        # compute exact spike-count weighted mean directly from official `templates.npy` (zero disk seeks).
        if dense_pre_tmpls is not None and spike_templates is not None and tmpl_total_counts is not None:
            tids = spike_templates[sids]
            u_tids, t_cnts = np.unique(tids, return_counts=True)
            valid_t = (u_tids >= 0) & (u_tids < dense_pre_tmpls.shape[0])
            if np.any(valid_t):
                u_v = u_tids[valid_t]
                c_v = t_cnts[valid_t]
                tot_v = np.maximum(1, tmpl_total_counts[u_v])
                if bool(np.all(c_v.astype(np.float64) / tot_v.astype(np.float64) >= 0.98)):
                    weights = c_v.astype(np.float64) / float(np.sum(c_v))
                    w_sum = np.tensordot(weights, dense_pre_tmpls[u_v], axes=(0, 0)).astype(np.float32)
                    if np.ptp(w_sum) > 0.0:
                        templates_out[out_i] = w_sum
                        sources_used.append("templates.npy")
                        cache_hits += 1
                        if template_cache is not None:
                            template_cache[sig] = (w_sum.copy(), "templates.npy")
                        continue

        misses.append((out_i, cid))

    if misses:
        raw_mm = None
        rec_bin = None
        sub_sp_sorted = sub_sp_order = sub_wf_mm = sub_ch = None

        raw_path = dir_path / "raw_waveforms.npy"
        if raw_path.is_file():
            try:
                raw_mm = np.load(raw_path, mmap_mode="r")
            except Exception as exc:
                logger.debug(f"Could not mmap raw_waveforms.npy: {exc}")

        dat_info = snapshot["dat_info"]
        dat_path: Path | None = dat_info.get("dat_path")
        n_ch_dat = int(dat_info.get("n_channels_dat") or n_ch)
        if dat_path is not None and dat_path.is_file() and n_ch_dat > 0:
            try:
                import spikeinterface.core as sc

                rec_bin = sc.read_binary(
                    file_paths=dat_path,
                    sampling_frequency=float(snapshot["sample_rate"]),
                    dtype=str(dat_info.get("dtype", "int16")),
                    num_channels=n_ch_dat,
                    file_offset=int(dat_info.get("offset", 0)),
                )
            except Exception as exc:
                logger.debug(f"Could not open official si.read_binary({dat_path}): {exc}")

        sub_sp_p = dir_path / "_phy_spikes_subset.spikes.npy"
        sub_wf_p = dir_path / "_phy_spikes_subset.waveforms.npy"
        sub_ch_p = dir_path / "_phy_spikes_subset.channels.npy"
        if sub_sp_p.is_file() and sub_wf_p.is_file():
            try:
                sub_sp = np.asarray(np.load(sub_sp_p), dtype=np.int64).ravel()
                sub_sp_order = np.argsort(sub_sp)
                sub_sp_sorted = sub_sp[sub_sp_order]
                sub_wf_mm = np.load(sub_wf_p, mmap_mode="r")
                if sub_ch_p.is_file():
                    sub_ch = np.load(sub_ch_p)
            except Exception as exc:
                logger.debug(f"Could not load _phy_spikes_subset: {exc}")

        # Align recording.dat gain_to_uV with templates.npy physical scale if available
        gain_uv = float(snapshot.get("gain_to_uv") or 1.0)
        if snapshot.get("gain_to_uv") is None and rec_bin is not None and dense_pre_tmpls is not None and spike_templates is not None:
            for ref_cid in active_cids:
                ref_sids = cid_to_sids[ref_cid]
                ref_tids = spike_templates[ref_sids]
                if len(ref_sids) >= 20 and np.all(ref_tids == ref_tids[0]) and 0 <= int(ref_tids[0]) < dense_pre_tmpls.shape[0]:
                    ref_tmpl = dense_pre_tmpls[int(ref_tids[0])]
                    ptp_ref = float(np.max(np.ptp(ref_tmpl, axis=0)))
                    if ptp_ref > 0.0:
                        sub_ref = ref_sids[np.linspace(0, len(ref_sids) - 1, min(40, len(ref_sids)), dtype=np.int64)]
                        n_tot_r = int(rec_bin.get_num_samples())
                        nafter = n_win - nbefore
                        acc_r = np.zeros((n_win, len(ch_map)), dtype=np.float64)
                        cnt_r = 0
                        for st in np.sort(spike_samples[sub_ref]):
                            s0, s1 = int(st) - nbefore, int(st) + nafter
                            if 0 <= s0 and s1 <= n_tot_r:
                                seg = rec_bin.get_traces(start_frame=s0, end_frame=s1, channel_ids=ch_map).astype(np.float32)
                                seg -= np.median(seg, axis=0, keepdims=True)
                                acc_r += seg
                                cnt_r += 1
                        if cnt_r > 0:
                            ptp_raw = float(np.max(np.ptp(acc_r / float(cnt_r), axis=0)))
                            if ptp_raw > 0.0:
                                gain_uv = ptp_ref / ptp_raw
                    break

        try:
            n_misses = len(misses)
            for m_i, (out_i, cid) in enumerate(misses):
                if progress_cb is not None:
                    progress_cb(m_i + 1, n_misses, f"重算拆分簇 {cid} 模板 ({m_i + 1}/{n_misses})...")
                sids = cid_to_sids[cid]
                if len(sids) > max_spikes_per_unit:
                    sel_idx = np.linspace(0, len(sids) - 1, max_spikes_per_unit, dtype=np.int64)
                    sample_sids = sids[sel_idx]
                else:
                    sample_sids = sids

                tmpl = np.zeros((n_win, n_ch), dtype=np.float32)
                src_tag = "none"

                # Priority 1: Full raw_waveforms.npy (snippet / MClust --save-full-waveforms)
                if raw_mm is not None and raw_mm.ndim == 3 and int(raw_mm.shape[0]) > int(np.max(sample_sids)):
                    w_raw = np.asarray(raw_mm[sample_sids], dtype=np.float32)
                    n_w_raw = int(w_raw.shape[2])
                    n_pts_use = min(n_win, int(w_raw.shape[1]))
                    if n_w_raw == n_ch:
                        tmpl[:n_pts_use, :] = np.mean(w_raw[:, :n_pts_use, :], axis=0)
                        src_tag = "raw_waveforms.npy"
                    else:
                        wire_chs = _resolve_unit_wire_channels(
                            sids, n_w_raw, n_ch, ch_shanks,
                            sub_sp_sorted, sub_sp_order, sub_ch,
                            spike_templates, snapshot["template_ind"],
                        )
                        if wire_chs is not None:
                            tmpl[:n_pts_use, wire_chs] = np.mean(w_raw[:, :n_pts_use, :], axis=0)
                            src_tag = "raw_waveforms.npy"

                # Priority 2: Official SpikeInterface `si.read_binary` on `recording.dat` (sorted sequential seeks)
                if src_tag == "none" and rec_bin is not None and len(spike_samples) > int(np.max(sample_sids)):
                    n_tot_dat = int(rec_bin.get_num_samples())
                    nafter = n_win - nbefore
                    if n_ch > 64 and len(ch_pos) == n_ch:
                        seed_chs = _resolve_unit_wire_channels(
                            sids, min(16, n_ch), n_ch, ch_shanks,
                            sub_sp_sorted, sub_sp_order, sub_ch,
                            spike_templates, snapshot["template_ind"],
                        )
                        if seed_chs is not None and len(seed_chs) > 0:
                            center = ch_pos[seed_chs[0], :2]
                            dists = np.linalg.norm(ch_pos[:, :2] - center[None, :], axis=1)
                            local_chs = np.argsort(dists)[:16]
                        else:
                            local_chs = np.arange(min(16, n_ch), dtype=np.int64)
                    else:
                        local_chs = np.arange(n_ch, dtype=np.int64)
                    dat_cols = ch_map[local_chs]
                    valid_col = (dat_cols >= 0) & (dat_cols < n_ch_dat)
                    local_chs = local_chs[valid_col]
                    dat_cols = dat_cols[valid_col]

                    if len(dat_cols) > 0:
                        acc = np.zeros((n_win, len(dat_cols)), dtype=np.float64)
                        n_used = 0
                        for st in np.sort(spike_samples[sample_sids]):
                            s0 = int(st) - nbefore
                            s1 = int(st) + nafter
                            if s0 < 0 or s1 > n_tot_dat:
                                continue
                            seg = rec_bin.get_traces(start_frame=s0, end_frame=s1, channel_ids=dat_cols).astype(np.float32)
                            seg -= np.median(seg, axis=0, keepdims=True)
                            acc += seg
                            n_used += 1
                        if n_used > 0:
                            tmpl[:, local_chs] = ((acc / float(n_used)) * gain_uv).astype(np.float32)
                            src_tag = "recording.dat"

                # Priority 3: _phy_spikes_subset.waveforms.npy
                if src_tag == "none" and sub_sp_sorted is not None and sub_wf_mm is not None and len(sub_sp_sorted) > 0:
                    pos = np.searchsorted(sub_sp_sorted, sids)
                    valid = (pos < len(sub_sp_sorted)) & (sub_sp_sorted[np.minimum(pos, len(sub_sp_sorted) - 1)] == sids)
                    matched_pos = pos[valid]
                    if len(matched_pos) >= 1:
                        if len(matched_pos) > max_spikes_per_unit:
                            matched_pos = matched_pos[np.linspace(0, len(matched_pos) - 1, max_spikes_per_unit, dtype=np.int64)]
                        orig_idx = sub_sp_order[matched_pos]
                        w_sub = np.asarray(sub_wf_mm[orig_idx], dtype=np.float32)
                        n_pts_use = min(n_win, int(w_sub.shape[1]))
                        n_w_sub = int(w_sub.shape[2])
                        if n_w_sub == n_ch:
                            tmpl[:n_pts_use, :] = np.mean(w_sub[:, :n_pts_use, :], axis=0)
                            src_tag = "_phy_spikes_subset"
                        elif sub_ch is not None:
                            chs = np.asarray(sub_ch[orig_idx[0]], dtype=np.int64).ravel()
                            chs = chs[(chs >= 0) & (chs < n_ch)]
                            if len(chs) == n_w_sub:
                                tmpl[:n_pts_use, chs] = np.mean(w_sub[:, :n_pts_use, :], axis=0)
                                src_tag = "_phy_spikes_subset"

                # Priority 4: Last-resort static templates weighted average
                if src_tag == "none" and dense_pre_tmpls is not None and spike_templates is not None:
                    tids = spike_templates[sids]
                    u_tids, t_cnts = np.unique(tids, return_counts=True)
                    valid_t = (u_tids >= 0) & (u_tids < dense_pre_tmpls.shape[0])
                    if np.any(valid_t):
                        u_v = u_tids[valid_t]
                        c_v = t_cnts[valid_t].astype(np.float64)
                        w_sum = np.tensordot(c_v / float(np.sum(c_v)), dense_pre_tmpls[u_v], axes=(0, 0))
                        tmpl = w_sum.astype(np.float32)
                        src_tag = "static_templates_fallback"

                templates_out[out_i] = tmpl
                sources_used.append(src_tag)
                recomputed += 1
                if template_cache is not None and src_tag != "none":
                    template_cache[cid_to_sig[cid]] = (tmpl.copy(), src_tag)
        finally:
            for mm_obj in (raw_mm, sub_wf_mm):
                if mm_obj is not None:
                    m_handle = getattr(mm_obj, "_mmap", None)
                    if m_handle is not None:
                        try:
                            m_handle.close()
                        except Exception:
                            pass

    dom_source = "none"
    if sources_used:
        vals, cnts = np.unique(np.asarray(sources_used), return_counts=True)
        dom_source = str(vals[int(np.argmax(cnts))])

    return active_cids, templates_out, {
        "source": dom_source,
        "cache_hits": cache_hits,
        "recomputed": recomputed,
        "n_excluded": n_excluded,
    }, cid_to_sig


def _write_automerge_tsv_atomic(tsv_path: Path, rows: list[dict[str, Any]]) -> None:
    """Atomically write `auto_merge_suggestions.tsv` using a temp file + `os.replace`."""
    import csv as _csv

    tmp_path = tsv_path.with_name(".auto_merge_suggestions.tsv.tmp")
    with open(tmp_path, "w", newline="", encoding="utf-8") as fh:
        w = _csv.writer(fh, delimiter="\t")
        w.writerow([
            "cluster_a", "cluster_b", "tetrode", "preset",
            "cos_sim", "template_diff", "presence_dist_s",
            "n_spikes_a", "n_spikes_b", "status",
        ])
        for r in rows:
            w.writerow([
                r.get("cluster_a", ""),
                r.get("cluster_b", ""),
                r.get("tetrode", 0),
                r.get("preset", ""),
                r.get("cos_sim", ""),
                r.get("template_diff", ""),
                r.get("presence_dist_s", ""),
                r.get("n_spikes_a", 0),
                r.get("n_spikes_b", 0),
                r.get("status", "suggested"),
            ])
    os.replace(tmp_path, tsv_path)


def _run_official_automerge_on_analyzer_subset(
    sc: Any,
    scur: Any,
    get_extension_class: Any,
    Probe: Any,
    ProbeGroup: Any,
    sub_samples: np.ndarray,
    sub_labels: np.ndarray,
    sub_cids: list[int],
    sub_templates: np.ndarray,
    sub_ch_pos: np.ndarray,
    sub_ch_shanks: np.ndarray,
    sr: float,
    nbefore: int,
    n_win: int,
    n_total_samples: int,
    presets: tuple[str, ...],
    tetrode_display_id: int | None = None,
) -> list[dict[str, Any]]:
    """Run official SpikeInterface `compute_merge_unit_groups` on a single shank/group subset."""
    n_sub_ch = int(sub_templates.shape[2])
    unit_ids_arr = np.asarray(sub_cids, dtype=np.int64)
    id_to_idx = {cid: idx for idx, cid in enumerate(sub_cids)}
    n_spk_map = {cid: int(np.sum(sub_labels == cid)) for cid in sub_cids}

    probe = Probe(ndim=2, si_units="um")
    if len(sub_ch_pos) != n_sub_ch:
        sub_ch_pos = np.column_stack([np.zeros(n_sub_ch, dtype=np.float32), np.arange(n_sub_ch, dtype=np.float32) * 25.0])
    probe.set_contacts(positions=sub_ch_pos[:, :2], shapes="circle", shape_params={"radius": 5.0}, shank_ids=sub_ch_shanks)
    probe.set_device_channel_indices(np.arange(n_sub_ch))
    pg = ProbeGroup()
    pg.add_probe(probe)

    sorting = sc.NumpySorting.from_samples_and_labels(
        sub_samples,
        sub_labels,
        sampling_frequency=float(sr),
        unit_ids=unit_ids_arr,
    )
    sa = sc.SortingAnalyzer(
        sorting=sorting,
        recording=None,
        format="memory",
        sparsity=None,
        rec_attributes={
            "sampling_frequency": float(sr),
            "channel_ids": np.arange(n_sub_ch, dtype=np.int32),
            "num_channels": n_sub_ch,
            "num_samples": [int(n_total_samples)],
            "dtype": "float32",
            "is_filtered": True,
            "probegroup": pg,
            "properties": {"group": sub_ch_shanks},
        },
    )
    t_ext = get_extension_class("templates")(sa)
    t_ext.params = {
        "ms_before": float(nbefore) / float(sr) * 1000.0,
        "ms_after": float(n_win - nbefore) / float(sr) * 1000.0,
        "operators": ["average"],
    }
    t_ext.run_info = {"run_completed": True, "runtime_s": 0.0}
    t_ext.data["average"] = sub_templates
    sa.extensions["templates"] = t_ext

    sa.compute("unit_locations", method="center_of_mass")
    sa.compute("correlograms", window_ms=50.0, bin_ms=1.0)
    sim_ext = sa.compute("template_similarity", method="l1")
    sim_mat = sim_ext.get_data() if sim_ext is not None else None
    if sim_mat is not None:
        sim_mat = np.nan_to_num(sim_mat, nan=0.0, posinf=1.0, neginf=0.0)

    out_rows: list[dict[str, Any]] = []
    seen_pairs: set[tuple[int, int, str]] = set()
    for preset in presets:
        try:
            groups, outs = scur.compute_merge_unit_groups(
                sa,
                preset=preset,
                resolve_graph=True,
                compute_needed_extensions=True,
                extra_outputs=True,
                force_copy=True,
            )
        except Exception as exc:
            logger.debug(f"Live official auto_merge ({preset}) skipped: {exc}")
            continue
        tmpl_diff = outs.get("templates_diff")
        pres_dist = outs.get("presence_distances")
        for grp in groups:
            g_list = [int(u) for u in grp]
            for i in range(len(g_list)):
                for j in range(i + 1, len(g_list)):
                    ua, ub = min(g_list[i], g_list[j]), max(g_list[i], g_list[j])
                    if ua == ub:
                        continue
                    key = (ua, ub, preset)
                    if key in seen_pairs:
                        continue
                    seen_pairs.add(key)
                    ia, ib = id_to_idx.get(ua), id_to_idx.get(ub)
                    cos_v = float(sim_mat[ia, ib]) if (sim_mat is not None and ia is not None and ib is not None) else float("nan")
                    td_v = float(tmpl_diff[ia, ib]) if (tmpl_diff is not None and ia is not None and ib is not None) else float("nan")
                    pd_v = float(pres_dist[ia, ib]) if (pres_dist is not None and ia is not None and ib is not None) else float("nan")
                    out_rows.append(
                        {
                            "cluster_a": ua,
                            "cluster_b": ub,
                            "tetrode": tetrode_display_id if tetrode_display_id is not None else 1,
                            "preset": preset,
                            "cos_sim": round(cos_v, 4) if np.isfinite(cos_v) else "",
                            "template_diff": round(td_v, 4) if np.isfinite(td_v) else "",
                            "presence_dist_s": round(pd_v, 2) if np.isfinite(pd_v) else "",
                            "n_spikes_a": n_spk_map.get(ua, 0),
                            "n_spikes_b": n_spk_map.get(ub, 0),
                            "status": "suggested",
                        }
                    )
    return out_rows


def _compute_official_automerge_from_snapshot(
    snapshot: dict[str, Any],
    template_cache: dict[tuple[int, int, int, int, int], tuple[np.ndarray, str]] | None = None,
    shank_cache: dict[tuple[Any, ...], list[dict[str, Any]]] | None = None,
    preset_mode: str = "both",
    max_spikes_per_unit: int = 150,
    write_tsv: bool = True,
    progress_cb: Any = None,
) -> dict[str, Any]:
    """Compute official `spikeinterface.curation.compute_merge_unit_groups` incrementally per shank on live Phy clusters."""
    t0 = time.time()
    try:
        import spikeinterface.core as sc
        import spikeinterface.curation as scur
        from spikeinterface.core.sortinganalyzer import get_extension_class
        from probeinterface import Probe, ProbeGroup
    except ImportError as exc:
        return {"ok": False, "error": f"spikeinterface/probeinterface unavailable: {exc}", "rows": []}

    _ensure_si_numpy1_argsort_compat()
    dir_path: Path = snapshot["dir_path"]
    tsv_path = dir_path / "auto_merge_suggestions.tsv"
    sr: float = snapshot["sample_rate"]
    n_ch: int = snapshot["n_channels"]
    n_win: int = snapshot["n_win"]
    nbefore: int = snapshot["nbefore"]
    ch_shanks: np.ndarray = snapshot["channel_shanks"]
    ch_pos: np.ndarray = snapshot["channel_positions"]
    if len(ch_pos) != n_ch and n_ch > 0:
        ch_pos = np.column_stack([np.zeros(n_ch, dtype=np.float32), np.arange(n_ch, dtype=np.float32) * 25.0])

    active_cids, templates_arr, stats, cid_to_sig = _compute_live_templates_from_snapshot(
        snapshot,
        template_cache=template_cache,
        max_spikes_per_unit=max_spikes_per_unit,
        progress_cb=progress_cb,
    )
    if len(active_cids) < 2:
        if write_tsv and dir_path.is_dir():
            _write_automerge_tsv_atomic(tsv_path, [])
        return {
            "ok": True,
            "rows": [],
            "tsv_path": str(tsv_path),
            "source": stats["source"],
            "cache_hits": stats["cache_hits"],
            "recomputed": stats["recomputed"],
            "shanks_cached": 0,
            "shanks_recomputed": 0,
            "n_active_units": len(active_cids),
            "n_excluded": stats["n_excluded"],
            "preset_mode": preset_mode,
            "elapsed_s": time.time() - t0,
            "generation": snapshot["generation"],
        }

    spike_clusters = snapshot["spike_clusters"]
    spike_samples = snapshot["spike_samples"]
    mask_act = np.isin(spike_clusters, np.asarray(active_cids, dtype=np.int64))
    act_samples = spike_samples[mask_act]
    act_labels = spike_clusters[mask_act]
    order = np.argsort(act_samples, kind="mergesort")
    act_samples = act_samples[order]
    act_labels = act_labels[order]

    n_total_samples = max(
        int(np.max(spike_samples)) + n_win if len(spike_samples) else n_win + 1,
        int(round(snapshot["duration_sec"] * sr)),
    )

    if preset_mode == "both":
        presets: tuple[str, ...] = ("temporal_splits", "similarity_correlograms")
    elif preset_mode == "all":
        presets = ("temporal_splits", "similarity_correlograms", "x_contaminations")
    else:
        presets = (preset_mode,)

    # Partition active units by dominant shank (via peak-to-peak amplitude channel)
    shank_to_units: dict[int, list[tuple[int, int]]] = {}
    for idx, cid in enumerate(active_cids):
        ptp = np.ptp(templates_arr[idx], axis=0)
        best_ch = int(np.argmax(ptp))
        sh = int(ch_shanks[best_ch]) if best_ch < len(ch_shanks) else 0
        shank_to_units.setdefault(sh, []).append((idx, cid))

    eligible_shanks = [(sh, pairs) for sh, pairs in sorted(shank_to_units.items()) if len(pairs) >= 2]
    rows: list[dict[str, Any]] = []
    shanks_cached = 0
    shanks_recomputed = 0
    active_shank_keys: set[tuple[Any, ...]] = set()
    n_sh = len(eligible_shanks)

    with _si_numpy1_compat():
        for sh_i, (sh, unit_pairs) in enumerate(eligible_shanks):
            sh_cids = [cid for _, cid in unit_pairs]
            sh_u_idx = [idx for idx, _ in unit_pairs]
            sh_sigs = tuple(sorted(cid_to_sig[c] for c in sh_cids))
            sh_key = (int(sh), str(preset_mode), sh_sigs)
            active_shank_keys.add(sh_key)

            if shank_cache is not None and sh_key in shank_cache:
                rows.extend(shank_cache[sh_key])
                shanks_cached += 1
                continue

            if progress_cb is not None:
                progress_cb(sh_i + 1, max(1, n_sh), f"官方计算 Shank {sh + 1} ({sh_i + 1}/{n_sh}, {len(sh_cids)} 簇)...")

            sh_ch_idx = np.where(ch_shanks == sh)[0]
            if len(sh_ch_idx) == 0:
                sh_ch_idx = np.arange(n_ch, dtype=np.int64)
            sh_mask = np.isin(act_labels, np.asarray(sh_cids, dtype=np.int64))
            sh_samples = act_samples[sh_mask]
            sh_labels = act_labels[sh_mask]
            sh_templates = templates_arr[np.ix_(sh_u_idx, np.arange(n_win), sh_ch_idx)]
            sh_ch_pos = ch_pos[sh_ch_idx]
            sh_ch_shanks = np.zeros(len(sh_ch_idx), dtype=np.int32)

            sh_rows = _run_official_automerge_on_analyzer_subset(
                sc=sc,
                scur=scur,
                get_extension_class=get_extension_class,
                Probe=Probe,
                ProbeGroup=ProbeGroup,
                sub_samples=sh_samples,
                sub_labels=sh_labels,
                sub_cids=sh_cids,
                sub_templates=sh_templates,
                sub_ch_pos=sh_ch_pos,
                sub_ch_shanks=sh_ch_shanks,
                sr=sr,
                nbefore=nbefore,
                n_win=n_win,
                n_total_samples=n_total_samples,
                presets=presets,
                tetrode_display_id=int(sh) + 1,
            )
            if shank_cache is not None:
                shank_cache[sh_key] = list(sh_rows)
            rows.extend(sh_rows)
            shanks_recomputed += 1

    if shank_cache is not None:
        for stale_sk in [k for k in list(shank_cache.keys()) if k not in active_shank_keys]:
            del shank_cache[stale_sk]

    if write_tsv and dir_path.is_dir():
        _write_automerge_tsv_atomic(tsv_path, rows)

    return {
        "ok": True,
        "rows": rows,
        "tsv_path": str(tsv_path),
        "source": stats["source"],
        "cache_hits": stats["cache_hits"],
        "recomputed": stats["recomputed"],
        "shanks_cached": shanks_cached,
        "shanks_recomputed": shanks_recomputed,
        "n_active_units": len(active_cids),
        "n_excluded": stats["n_excluded"],
        "preset_mode": preset_mode,
        "elapsed_s": time.time() - t0,
        "generation": snapshot["generation"],
    }


class _LiveAutoMergeManager:
    """Debounced background QThread coordinator keeping `auto_merge_suggestions.tsv` in sync with Phy edits."""

    def __init__(self, controller: Any) -> None:
        self.controller = controller
        self.prefs: dict[str, Any] = load_automerge_prefs()
        self.template_cache: dict[tuple[int, int, int, int, int], tuple[np.ndarray, str]] = {}
        self.shank_cache: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
        self.generation: int = 0
        self.is_dirty: bool = False
        self.is_running: bool = False
        self.pending_rerun: bool = False
        self.last_result: dict[str, Any] | None = None
        self.progress_val: int = 0
        self.progress_max: int = 0
        self.status_text: str = "就绪（等待操作或加载中）"
        self._listeners: list[Any] = []
        self._timer: Any = None
        self._worker: Any = None
        self._disposed: bool = False
        self._supervisor_bound: bool = False

    def bind_supervisor(self) -> bool:
        """Bind `cluster` and `save_clustering` events once `controller.supervisor` is constructed."""
        if self._supervisor_bound or self._disposed:
            return self._supervisor_bound
        sup = getattr(self.controller, "supervisor", None)
        if sup is None:
            return False
        self._supervisor_bound = True

        @connect(sender=sup)
        def on_cluster(sender, up):
            self.on_cluster_event()

        @connect(sender=sup)
        def on_save_clustering(sender, *args, **kwargs):
            self.on_save_event()

        return True

    def add_listener(self, cb: Any) -> None:
        if cb not in self._listeners:
            self._listeners.append(cb)

    def remove_listener(self, cb: Any) -> None:
        if cb in self._listeners:
            self._listeners.remove(cb)

    def _notify(self) -> None:
        for cb in list(self._listeners):
            try:
                cb()
            except Exception as exc:
                logger.debug(f"AutoMerge listener error: {exc}")

    def update_prefs(self, **kwargs) -> None:
        self.prefs.update(kwargs)
        save_automerge_prefs(self.prefs)
        if self.prefs.get("update_mode") == "realtime" and self.is_dirty:
            self._schedule_timer(int(self.prefs.get("debounce_ms", 1500)))
        self._notify()

    def _ensure_timer(self) -> Any:
        if self._timer is not None or self._disposed:
            return self._timer
        try:
            from PyQt5.QtCore import QTimer

            t = QTimer()
            t.setSingleShot(True)
            t.timeout.connect(self.trigger_now)
            self._timer = t
        except Exception:
            self._timer = None
        return self._timer

    def _schedule_timer(self, delay_ms: int) -> None:
        t = self._ensure_timer()
        if t is not None:
            t.start(max(100, int(delay_ms)))

    def on_cluster_event(self) -> None:
        if self._disposed:
            return
        self.generation += 1
        self.is_dirty = True
        mode = self.prefs.get("update_mode", "realtime")
        if mode == "realtime":
            self.status_text = "检测到簇变动，将在 1.5s 后后台官方重算..."
            self._schedule_timer(int(self.prefs.get("debounce_ms", 1500)))
        elif mode == "on_save":
            self.status_text = "簇已变动（将在 Ctrl+S 保存时自动重算）"
        else:
            self.status_text = "簇已变动（手动模式：请点击“立即官方重算”）"
        self._notify()

    def on_save_event(self) -> None:
        if self._disposed:
            return
        mode = self.prefs.get("update_mode", "realtime")
        dir_path = getattr(getattr(self.controller, "model", None), "dir_path", None)
        missing = bool(dir_path and not (Path(dir_path) / "auto_merge_suggestions.tsv").is_file())
        if mode in ("realtime", "on_save") and (self.is_dirty or missing):
            self.trigger_now()

    def schedule_initial_if_missing(self) -> None:
        if self._disposed:
            return
        dir_path = getattr(getattr(self.controller, "model", None), "dir_path", None)
        if not dir_path:
            return
        tsv_path = Path(dir_path) / "auto_merge_suggestions.tsv"
        if not tsv_path.is_file() and self.prefs.get("update_mode", "realtime") != "manual":
            self.is_dirty = True
            self.status_text = "老数据缺少 auto_merge_suggestions.tsv，准备后台自动生成..."
            self._schedule_timer(800)

    def _on_progress_update(self, done: int, total: int, msg: str) -> None:
        if self._disposed:
            return
        self.progress_val = int(done)
        self.progress_max = int(total)
        if msg:
            self.status_text = msg
        self._notify()

    def trigger_now(self) -> None:
        if self._disposed:
            return
        if self.is_running:
            self.pending_rerun = True
            self.status_text = "后台重算中，结束后将自动同步最新变动..."
            self._notify()
            return

        _ensure_si_numpy1_argsort_compat()
        try:
            snap = _capture_live_automerge_snapshot(
                self.controller,
                exclude_noise=bool(self.prefs.get("exclude_noise", True)),
                exclude_mua=bool(self.prefs.get("exclude_mua", False)),
                generation=self.generation,
            )
        except Exception as exc:
            self.status_text = f"无法捕获实时簇状态: {exc}"
            self._notify()
            return

        preset_mode = str(self.prefs.get("preset", "both"))
        cache_ref = self.template_cache
        shank_cache_ref = self.shank_cache
        self.is_running = True
        self.pending_rerun = False
        self.progress_val = 0
        self.progress_max = 0
        self.status_text = f"正在后台官方重算 ({preset_mode})..."
        print(f"[LiveAutoMerge] Starting official recompute (preset={preset_mode}, gen={snap['generation']})...")
        self._notify()

        try:
            from PyQt5.QtCore import QThread, pyqtSignal

            class _AutoMergeWorker(QThread):
                progress_update = pyqtSignal(int, int, str)
                finished_result = pyqtSignal(dict)

                def run(self_w):
                    try:
                        res = _compute_official_automerge_from_snapshot(
                            snap,
                            template_cache=cache_ref,
                            shank_cache=shank_cache_ref,
                            preset_mode=preset_mode,
                            write_tsv=True,
                            progress_cb=lambda d, t, m: self_w.progress_update.emit(int(d), int(t), str(m)),
                        )
                    except Exception as exc:
                        traceback.print_exc()
                        res = {
                            "ok": False,
                            "error": f"{type(exc).__name__}: {exc}",
                            "rows": [],
                            "generation": snap["generation"],
                        }
                    self_w.finished_result.emit(res)

            worker = _AutoMergeWorker()
            worker.progress_update.connect(self._on_progress_update)
            worker.finished_result.connect(self._on_worker_finished)
            worker.finished.connect(worker.deleteLater)
            self._worker = worker
            worker.start()
        except Exception:
            try:
                res = _compute_official_automerge_from_snapshot(
                    snap,
                    template_cache=cache_ref,
                    shank_cache=shank_cache_ref,
                    preset_mode=preset_mode,
                    write_tsv=True,
                )
            except Exception as exc:
                res = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "rows": [], "generation": snap["generation"]}
            self._on_worker_finished(res)

    def _on_worker_finished(self, res: dict[str, Any]) -> None:
        self.is_running = False
        self._worker = None
        self.progress_val = 0
        self.progress_max = 0
        if self._disposed:
            return
        self.last_result = res
        if res.get("ok"):
            stale = int(res.get("generation", 0)) < self.generation
            self.is_dirty = stale
            n_sug = len(res.get("rows", []))
            src = res.get("source", "none")
            hits = int(res.get("cache_hits", 0))
            recomp = int(res.get("recomputed", 0))
            sh_c = int(res.get("shanks_cached", 0))
            sh_r = int(res.get("shanks_recomputed", 0))
            dt_s = float(res.get("elapsed_s", 0.0))
            self.status_text = (
                f"已同步官方建议 {n_sug} 对 | 波形源: {src} | "
                f"簇(重算{recomp}/命中{hits}) | Shank(重算{sh_r}/命中{sh_c}) | {dt_s:.2f}s"
            )
            print(f"[LiveAutoMerge] Done: {n_sug} suggestions in {dt_s:.2f}s (source={src}, shanks={sh_r}/{sh_c}).")
            if stale or self.pending_rerun:
                self.pending_rerun = False
                if self.prefs.get("update_mode", "realtime") == "realtime":
                    self._schedule_timer(400)
        else:
            err_msg = res.get("error", "unknown")
            self.status_text = f"官方重算失败: {err_msg}"
            print(f"[LiveAutoMerge] Error: {err_msg}")
        self._notify()

    def cleanup(self) -> None:
        self._disposed = True
        if self._timer is not None:
            try:
                self._timer.stop()
            except Exception:
                pass
        if self._worker is not None:
            try:
                if self._worker.isRunning():
                    self._worker.wait(2000)
            except Exception:
                pass


# =============================================================================
# Interactive Qt5 Dialogs for Merge Inspector (`Alt+P`) & Official QC (`Alt+J`)
# =============================================================================
def _load_auto_merge_suggestions(controller: Any) -> list[dict[str, Any]]:
    """Load official `auto_merge_suggestions.tsv` (filtered to live unmerged cluster pairs)."""
    model = getattr(controller, "model", None)
    dir_path = getattr(model, "dir_path", None)
    if not dir_path:
        return []
    tsv_path = Path(dir_path) / "auto_merge_suggestions.tsv"
    if not tsv_path.is_file():
        return []
    live_ids = {
        int(c)
        for c in getattr(getattr(getattr(controller, "supervisor", None), "clustering", None), "cluster_ids", ())
    }
    rows: list[dict[str, Any]] = []
    try:
        import csv as _csv

        with open(tsv_path, "r", newline="", encoding="utf-8") as f:
            reader = _csv.DictReader(f, delimiter="\t")
            for r in reader:
                try:
                    ca = int(r["cluster_a"])
                    cb = int(r["cluster_b"])
                except (KeyError, TypeError, ValueError):
                    continue
                if ca == cb or str(r.get("status", "")).strip().lower() == "merged":
                    continue
                if live_ids and (ca not in live_ids or cb not in live_ids):
                    continue
                rows.append(
                    {
                        "cluster_a": ca,
                        "cluster_b": cb,
                        "tetrode": r.get("tetrode", ""),
                        "preset": r.get("preset", ""),
                        "cos_sim": r.get("cos_sim", ""),
                        "template_diff": r.get("template_diff", ""),
                        "presence_dist_s": r.get("presence_dist_s", ""),
                        "n_spikes_a": r.get("n_spikes_a", ""),
                        "n_spikes_b": r.get("n_spikes_b", ""),
                        "status": r.get("status", "suggested"),
                    }
                )
    except Exception as exc:
        logger.debug(f"Could not read auto_merge_suggestions.tsv: {exc}")
        return []
    return rows


def _show_merge_inspector_dialog(controller: Any, parent_gui: Any) -> None:
    from PyQt5.QtWidgets import (
        QAbstractItemView,
        QCheckBox,
        QComboBox,
        QDialog,
        QHBoxLayout,
        QHeaderView,
        QLabel,
        QProgressBar,
        QPushButton,
        QTableWidget,
        QTableWidgetItem,
        QVBoxLayout,
        QWidget,
    )

    mgr: _LiveAutoMergeManager | None = getattr(controller, "_invivo_automerge_manager", None)
    if mgr is None:
        mgr = _LiveAutoMergeManager(controller)
        controller._invivo_automerge_manager = mgr
    mgr.bind_supervisor()

    cids = _normalize_cluster_ids(getattr(controller.supervisor, "selected", []))
    suggestions = _load_auto_merge_suggestions(controller)

    dlg = QDialog(parent_gui if isinstance(parent_gui, QWidget) else None)
    dlg.setWindowTitle(
        f"[Pairwise Merge Inspector] Clusters {cids}"
        if len(cids) >= 2
        else "[Pairwise Merge Inspector] Official Auto-Merge Suggestions"
    )
    dlg.resize(900, 620)
    vbox = QVBoxLayout(dlg)

    # Top control bar for live official auto_merge_suggestions.tsv
    ctrl_row = QHBoxLayout()
    ctrl_row.addWidget(QLabel("<b>更新模式:</b>"))
    mode_combo = QComboBox(dlg)
    mode_combo.addItem("实时防抖 (操作后自动重算)", "realtime")
    mode_combo.addItem("仅 Ctrl+S 保存时重算", "on_save")
    mode_combo.addItem("仅手动点击重算", "manual")
    idx_m = mode_combo.findData(mgr.prefs.get("update_mode", "realtime"))
    if idx_m >= 0:
        mode_combo.setCurrentIndex(idx_m)
    ctrl_row.addWidget(mode_combo)

    ctrl_row.addWidget(QLabel("<b>官方预设:</b>"))
    preset_combo = QComboBox(dlg)
    preset_combo.addItem("both (时程+相关图)", "both")
    preset_combo.addItem("all (含交叉不应期)", "all")
    preset_combo.addItem("similarity_correlograms", "similarity_correlograms")
    preset_combo.addItem("temporal_splits", "temporal_splits")
    preset_combo.addItem("x_contaminations", "x_contaminations")
    idx_p = preset_combo.findData(mgr.prefs.get("preset", "both"))
    if idx_p >= 0:
        preset_combo.setCurrentIndex(idx_p)
    ctrl_row.addWidget(preset_combo)

    cb_excl_noise = QCheckBox("排除 noise", dlg)
    cb_excl_noise.setChecked(bool(mgr.prefs.get("exclude_noise", True)))
    cb_excl_mua = QCheckBox("排除 mua", dlg)
    cb_excl_mua.setChecked(bool(mgr.prefs.get("exclude_mua", False)))
    ctrl_row.addWidget(cb_excl_noise)
    ctrl_row.addWidget(cb_excl_mua)

    btn_recompute = QPushButton("立即官方重算 (Recompute Official)", dlg)
    ctrl_row.addStretch(1)
    ctrl_row.addWidget(btn_recompute)
    vbox.addLayout(ctrl_row)

    live_status_lbl = QLabel(f"<b>实时状态:</b> {mgr.status_text}", dlg)
    live_status_lbl.setWordWrap(True)
    vbox.addWidget(live_status_lbl)

    progress_bar = QProgressBar(dlg)
    progress_bar.setMaximumHeight(12)
    progress_bar.setVisible(bool(mgr.is_running))
    vbox.addWidget(progress_bar)

    sug_header_lbl = QLabel(f"<b>官方 SpikeInterface 自动合并建议 ({len(suggestions)} 对，来自 auto_merge_suggestions.tsv):</b>", dlg)
    vbox.addWidget(sug_header_lbl)

    sug_cols = [
        "cluster_a", "cluster_b", "tetrode", "preset",
        "cos_sim", "template_diff", "presence_dist_s", "n_spikes_a", "n_spikes_b",
    ]
    sug_tbl = QTableWidget(len(suggestions), len(sug_cols), dlg)
    sug_tbl.setHorizontalHeaderLabels(sug_cols)
    sug_tbl.setSelectionBehavior(QAbstractItemView.SelectRows)
    sug_tbl.setSelectionMode(QAbstractItemView.SingleSelection)
    sug_tbl.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
    sug_state = {"rows": suggestions}

    def _fill_sug_table() -> None:
        rows_now = _load_auto_merge_suggestions(controller)
        sug_state["rows"] = rows_now
        sug_header_lbl.setText(
            f"<b>官方 SpikeInterface 自动合并建议 ({len(rows_now)} 对，来自 auto_merge_suggestions.tsv):</b>"
        )
        live_status_lbl.setText(f"<b>实时状态:</b> {mgr.status_text}")
        btn_recompute.setEnabled(not mgr.is_running)
        progress_bar.setVisible(bool(mgr.is_running))
        if mgr.is_running:
            if mgr.progress_max > 0:
                progress_bar.setRange(0, mgr.progress_max)
                progress_bar.setValue(min(mgr.progress_val, mgr.progress_max))
            else:
                progress_bar.setRange(0, 0)
        sug_tbl.setRowCount(len(rows_now))
        for r_i, srow in enumerate(rows_now):
            for c_i, key in enumerate(sug_cols):
                sug_tbl.setItem(r_i, c_i, QTableWidgetItem(str(srow.get(key, ""))))

    _fill_sug_table()
    vbox.addWidget(sug_tbl, 1)

    sug_btn_row = QHBoxLayout()
    btn_sel_pair = QPushButton("定位选中建议对 (Select Pair)", dlg)
    btn_merge_pair = QPushButton("一键合并此建议对 (Merge Pair — Ctrl+Z 可撤回)", dlg)
    sug_btn_row.addStretch(1)
    sug_btn_row.addWidget(btn_sel_pair)
    sug_btn_row.addWidget(btn_merge_pair)
    vbox.addLayout(sug_btn_row)

    summary_lbl = QLabel("请在上方选择一组建议对，或选中至少 2 个簇进行实时合并体检。", dlg)
    summary_lbl.setWordWrap(True)

    cols = [
        "pair", "n_a", "n_b", "cos_sim", "l1_sim", "ccg_dip_ratio",
        "burst_asym", "time_overlap", "presence_dist_s", "q_gain", "merged_rp_contam", "merged_isi_viol",
    ]
    tbl = QTableWidget(0, len(cols), dlg)
    tbl.setHorizontalHeaderLabels(cols)
    tbl.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)

    btn_merge = QPushButton("确认合并所选簇 (Merge Selected — Ctrl+Z 可撤回)", dlg)

    def _populate_diagnostics(pair_cids: list[int]) -> None:
        if len(pair_cids) < 2:
            tbl.setRowCount(0)
            btn_merge.setEnabled(False)
            return
        with _get_busy_cursor_ctx():
            diag = _compute_merge_diagnostics(controller, pair_cids)
        summary_lbl.setText(
            f"<b>合并评估结论 ({pair_cids}):</b> {diag['verdict']}<br>"
            f"单簇最高 ISI_viol: <b>{max(diag['individual_isi_viol'].values()):.4f}</b> &nbsp;|&nbsp; "
            f"合并后总脉冲数: <b>{diag['merged_spikes']:,}</b> &nbsp;|&nbsp; "
            f"合并后 RP 污染: <b>{diag['merged_rp_contam']:.4f}</b> &nbsp;|&nbsp; "
            f"SpikeInterface Q_gain: <b>{diag['q_gain']:+.3f}</b>"
        )
        tbl.setRowCount(len(diag["pairs"]))
        for r_idx, row in enumerate(diag["pairs"]):
            for c_idx, key in enumerate(cols):
                val = row.get(key, "")
                txt = f"{val:.4f}" if isinstance(val, float) and np.isfinite(val) else str(val)
                tbl.setItem(r_idx, c_idx, QTableWidgetItem(txt))
        btn_merge.setEnabled(True)

    def _selected_sug_pair() -> list[int] | None:
        row_i = sug_tbl.currentRow()
        if row_i < 0 or row_i >= len(sug_state["rows"]):
            if sug_state["rows"]:
                row_i = 0
                sug_tbl.selectRow(0)
            else:
                return None
        r = sug_state["rows"][row_i]
        return [int(r["cluster_a"]), int(r["cluster_b"])]

    def _on_select_pair() -> None:
        pair = _selected_sug_pair()
        if pair:
            controller.supervisor.select(pair)
            _populate_diagnostics(pair)

    def _on_merge_pair() -> None:
        pair = _selected_sug_pair()
        if not pair:
            return
        controller.supervisor.select(pair)
        controller.supervisor.actions.merge()
        _fill_sug_table()
        tbl.setRowCount(0)
        summary_lbl.setText(f"已合并簇 {pair}（可按 Ctrl+Z 撤回）。")

    def _on_prefs_changed() -> None:
        mgr.update_prefs(
            update_mode=mode_combo.currentData(),
            preset=preset_combo.currentData(),
            exclude_noise=cb_excl_noise.isChecked(),
            exclude_mua=cb_excl_mua.isChecked(),
        )

    mode_combo.currentIndexChanged.connect(lambda _i: _on_prefs_changed())
    preset_combo.currentIndexChanged.connect(lambda _i: _on_prefs_changed())
    cb_excl_noise.toggled.connect(lambda _c: _on_prefs_changed())
    cb_excl_mua.toggled.connect(lambda _c: _on_prefs_changed())
    btn_recompute.clicked.connect(lambda: (_on_prefs_changed(), mgr.trigger_now()))
    btn_sel_pair.clicked.connect(_on_select_pair)
    btn_merge_pair.clicked.connect(_on_merge_pair)

    mgr.add_listener(_fill_sug_table)

    # Trigger initial background generation if missing or dirty when opening Alt+P
    dir_path = getattr(getattr(controller, "model", None), "dir_path", None)
    if not mgr.is_running:
        missing_tsv = bool(dir_path and not (Path(dir_path) / "auto_merge_suggestions.tsv").is_file())
        if missing_tsv or (mgr.is_dirty and mgr.prefs.get("update_mode", "realtime") != "manual"):
            mgr.trigger_now()

    vbox.addWidget(summary_lbl)
    vbox.addWidget(tbl, 1)
    _populate_diagnostics(cids)

    btn_row = QHBoxLayout()
    btn_close = QPushButton("关闭 (Close)", dlg)
    btn_row.addStretch(1)
    btn_row.addWidget(btn_merge)
    btn_row.addWidget(btn_close)
    vbox.addLayout(btn_row)

    def _do_merge():
        controller.supervisor.actions.merge()
        dlg.accept()

    btn_merge.clicked.connect(_do_merge)
    btn_close.clicked.connect(dlg.reject)
    try:
        dlg.exec_()
    finally:
        mgr.remove_listener(_fill_sug_table)


def _show_official_qc_dialog(controller: Any, parent_gui: Any) -> None:
    from PyQt5.QtGui import QColor
    from PyQt5.QtWidgets import (
        QCheckBox,
        QComboBox,
        QDialog,
        QFileDialog,
        QHBoxLayout,
        QLabel,
        QMessageBox,
        QPushButton,
        QTableWidget,
        QTableWidgetItem,
        QVBoxLayout,
        QWidget,
    )

    parent_w = parent_gui if isinstance(parent_gui, QWidget) else None
    dlg = QDialog(parent_w)
    dlg.setWindowTitle("Official QC Suite (Bombcell / IBL / Allen OpenScope / CellExplorer)")
    dlg.resize(1040, 600)
    vbox = QVBoxLayout(dlg)

    top_row = QHBoxLayout()
    cb_sel_only = QCheckBox("仅评估当前选中簇 (Selected Only; 取消勾选则评估全部簇)")
    sel_now = _normalize_cluster_ids(getattr(controller.supervisor, "selected", []))
    cb_sel_only.setChecked(len(sel_now) > 0)
    btn_recompute = QPushButton("重新计算 (Recompute)")
    top_row.addWidget(cb_sel_only)
    top_row.addStretch(1)
    top_row.addWidget(btn_recompute)
    vbox.addLayout(top_row)

    info_lbl = QLabel("正在加载官方质量指标与分类标准...")
    info_lbl.setWordWrap(True)
    vbox.addWidget(info_lbl)

    tbl = QTableWidget(dlg)
    tbl.setSortingEnabled(True)
    vbox.addWidget(tbl, 1)

    state: dict[str, Any] = {"df": None}
    show_cols = [
        "cur_group", "num_spikes", "firing_rate", "presence_ratio",
        "isi_violations_ratio", "rp_contamination", "sliding_rp_violation",
        "amplitude_median", "amplitude_cutoff", "noise_cutoff", "noise_cutoff_ratio",
        "t2p_ms", "num_positive_peaks", "num_negative_peaks", "waveform_baseline_flatness",
        "burst_idx", "acg_tau_rise_ms", "acg_fit_r2",
        "bombcell_label", "ibl_label", "allen_label", "cellexplorer_type",
    ]
    color_map = {
        "good": QColor("#1b4d2e"),
        "mua": QColor("#5a4412"),
        "noise": QColor("#5c1f1f"),
        "non_soma": QColor("#243b55"),
    }

    def _populate():
        cids = _normalize_cluster_ids(getattr(controller.supervisor, "selected", [])) if cb_sel_only.isChecked() else None
        with _get_busy_cursor_ctx():
            df, meta = _compute_official_qc_table(controller, cluster_ids=cids)
        state["df"] = df
        tbl.setSortingEnabled(False)
        tbl.clear()
        if df.empty:
            tbl.setRowCount(0)
            tbl.setColumnCount(0)
            info_lbl.setText("没有可评估的簇。")
            return
        cols = ["cluster_id"] + [c for c in show_cols if c in df.columns]
        tbl.setColumnCount(len(cols))
        tbl.setRowCount(len(df))
        tbl.setHorizontalHeaderLabels(cols)
        for r_i, (cid, row) in enumerate(df.iterrows()):
            for c_i, col in enumerate(cols):
                val = cid if col == "cluster_id" else row.get(col, "")
                if isinstance(val, float):
                    txt = f"{val:.4g}" if np.isfinite(val) else "NaN"
                else:
                    txt = str(val)
                item = QTableWidgetItem(txt)
                if str(val) in color_map:
                    item.setBackground(color_map[str(val)])
                tbl.setItem(r_i, c_i, item)
        tbl.setSortingEnabled(True)
        tbl.resizeColumnsToContents()
        bc_counts = df["bombcell_label"].value_counts().to_dict()
        skipped_bc = meta.get("bombcell_skipped_metrics", [])
        skipped_txt = f" | 跳过(缺SNR/PCA/多通道): {len(skipped_bc)} 项" if skipped_bc else " | Bombcell 全指标激活"
        info_lbl.setText(
            f"已评估 {len(df)} 个簇 | Bombcell(SI官方): {bc_counts}{skipped_txt}<br>"
            f"IBL(brainbox双条件): {meta.get('ibl', [])} | CellExplorer: fit_ACG.m 三指数拟合"
        )

    btn_row = QHBoxLayout()
    std_combo = QComboBox()
    std_combo.addItems(["bombcell_label", "ibl_label", "allen_label"])
    btn_apply = QPushButton("按所选标准批量写入 ClusterView Group (Ctrl+Z 可撤回)")
    btn_export = QPushButton("导出 QC 报告 (.tsv)")
    btn_close = QPushButton("关闭")
    btn_row.addWidget(QLabel("应用标准:"))
    btn_row.addWidget(std_combo)
    btn_row.addWidget(btn_apply)
    btn_row.addStretch(1)
    btn_row.addWidget(btn_export)
    btn_row.addWidget(btn_close)
    vbox.addLayout(btn_row)

    def _apply_labels():
        df = state["df"]
        if df is None or df.empty:
            return
        col = std_combo.currentText()
        sup = controller.supervisor
        grouped: dict[str, list[int]] = {}
        for cid, lbl in df[col].items():
            target = str(lbl)
            if target == "non_soma":
                target = "mua"
            if target in ("good", "mua", "noise", "unsorted"):
                grouped.setdefault(target, []).append(int(cid))
        for grp, ids_list in grouped.items():
            sup.move(grp, ids_list)
        QMessageBox.information(dlg, "Official QC", f"已按 {col} 为 {len(df)} 个簇更新标签。")
        _populate()

    def _export_tsv():
        df = state["df"]
        if df is None or df.empty:
            return
        default_dir = str(getattr(getattr(controller, "model", None), "dir_path", Path.cwd()))
        out_path, _ = QFileDialog.getSaveFileName(dlg, "Save Official QC Report", str(Path(default_dir) / "official_qc_report.tsv"), "TSV (*.tsv)")
        if out_path:
            df.to_csv(out_path, sep="\t")
            QMessageBox.information(dlg, "Exported", f"已保存至:\n{out_path}")

    btn_recompute.clicked.connect(_populate)
    cb_sel_only.toggled.connect(lambda _chk: _populate())
    btn_apply.clicked.connect(_apply_labels)
    btn_export.clicked.connect(_export_tsv)
    btn_close.clicked.connect(dlg.accept)
    _populate()
    dlg.exec_()


def _show_column_manager_dialog(controller: Any, parent_gui: Any) -> None:
    from PyQt5.QtWidgets import (
        QCheckBox,
        QDialog,
        QGridLayout,
        QHBoxLayout,
        QLabel,
        QPushButton,
        QScrollArea,
        QVBoxLayout,
        QWidget,
    )

    sup = getattr(controller, "supervisor", None)
    cv = getattr(sup, "cluster_view", None)
    sv = getattr(sup, "similarity_view", None)
    cols = list(getattr(cv, "columns", ()) or getattr(sup, "columns", ()) or ())
    if not cols:
        return

    tv = getattr(cv, "table_view", None)
    dlg = QDialog(parent_gui if isinstance(parent_gui, QWidget) else None)
    dlg.setWindowTitle("ClusterView Column Manager (Ctrl+Shift+C)")
    dlg.resize(520, 480)
    vbox = QVBoxLayout(dlg)
    vbox.addWidget(QLabel("勾选需要在 ClusterView / SimilarityView 中显示的列（默认自动精简，避免过宽）："))

    preset_row = QHBoxLayout()
    btn_min = QPushButton("极简精修 (Minimal)")
    btn_std = QPushButton("标准质控 (Standard)")
    btn_all = QPushButton("全部显示 (All)")
    preset_row.addWidget(btn_min)
    preset_row.addWidget(btn_std)
    preset_row.addWidget(btn_all)
    vbox.addLayout(preset_row)

    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    host = QWidget()
    grid = QGridLayout(host)
    checks: dict[str, QCheckBox] = {}
    for idx, col in enumerate(cols):
        cb = QCheckBox(col)
        is_hidden = tv.isColumnHidden(idx) if (tv is not None and hasattr(tv, "isColumnHidden")) else False
        cb.setChecked(not is_hidden)
        if col in ("id", "similarity"):
            cb.setChecked(True)
            cb.setEnabled(False)
        checks[col] = cb
        grid.addWidget(cb, idx // 2, idx % 2)
    scroll.setWidget(host)
    vbox.addWidget(scroll, 1)

    state = {"preset": "custom"}

    def _select_preset(name: str):
        state["preset"] = name
        hidden = _compute_hidden_set_for_preset(cols, name)
        for col, cb in checks.items():
            if col not in ("id", "similarity"):
                cb.setChecked(col not in hidden)

    btn_min.clicked.connect(lambda: _select_preset("minimal"))
    btn_std.clicked.connect(lambda: _select_preset("standard"))
    btn_all.clicked.connect(lambda: _select_preset("all"))

    btn_row = QHBoxLayout()
    btn_ok = QPushButton("应用并保存 (Apply & Save)")
    btn_cancel = QPushButton("取消")
    btn_row.addStretch(1)
    btn_row.addWidget(btn_ok)
    btn_row.addWidget(btn_cancel)
    vbox.addLayout(btn_row)

    def _apply():
        hidden = {col for col, cb in checks.items() if not cb.isChecked()}
        _apply_hidden_columns_to_table(cv, hidden)
        _apply_hidden_columns_to_table(sv, hidden)
        save_column_prefs(sorted(hidden), preset=state["preset"])
        dlg.accept()

    btn_ok.clicked.connect(_apply)
    btn_cancel.clicked.connect(dlg.reject)
    dlg.exec_()


# =============================================================================
# Plugin 1: InVivoCurationPlugin
# =============================================================================
class InVivoCurationPlugin(IPlugin):
    """Adds 9 manual denoising, density re-clustering, merge-readiness & official QC tools to Phy."""

    def attach_to_controller(self, controller: Any) -> None:
        mgr = _LiveAutoMergeManager(controller)
        controller._invivo_automerge_manager = mgr
        mgr.bind_supervisor()

        @connect(sender=controller)
        def on_controller_ready(sender):
            mgr.bind_supervisor()

        def _prepare_selection(tag: str, min_spikes: int = 10):
            cluster_ids = _normalize_cluster_ids(getattr(controller.supervisor, "selected", []))
            if not cluster_ids:
                print(f"[{tag}] No cluster selected.")
                return None, None
            spike_ids = _get_live_spike_ids(controller, cluster_ids)
            if len(spike_ids) < min_spikes:
                print(f"[{tag}] Selected clusters {cluster_ids} have only {len(spike_ids)} spikes (< {min_spikes}).")
                return None, None
            return cluster_ids, spike_ids

        @connect(sender=controller)
        def on_gui_ready(sender, gui):
            mgr.bind_supervisor()
            if hasattr(gui, "destroyed") and hasattr(gui.destroyed, "connect"):
                try:
                    gui.destroyed.connect(mgr.cleanup)
                except Exception:
                    pass
            mgr.schedule_initial_if_missing()
            # --- 1. Amplitude Cutoff / MAD-IQR Stripper (Alt+A) ---
            @controller.supervisor.actions.add(shortcut="alt+a", menu="Clustering", set_busy=False)
            def strip_amplitude_cutoff():
                tag = "AmplitudeCutoff"
                try:
                    cluster_ids, spike_ids = _prepare_selection(tag, min_spikes=10)
                    if spike_ids is None:
                        return
                    amps_arr = getattr(controller.model, "amplitudes", None)
                    if amps_arr is None or len(amps_arr) <= int(np.max(spike_ids)):
                        print(f"[{tag}] model.amplitudes unavailable.")
                        return
                    live_amps = np.asarray(amps_arr[spike_ids], dtype=np.float64)
                    fin = live_amps[np.isfinite(live_amps)]
                    stats_txt = (
                        f"Min={np.min(fin):.2f}, P1={np.percentile(fin, 1):.2f}, "
                        f"Med={np.median(fin):.2f}, P99={np.percentile(fin, 99):.2f}, Max={np.max(fin):.2f}"
                        if len(fin)
                        else "No finite amplitudes"
                    )
                    p = _prompt_engine_params(
                        gui,
                        "amplitude_cutoff",
                        f"[{tag}] 全量脉冲幅度精准截断器",
                        f"已选簇 {cluster_ids}（全量 {len(spike_ids):,} spikes，绕过1万抽样）| {stats_txt}",
                        AMP_CUTOFF_SPECS,
                    )
                    if p is None:
                        return
                    with _get_busy_cursor_ctx():
                        labels = _strip_amplitude_outliers(live_amps, **p)
                        _safe_split(controller, spike_ids, labels, tag)
                except Exception as exc:
                    print(f"[{tag}] Execution error: {exc}")
                    traceback.print_exc()

            # --- 2. Waveform Template Match & L2 Residual Stripper (Alt+R) ---
            @controller.supervisor.actions.add(shortcut="alt+r", menu="Clustering", set_busy=False)
            def strip_waveform_residual():
                tag = "WaveformMatch"
                try:
                    cluster_ids, spike_ids = _prepare_selection(tag, min_spikes=10)
                    if spike_ids is None:
                        return
                    p = _prompt_engine_params(
                        gui,
                        "waveform_residual",
                        f"[{tag}] 波形模板相关性与 L2 残差剥离器",
                        f"已选簇 {cluster_ids}（共 {len(spike_ids):,} spikes）| 按波形全窗相关系数与残差能量剔除杂波",
                        WAVEFORM_RESIDUAL_SPECS,
                    )
                    if p is None:
                        return
                    with _get_busy_cursor_ctx():
                        wfs, src = _extract_per_spike_waveforms_for_qc(controller, cluster_ids, spike_ids)
                        if wfs is None:
                            print(f"[{tag}] Could not load per-spike waveforms (source={src}).")
                            return
                        print(f"[{tag}] Loaded {len(spike_ids):,} waveforms from {src} {wfs.shape}.")
                        labels = _strip_waveform_residual_outliers(wfs, **p)
                        _safe_split(controller, spike_ids, labels, tag)
                except Exception as exc:
                    print(f"[{tag}] Execution error: {exc}")
                    traceback.print_exc()

            # --- 3. Isolation Forest Halo Stripper (Alt+I) ---
            @controller.supervisor.actions.add(shortcut="alt+i", menu="Clustering", set_busy=False)
            def strip_isolation_forest():
                tag = "IsolationForest"
                try:
                    cluster_ids, spike_ids = _prepare_selection(tag, min_spikes=15)
                    if spike_ids is None:
                        return
                    p = _prompt_engine_params(
                        gui,
                        "isolation_forest",
                        f"[{tag}] 孤立森林非参数离群点剥离",
                        f"已选簇 {cluster_ids}（共 {len(spike_ids):,} spikes）| 适用于偏态/爆簇衰减等非高斯簇外围去噪",
                        ISOLATION_FOREST_SPECS,
                    )
                    if p is None:
                        return
                    with _get_busy_cursor_ctx():
                        X = _extract_cluster_features(controller, cluster_ids, spike_ids)
                        if X is None:
                            print(f"[{tag}] Features unavailable.")
                            return
                        labels = _strip_isolation_forest(X, **p)
                        _safe_split(controller, spike_ids, labels, tag)
                except Exception as exc:
                    print(f"[{tag}] Execution error: {exc}")
                    traceback.print_exc()

            # --- 4. Local Outlier Factor (LOF) Stripper (Alt+L) ---
            @controller.supervisor.actions.add(shortcut="alt+l", menu="Clustering", set_busy=False)
            def strip_local_outlier_factor():
                tag = "LOF"
                try:
                    cluster_ids, spike_ids = _prepare_selection(tag, min_spikes=20)
                    if spike_ids is None:
                        return
                    p = _prompt_engine_params(
                        gui,
                        "lof_strip",
                        f"[{tag}] 局部离群因子 (LOF) 密度剥离",
                        f"已选簇 {cluster_ids}（共 {len(spike_ids):,} spikes）| 削去弯曲流形外围与簇间稀疏桥杂点",
                        LOF_SPECS,
                    )
                    if p is None:
                        return
                    with _get_busy_cursor_ctx():
                        X = _extract_cluster_features(controller, cluster_ids, spike_ids)
                        if X is None:
                            print(f"[{tag}] Features unavailable.")
                            return
                        labels = _strip_local_outlier_factor(X, **p)
                        _safe_split(controller, spike_ids, labels, tag)
                except Exception as exc:
                    print(f"[{tag}] Execution error: {exc}")
                    traceback.print_exc()

            # --- 5. Duplicate & Cross-Channel Sync Artifact Peeler (Alt+D) ---
            @controller.supervisor.actions.add(shortcut="alt+d", menu="Clustering", set_busy=False)
            def peel_duplicate_sync():
                tag = "DupSyncPeeler"
                try:
                    cluster_ids, spike_ids = _prepare_selection(tag, min_spikes=5)
                    if spike_ids is None:
                        return
                    p = _prompt_engine_params(
                        gui,
                        "dup_sync_peel",
                        f"[{tag}] 重复检测 (<0.3ms) 与跨通道同步伪影剥离",
                        f"已选簇 {cluster_ids}（共 {len(spike_ids):,} spikes）| 剔除双检脉冲及运动/咀嚼全阵列同步杂波",
                        DUP_SYNC_PEEL_SPECS,
                    )
                    if p is None:
                        return
                    with _get_busy_cursor_ctx():
                        model = controller.model
                        sr = float(getattr(model, "sample_rate", 20000.0) or 20000.0)
                        samples = model.spike_samples[spike_ids]
                        X = _extract_cluster_features(controller, cluster_ids, spike_ids)
                        all_samples = getattr(model, "spike_samples", None)
                        all_shanks = None
                        ch_shanks = getattr(model, "channel_shanks", None)
                        sc = getattr(controller.supervisor.clustering, "spike_clusters", None)
                        if p["peel_sync"] and ch_shanks is not None and sc is not None and all_samples is not None:
                            # Map each spike's cluster -> best_channel -> shank
                            cid_to_sh: dict[int, int] = {}
                            for c in np.unique(sc):
                                try:
                                    bch = int(controller.get_best_channels(int(c))[0])
                                    cid_to_sh[int(c)] = int(ch_shanks[bch]) if bch < len(ch_shanks) else 0
                                except Exception:
                                    cid_to_sh[int(c)] = 0
                            all_shanks = np.array([cid_to_sh.get(int(c), 0) for c in sc], dtype=np.int64)
                        labels = _peel_duplicate_and_sync_artifacts(
                            samples, X, all_spike_samples=all_samples, all_spike_shanks=all_shanks, sr=sr, **p
                        )
                        _safe_split(controller, spike_ids, labels, tag)
                except Exception as exc:
                    print(f"[{tag}] Execution error: {exc}")
                    traceback.print_exc()

            # --- 6. Direct HDBSCAN / OPTICS Density Split (Alt+O) ---
            @controller.supervisor.actions.add(shortcut="alt+o", menu="Clustering", set_busy=False)
            def recluster_direct_density():
                tag = "DirectDensity"
                try:
                    cluster_ids, spike_ids = _prepare_selection(tag, min_spikes=20)
                    if spike_ids is None:
                        return
                    p = _prompt_engine_params(
                        gui,
                        "direct_density",
                        f"[{tag}] 直通 HDBSCAN / OPTICS 高维密度聚类",
                        f"已选簇 {cluster_ids}（共 {len(spike_ids):,} spikes）| 跳过 UMAP 降维失真，分簇+去光晕二合一",
                        DIRECT_DENSITY_SPECS,
                    )
                    if p is None:
                        return
                    with _get_busy_cursor_ctx():
                        X = _extract_cluster_features(controller, cluster_ids, spike_ids)
                        if X is None:
                            print(f"[{tag}] Features unavailable.")
                            return
                        labels = _recluster_direct_density(X, **p)
                        _safe_split(controller, spike_ids, labels, tag)
                except Exception as exc:
                    print(f"[{tag}] Execution error: {exc}")
                    traceback.print_exc()

            # --- 7. Time-Drift & Epoch Window Splitter (Alt+S) ---
            @controller.supervisor.actions.add(shortcut="alt+s", menu="Clustering", set_busy=False)
            def split_time_drift():
                tag = "TimeDriftSplit"
                try:
                    cluster_ids, spike_ids = _prepare_selection(tag, min_spikes=10)
                    if spike_ids is None:
                        return
                    model = controller.model
                    sr = float(getattr(model, "sample_rate", 20000.0) or 20000.0)
                    t_sec = np.asarray(model.spike_samples[spike_ids], dtype=np.float64) / sr
                    dur_s = float(getattr(model, "duration", 0.0) or (np.max(t_sec) if len(t_sec) else 0.0))
                    p = _prompt_engine_params(
                        gui,
                        "time_drift",
                        f"[{tag}] 时间漂移与时段窗口拆分器",
                        f"已选簇 {cluster_ids}（{len(spike_ids):,} spikes）| 录音总长 {dur_s:.1f}s，当前簇 [{np.min(t_sec):.1f}s .. {np.max(t_sec):.1f}s]",
                        TIME_DRIFT_SPECS,
                    )
                    if p is None:
                        return
                    with _get_busy_cursor_ctx():
                        X = _extract_cluster_features(controller, cluster_ids, spike_ids)
                        labels = _split_time_drift_or_epoch(t_sec, X, **p)
                        _safe_split(controller, spike_ids, labels, tag)
                except Exception as exc:
                    print(f"[{tag}] Execution error: {exc}")
                    traceback.print_exc()

            # --- 8. Pairwise Merge Readiness Inspector (Alt+P) ---
            @controller.supervisor.actions.add(shortcut="alt+p", menu="Clustering", set_busy=False)
            def inspect_merge_readiness():
                try:
                    _show_merge_inspector_dialog(controller, gui)
                except Exception as exc:
                    print(f"[MergeInspector] Error: {exc}")
                    traceback.print_exc()

            # --- 9. Official QC Suite Inspector (Alt+J) ---
            @controller.supervisor.actions.add(shortcut="alt+j", menu="Clustering", set_busy=False)
            def inspect_official_qc_suite():
                try:
                    _show_official_qc_dialog(controller, gui)
                except Exception as exc:
                    print(f"[OfficialQC] Error: {exc}")
                    traceback.print_exc()


# =============================================================================
# Plugin 2: InVivoPhyUXGuardPlugin
# =============================================================================
class InVivoPhyUXGuardPlugin(IPlugin):
    """Fixes Phy 2.1.0 UX/stability bugs: visible `group` column, Column Manager, & AmplitudeView KeyError/zoom."""

    def attach_to_controller(self, controller: Any) -> None:
        patched_views: set[int] = set()

        def _ensure_group_column_visible() -> None:
            sup = getattr(controller, "supervisor", None)
            if sup is None:
                return
            cols = getattr(sup, "columns", None)
            if isinstance(cols, list) and "group" not in cols:
                idx = 1 if len(cols) >= 1 else 0
                cols.insert(idx, "group")
                cv = getattr(sup, "cluster_view", None)
                if cv is not None and "group" not in getattr(cv, "columns", ()):
                    try:
                        sup._reset_cluster_view()
                    except Exception as exc:
                        logger.debug(f"Could not reset cluster_view for group column: {exc}")

        def _apply_column_prefs_now() -> None:
            sup = getattr(controller, "supervisor", None)
            cv = getattr(sup, "cluster_view", None)
            sv = getattr(sup, "similarity_view", None)
            cols = list(getattr(cv, "columns", ()) or ())
            if not cols:
                return
            prefs = load_column_prefs()
            if prefs is not None and isinstance(prefs.get("hidden_columns"), list):
                hidden = set(str(c) for c in prefs["hidden_columns"])
            elif len(cols) > 14:
                hidden = _compute_hidden_set_for_preset(cols, "standard")
                print("[UXGuard] ClusterView columns > 14; auto-applied 'standard' preset. Press Ctrl+Shift+C to customize.")
            else:
                hidden = set()
            if hidden:
                _apply_hidden_columns_to_table(cv, hidden)
                _apply_hidden_columns_to_table(sv, hidden)

        def _patch_amplitude_view(view: Any) -> None:
            if view is None or id(view) in patched_views:
                return
            if type(view).__name__ != "AmplitudeView":
                return
            patched_views.add(id(view))

            # 1. Relax Y constrain bounds so zooming out reaches extreme outliers while preserving quantile=0.99
            try:
                pz = getattr(getattr(view, "canvas", None), "panzoom", None)
                if pz is not None and hasattr(pz, "set_constrain_bounds"):
                    pz.set_constrain_bounds((-2, -1e4, +2, +1e4))
            except Exception as exc:
                logger.debug(f"AmplitudeView panzoom patch skipped: {exc}")

            # 2. Wrap view.plot to filter stale cluster_ids after split/merge/undo (prevents KeyError in base.py:340)
            orig_plot = getattr(view, "plot", None)
            if callable(orig_plot) and not getattr(view, "_invivo_ux_patched", False):
                def _safe_plot(*args, **kwargs):
                    spc = getattr(getattr(getattr(controller, "supervisor", None), "clustering", None), "spikes_per_cluster", None)
                    if isinstance(spc, dict):
                        cur = list(getattr(view, "cluster_ids", ()) or ())
                        valid = [c for c in cur if c in spc and len(spc[c]) > 0]
                        if not valid:
                            sel = list(getattr(controller.supervisor, "selected", ()) or ())
                            valid = [c for c in sel if c in spc and len(spc[c]) > 0]
                        if not valid:
                            return None
                        view.cluster_ids = valid
                    return orig_plot(*args, **kwargs)

                view.plot = _safe_plot
                view._invivo_ux_patched = True

        _ensure_group_column_visible()

        @connect(sender=controller)
        def on_controller_ready(sender):
            _ensure_group_column_visible()

        @connect(sender=controller)
        def on_view_attached(view, gui):
            _patch_amplitude_view(view)

        @connect(sender=controller)
        def on_gui_ready(sender, gui):
            _ensure_group_column_visible()
            _apply_column_prefs_now()
            for v in list(getattr(gui, "views", []) or []):
                _patch_amplitude_view(v)

            def _open_col_mgr():
                _show_column_manager_dialog(controller, gui)

            if hasattr(gui, "view_actions") and hasattr(gui.view_actions, "add"):
                gui.view_actions.add(
                    _open_col_mgr,
                    name="Manage ClusterView Columns...",
                    shortcut="Ctrl+Shift+C",
                    alias="manage_cluster_columns",
                    set_busy=False,
                    docstring="Show/hide ClusterView columns (Minimal / Standard / All presets).",
                )
            else:
                from PyQt5.QtWidgets import QAction

                act = QAction("Manage ClusterView Columns...", gui)
                act.setShortcut("Ctrl+Shift+C")
                act.triggered.connect(_open_col_mgr)
                menu = gui.get_menu("&View") if hasattr(gui, "get_menu") else None
                if menu is not None:
                    menu.addAction(act)
