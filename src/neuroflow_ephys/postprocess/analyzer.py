"""SortingAnalyzer extension computation, optional deduplication, and physiological QC."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import spikeinterface.curation as scur
import spikeinterface.full as si
from spikeinterface.metrics.template.template_metrics import get_single_channel_template_metric_names

from ..config.models import PostprocessConfig
from ..core.compat import si_numpy1_from_samples_compat


@dataclass
class PostprocessResult:
    """Computed SortingAnalyzer, quality/template metric tables, and optional auto-merge outputs."""

    sorting: si.BaseSorting
    analyzer: si.SortingAnalyzer
    qm_df: pd.DataFrame
    tm_df: pd.DataFrame | None
    good_count: int
    mua_count: int
    noise_count: int = 0
    merge_suggestions: list[dict[str, Any]] = field(default_factory=list)
    auto_merge_log: dict[str, Any] | None = None


_BOMBCELL_TO_PHY: dict[str, str] = {
    "good": "good",
    "non_soma_good": "good",
    "mua": "mua",
    "non_soma_mua": "mua",
    "noise": "noise",
    "non_soma": "mua",
}

_UNITREFINE_TO_PHY: dict[str, str] = {
    "sua": "good",
    "good": "good",
    "neural": "good",
    "mua": "mua",
    "noise": "noise",
}


def label_units_official(
    qm_df: pd.DataFrame,
    analyzer: si.SortingAnalyzer | None,
    cfg: PostprocessConfig,
) -> pd.DataFrame:
    """Label units using official `spikeinterface.curation` (`threshold`, `bombcell`, or `unitrefine`)."""
    qm_df = qm_df.copy()
    if qm_df.empty:
        qm_df["group"] = pd.Series(dtype=str)
        return qm_df

    if cfg.curation_method == "none":
        qm_df["group"] = "unsorted"
        return qm_df

    if cfg.curation_method == "threshold":
        if cfg.curation_thresholds_file:
            lbl_df = scur.threshold_metrics_label_units(
                metrics=qm_df,
                thresholds=cfg.curation_thresholds_file,
                pass_label="good",
                fail_label="mua",
                operator="and",
                nan_policy="fail",
                column_name="group",
            )
            qm_df["group"] = lbl_df["group"].reindex(qm_df.index).fillna("mua").astype(str)
            return qm_df

        if cfg.qc_preset == "ibl":
            use_sl = "sliding_rp_violation" in qm_df.columns and qm_df["sliding_rp_violation"].notna().any()
            th_ibl: dict[str, dict[str, Any]] = {}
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
        if cfg.qc_preset == "allen":
            thresholds: dict[str, dict[str, Any]] = {
                "presence_ratio": {"greater": 0.9, "less": None},
                isi_col: {"greater": None, "less": 0.5},
                "amplitude_cutoff": {"greater": None, "less": 0.1},
            }
            nan_pol = "ignore"
        else:
            thresholds = {
                isi_col: {"less": float(cfg.qc_max_isi)},
                "amplitude_cutoff": {"less": float(cfg.qc_max_amp_cutoff)},
                "presence_ratio": {"greater": float(cfg.qc_min_presence)},
            }
            if "snr" in qm_df.columns:
                thresholds["snr"] = {"greater": float(cfg.qc_min_snr)}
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

    if cfg.curation_method == "bombcell":
        if analyzer is None:
            raise ValueError("curation_method='bombcell' requires a SortingAnalyzer instance.")
        if cfg.curation_thresholds_file:
            th: dict | str = cfg.curation_thresholds_file
        else:
            th = scur.bombcell_get_default_thresholds()
            if "sliding_rp_violation" not in qm_df.columns or not qm_df["sliding_rp_violation"].notna().any():
                th["mua"].pop("sliding_rp_violation", None)
                if "rp_contamination" in qm_df.columns:
                    th["mua"]["rp_contamination"] = {"greater": None, "less": 0.1}
        bc_df = scur.bombcell_label_units(
            sorting_analyzer=analyzer,
            thresholds=th,
        )
        bc_col = "bombcell_label" if "bombcell_label" in bc_df.columns else ("label" if "label" in bc_df.columns else bc_df.columns[0])
        raw_labels = bc_df[bc_col].reindex(qm_df.index).fillna("mua").astype(str)
        qm_df["bombcell_label"] = raw_labels
        qm_df["group"] = raw_labels.map(lambda x: _BOMBCELL_TO_PHY.get(x, "mua")).astype(str)
        return qm_df

    if cfg.curation_method == "unitrefine":
        if analyzer is None:
            raise ValueError("curation_method='unitrefine' requires a SortingAnalyzer instance.")
        if cfg.unitrefine_noise_model is None and cfg.unitrefine_sua_mua_model is None:
            raise ValueError(
                "curation_method='unitrefine' requires at least one of "
                "unitrefine_noise_model or unitrefine_sua_mua_model."
            )
        try:
            ur_df = scur.unitrefine_label_units(
                sorting_analyzer=analyzer,
                noise_neural_classifier=cfg.unitrefine_noise_model,
                sua_mua_classifier=cfg.unitrefine_sua_mua_model,
            )
        except ModuleNotFoundError as exc:
            raise ImportError(
                "curation_method='unitrefine' requires optional packages: pip install skops huggingface_hub"
            ) from exc
        raw_labels = ur_df["unitrefine_label"].reindex(qm_df.index).fillna("mua").astype(str)
        qm_df["unitrefine_label"] = raw_labels
        if "unitrefine_probability" in ur_df.columns:
            qm_df["unitrefine_probability"] = ur_df["unitrefine_probability"].reindex(qm_df.index)
        qm_df["group"] = raw_labels.map(lambda x: _UNITREFINE_TO_PHY.get(x, "mua")).astype(str)
        return qm_df

    raise ValueError(f"Unsupported curation_method: {cfg.curation_method}")


def _compute_analyzer_extensions(
    sorting: si.BaseSorting,
    rec_pre: si.BaseRecording,
    analyzer_dir: Path,
    cfg: PostprocessConfig,
    is_tetrode: bool,
    logger: logging.Logger | None,
) -> tuple[si.SortingAnalyzer, pd.DataFrame | None, pd.DataFrame]:
    with si_numpy1_from_samples_compat():
        analyzer = si.create_sorting_analyzer(
            sorting=sorting,
            recording=rec_pre,
            format="binary_folder",
            folder=str(analyzer_dir),
            overwrite=True,
        )

        analyzer.compute("random_spikes", method="uniform", max_spikes_per_unit=int(cfg.max_spikes_per_unit))
    analyzer.compute("waveforms", ms_before=float(cfg.ms_before), ms_after=float(cfg.ms_after))
    analyzer.compute("templates")
    analyzer.compute("noise_levels")
    analyzer.compute("spike_amplitudes")
    analyzer.compute("unit_locations")
    analyzer.compute("principal_components", n_components=3, mode="by_channel_local")
    analyzer.compute("template_similarity", method=str(cfg.similarity_method))

    if cfg.compute_amplitude_scalings:
        try:
            analyzer.compute("amplitude_scalings")
        except Exception as exc:
            if logger:
                logger.warning(f"  amplitude_scalings computation skipped: {exc}")

    tm_df: pd.DataFrame | None = None
    if cfg.compute_template_metrics:
        try:
            use_multi = (not is_tetrode) and (rec_pre.get_num_channels() >= 10)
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
            if logger:
                logger.warning(f"  template_metrics computation skipped: {exc}")

    if cfg.compute_correlograms:
        try:
            analyzer.compute("correlograms", window_ms=50.0, bin_ms=1.0)
        except Exception as exc:
            if logger:
                logger.warning(f"  correlograms computation skipped: {exc}")

    if cfg.compute_isi_histograms:
        try:
            analyzer.compute("isi_histograms", window_ms=100.0, bin_ms=5.0)
        except Exception as exc:
            if logger:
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
    if cfg.compute_pca_metrics and analyzer.has_extension("principal_components") and len(sorting.get_unit_ids()) >= 2:
        qm_names.extend(["isolation_distance", "l_ratio"])

    try:
        qm_ext = analyzer.compute("quality_metrics", metric_names=qm_names)
    except Exception as exc:
        if logger:
            logger.warning(f"  Full quality_metrics ({qm_names}) fell back to core metrics: {exc}")
        core_qm = [m for m in qm_names if m not in ("isolation_distance", "l_ratio", "sliding_rp_violation")]
        qm_ext = analyzer.compute("quality_metrics", metric_names=core_qm)

    qm_df = qm_ext.get_data()
    return analyzer, tm_df, qm_df


def _evaluate_auto_merge_continuous(
    analyzer: si.SortingAnalyzer,
    rec_pre: si.BaseRecording,
    cfg: PostprocessConfig,
    is_tetrode: bool,
    logger: logging.Logger | None,
) -> tuple[list[dict[str, Any]], list[tuple[Any, ...]]]:
    if cfg.auto_merge_mode == "none" or len(analyzer.unit_ids) < 2:
        return [], []

    unit_ids = list(analyzer.unit_ids)
    id_to_idx = {u: idx for idx, u in enumerate(unit_ids)}
    n_spk_map = analyzer.sorting.count_num_spikes_per_unit()

    unit_group_map: dict[Any, Any] = {}
    ch_groups = rec_pre.get_channel_groups()
    if ch_groups is not None:
        main_idx = analyzer.get_main_channels(outputs="index", with_dict=True)
        for u, ch_i in main_idx.items():
            unit_group_map[u] = int(ch_groups[int(ch_i)])

    sim_mat = None
    sim_ext = analyzer.get_extension("template_similarity")
    if sim_ext is not None:
        sim_mat = sim_ext.get_data()

    presets = (
        ("temporal_splits", "similarity_correlograms")
        if cfg.auto_merge_mode in ("suggest", "both")
        else (cfg.auto_merge_mode,)
    )
    rows: list[dict[str, Any]] = []
    seen: set[tuple[Any, Any, str]] = set()
    adj: dict[Any, set[Any]] = {}

    with si_numpy1_from_samples_compat():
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
                if logger:
                    logger.warning(f"  Official auto_merge ({preset}) skipped: {exc}")
                continue
            tmpl_diff = outs.get("templates_diff")
            pres_dist = outs.get("presence_distances")
            for grp in groups:
                g_list = list(grp)
                for i in range(len(g_list)):
                    for j in range(i + 1, len(g_list)):
                        ua, ub = g_list[i], g_list[j]
                        if is_tetrode and unit_group_map and unit_group_map.get(ua) != unit_group_map.get(ub):
                            continue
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
                                "si_unit_a": ua,
                                "si_unit_b": ub,
                                "tetrode": (unit_group_map.get(ua, 0) + 1) if unit_group_map else 0,
                                "preset": preset,
                                "cos_sim": round(cos_v, 4) if np.isfinite(cos_v) else float("nan"),
                                "template_diff": round(td_v, 4) if np.isfinite(td_v) else float("nan"),
                                "presence_dist_s": round(pd_v, 2) if np.isfinite(pd_v) else float("nan"),
                                "n_spikes_a": int(n_spk_map.get(ua, 0)),
                                "n_spikes_b": int(n_spk_map.get(ub, 0)),
                                "status": "suggested",
                            }
                        )
                        adj.setdefault(ua, set()).add(ub)
                        adj.setdefault(ub, set()).add(ua)

    visited: set[Any] = set()
    merge_groups: list[tuple[Any, ...]] = []
    for node in unit_ids:
        if node in visited or node not in adj:
            continue
        comp: list[Any] = []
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


def run_postprocessing(
    sorting: si.BaseSorting,
    rec_pre: si.BaseRecording,
    analyzer_dir: Path,
    cfg: PostprocessConfig,
    logger: logging.Logger | None = None,
    is_tetrode: bool = False,
) -> PostprocessResult:
    """Clean spikes/units, compute SortingAnalyzer extensions, evaluate auto-merge & official QC."""
    with si_numpy1_from_samples_compat():
        if cfg.remove_duplicated_spikes:
            sorting = si.remove_duplicated_spikes(
                sorting,
                censored_period_ms=float(cfg.duplicate_censored_ms),
                method="keep_first",
            )
            if logger:
                logger.info(f"  Removed duplicated spikes within {cfg.duplicate_censored_ms} ms.")

        if cfg.remove_redundant_units and len(sorting.get_unit_ids()) > 1:
            try:
                tmp_analyzer = si.create_sorting_analyzer(sorting=sorting, recording=rec_pre, format="memory")
                tmp_analyzer.compute("random_spikes", method="uniform", max_spikes_per_unit=100)
                tmp_analyzer.compute("templates", ms_before=1.0, ms_after=2.0)
                cleaned = scur.remove_redundant_units(
                    tmp_analyzer,
                    duplicate_threshold=float(cfg.redundant_threshold),
                    remove_strategy="minimum_shift",
                )
                n_before = len(sorting.get_unit_ids())
                n_after = len(cleaned.get_unit_ids())
                sorting = cleaned
                if logger and n_before != n_after:
                    logger.info(f"  Removed {n_before - n_after} redundant unit(s) (threshold={cfg.redundant_threshold}).")
            except Exception as exc:
                if logger:
                    logger.warning(f"  remove_redundant_units skipped: {exc}")

    analyzer, tm_df, qm_df = _compute_analyzer_extensions(
        sorting=sorting,
        rec_pre=rec_pre,
        analyzer_dir=analyzer_dir,
        cfg=cfg,
        is_tetrode=is_tetrode,
        logger=logger,
    )

    merge_rows, merge_groups = _evaluate_auto_merge_continuous(
        analyzer=analyzer,
        rec_pre=rec_pre,
        cfg=cfg,
        is_tetrode=is_tetrode,
        logger=logger,
    )
    auto_merge_log: dict[str, Any] | None = None
    if cfg.auto_merge_mode not in ("none", "suggest") and merge_groups:
        import json

        n_before = len(sorting.get_unit_ids())
        with si_numpy1_from_samples_compat():
            sorting = scur.MergeUnitsSorting(sorting, units_to_merge=merge_groups)
        analyzer, tm_df, qm_df = _compute_analyzer_extensions(
            sorting=sorting,
            rec_pre=rec_pre,
            analyzer_dir=analyzer_dir,
            cfg=cfg,
            is_tetrode=is_tetrode,
            logger=logger,
        )
        for mr in merge_rows:
            mr["status"] = "merged"
        auto_merge_log = {
            "auto_merge_mode": cfg.auto_merge_mode,
            "merged_groups": [[str(u) for u in g] for g in merge_groups],
            "n_units_before": n_before,
            "n_units_after": len(sorting.get_unit_ids()),
        }
        (analyzer_dir.parent / "auto_merge_log.json").write_text(
            json.dumps(auto_merge_log, indent=2),
            encoding="utf-8",
        )
        if logger:
            logger.info(
                f"  Applied official auto_merge ({cfg.auto_merge_mode}): "
                f"{n_before} -> {len(sorting.get_unit_ids())} units."
            )

    qm_df = label_units_official(qm_df, analyzer, cfg)
    labels = qm_df["group"].to_numpy()
    good_count = int(np.sum(labels == "good"))
    mua_count = int(np.sum(labels == "mua"))
    noise_count = int(np.sum(labels == "noise"))

    if logger:
        logger.info(f"  Curation Method    : {cfg.curation_method} (preset={cfg.qc_preset})")
        logger.info(f"  Single Units (Good): {good_count} / {len(qm_df)}")
        logger.info(f"  Multi-Units (MUA)  : {mua_count} / {len(qm_df)}")
        if noise_count > 0:
            logger.info(f"  Noise Units        : {noise_count} / {len(qm_df)}")

    return PostprocessResult(
        sorting=sorting,
        analyzer=analyzer,
        qm_df=qm_df,
        tm_df=tm_df,
        good_count=good_count,
        mua_count=mua_count,
        noise_count=noise_count,
        merge_suggestions=merge_rows,
        auto_merge_log=auto_merge_log,
    )
