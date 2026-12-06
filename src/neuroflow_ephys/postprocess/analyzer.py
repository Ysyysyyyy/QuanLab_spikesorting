"""SortingAnalyzer extension computation, optional deduplication, and physiological QC."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import spikeinterface.curation as scur
import spikeinterface.full as si

from ..config.models import PostprocessConfig
from ..core.compat import si_numpy1_from_samples_compat


@dataclass
class PostprocessResult:
    """Computed SortingAnalyzer and quality/template metric tables."""

    sorting: si.BaseSorting
    analyzer: si.SortingAnalyzer
    qm_df: pd.DataFrame
    tm_df: pd.DataFrame | None
    good_count: int
    mua_count: int
    noise_count: int = 0


_BOMBCELL_TO_PHY: dict[str, str] = {
    "good": "good",
    "non_soma_good": "good",
    "mua": "mua",
    "non_soma_mua": "mua",
    "noise": "noise",
    "non_soma": "noise",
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

    if cfg.curation_method == "threshold":
        if cfg.curation_thresholds_file:
            thresholds: dict | str = cfg.curation_thresholds_file
        else:
            isi_col = "isi_violation" if "isi_violation" in qm_df.columns else "isi_violations_ratio"
            thresholds = {
                isi_col: {"less": float(cfg.qc_max_isi)},
                "amplitude_cutoff": {"less": float(cfg.qc_max_amp_cutoff)},
                "presence_ratio": {"greater": float(cfg.qc_min_presence)},
            }
            if "snr" in qm_df.columns:
                thresholds["snr"] = {"greater": float(cfg.qc_min_snr)}
        lbl_df = scur.threshold_metrics_label_units(
            metrics=qm_df,
            thresholds=thresholds,
            pass_label="good",
            fail_label="mua",
            operator="and",
            nan_policy="fail",
            column_name="group",
        )
        qm_df["group"] = lbl_df["group"].reindex(qm_df.index).fillna("mua").astype(str)
        return qm_df

    if cfg.curation_method == "bombcell":
        if analyzer is None:
            raise ValueError("curation_method='bombcell' requires a SortingAnalyzer instance.")
        bc_df = scur.bombcell_label_units(
            sorting_analyzer=analyzer,
            thresholds=cfg.curation_thresholds_file,
        )
        raw_labels = bc_df["bombcell_label"].reindex(qm_df.index).fillna("mua").astype(str)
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


def run_postprocessing(
    sorting: si.BaseSorting,
    rec_pre: si.BaseRecording,
    analyzer_dir: Path,
    cfg: PostprocessConfig,
    logger: logging.Logger | None = None,
) -> PostprocessResult:
    """Clean spikes/units, compute SortingAnalyzer extensions, and evaluate auto-QC."""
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
            tm_ext = analyzer.compute(
                "template_metrics",
                metric_names=["peak_to_trough_duration", "half_width", "repolarization_slope", "recovery_slope"],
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
    qm_df = qm_ext.get_data()

    qm_df = label_units_official(qm_df, analyzer, cfg)
    labels = qm_df["group"].to_numpy()
    good_count = int(np.sum(labels == "good"))
    mua_count = int(np.sum(labels == "mua"))
    noise_count = int(np.sum(labels == "noise"))

    if logger:
        logger.info(f"  Curation Method    : {cfg.curation_method}")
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
    )
