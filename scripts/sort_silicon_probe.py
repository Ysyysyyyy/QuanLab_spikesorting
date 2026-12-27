#!/usr/bin/env python3
"""Backward-compatible CLI wrapper for high-density silicon probe sorting (`neuroflow_ephys`)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from neuroflow_ephys.config.models import (  # noqa: E402
    ExportConfig,
    InputConfig,
    PipelineConfig,
    PostprocessConfig,
    PreprocessConfig,
    ProbeConfig,
    RuntimeConfig,
    SorterConfig,
)
from neuroflow_ephys.pipeline.runner import run_recipe  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(
        description="High-Density Silicon Probe Spike Sorting (KS4 / MS5 / TDC2 / SC2 / Lupin).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data-path", required=True, type=str)
    p.add_argument("--output-dir", default="./silicon_sorted_results", type=str)
    p.add_argument("--data-format", default="auto", type=str)
    p.add_argument("--n-channels", default=None, type=int)
    p.add_argument("--sampling-frequency", default=None, type=float)
    p.add_argument("--stream-id", default=None, type=str)
    p.add_argument("--binary-dtype", default="int16", type=str)
    p.add_argument("--gain-to-uv", default=None, type=float)
    p.add_argument("--start-sec", default=None, type=float)
    p.add_argument("--end-sec", default=None, type=float)
    p.add_argument("--n-jobs", default=1, type=int)
    p.add_argument("--chunk-duration", default="1s", type=str)
    p.add_argument("--probe-type", default="linear", choices=["linear", "staggered"])
    p.add_argument("--probe-pitch", default=20.0, type=float)
    p.add_argument("--probe-file", default=None, type=str)
    p.add_argument("--filter-type", default="bandpass", choices=["bandpass", "highpass", "none"])
    p.add_argument("--freq-min", default=300.0, type=float)
    p.add_argument("--freq-max", default=6000.0, type=float)
    p.add_argument("--notch-freq", default=None, type=float)
    p.add_argument("--notch-q", default=30.0, type=float)
    p.add_argument("--apply-phase-shift", action="store_true", default=False)
    p.add_argument("--artifact-removal", default="none", choices=["none", "saturation", "envelope"])
    p.add_argument("--skip-bad-channel-detection", action="store_true", default=False)
    p.add_argument("--bad-channel-method", default="auto", choices=["auto", "coherence+psd", "mad", "std", "neighborhood_r2"])
    p.add_argument("--max-bad-channel-fraction", default=0.5, type=float)
    p.add_argument("--allow-high-bad-fraction", action="store_true", default=False)
    p.add_argument("--remove-channels", default=None, type=str)
    p.add_argument("--denoising", default="cmr", choices=["cmr", "car", "destripe", "local_cmr", "local_car", "none"])
    p.add_argument("--motion-preset", default="none", choices=["none", "dredge_fast", "dredge", "nonrigid_accurate", "nonrigid_fast_and_accurate", "rigid_fast", "kilosort_like"])
    p.add_argument("--cache-preprocessed", action="store_true", default=False)
    p.add_argument("--sorter", default="kilosort4", choices=["kilosort4", "mountainsort5", "tridesclous2", "spykingcircus2", "lupin"])
    p.add_argument("--group-by-shank", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--nblocks", default=1, type=int)
    p.add_argument("--ks4-th-universal", default=9.0, type=float)
    p.add_argument("--ks4-th-learned", default=8.0, type=float)
    p.add_argument("--ks4-batch-size", default=60000, type=int)
    p.add_argument("--ks4-dmin", default=None, type=float)
    p.add_argument("--ks4-dminx", default=None, type=float)
    p.add_argument("--ks4-whitening-range", default=None, type=int)
    p.add_argument("--ks4-nearest-chans", default=None, type=int)
    p.add_argument("--ks4-max-channel-distance", default=None, type=float)
    p.add_argument("--ks4-artifact-threshold", default=None, type=float)
    p.add_argument("--ks4-templates-from-data", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--ms5-scheme", default="2", choices=["1", "2", "3"])
    p.add_argument("--ms5-detect-time-radius-ms", default=0.5, type=float)
    p.add_argument("--ms5-npca-per-channel", default=3, type=int)
    p.add_argument("--ms5-npca-per-subdivision", default=10, type=int)
    p.add_argument("--ms5-scheme3-block-duration-sec", default=1800, type=int)
    p.add_argument("--detect-sign", default=-1, type=int, choices=[-1, 0, 1])
    p.add_argument("--detect-threshold", default=None, type=float)
    p.add_argument("--tdc2-peak-sign", default=None, choices=["neg", "pos", "both"])
    p.add_argument("--tdc2-motion-correction", action="store_true", default=False)
    p.add_argument("--sc2-motion-correction", action="store_true", default=False)
    p.add_argument("--lupin-motion-correction", action="store_true", default=False)
    p.add_argument("--remove-duplicated-spikes", action="store_true", default=False)
    p.add_argument("--duplicate-censored-ms", default=0.3, type=float)
    p.add_argument("--remove-redundant-units", action="store_true", default=False)
    p.add_argument("--redundant-threshold", default=0.9, type=float)
    p.add_argument("--max-spikes-per-unit", default=500, type=int)
    p.add_argument("--similarity-method", default="l1", choices=["l1", "cosine"])
    p.add_argument("--auto-merge-mode", default="suggest", choices=["suggest", "none", "temporal_splits", "similarity_correlograms", "x_contaminations", "both"])
    p.add_argument("--curation-method", default="bombcell", choices=["bombcell", "threshold", "unitrefine", "none"])
    p.add_argument("--qc-preset", default="allen", choices=["allen", "ibl", "custom"])
    p.add_argument("--qc-max-isi", default=0.5, type=float)
    p.add_argument("--qc-max-amp-cutoff", default=0.1, type=float)
    p.add_argument("--qc-min-presence", default=0.8, type=float)
    p.add_argument("--qc-min-snr", default=2.0, type=float)
    p.add_argument("--curation-thresholds-file", default=None, type=str)
    p.add_argument("--unitrefine-noise-model", default=None, type=str)
    p.add_argument("--unitrefine-sua-mua-model", default=None, type=str)
    p.add_argument("--no-apply-auto-groups", action="store_true", default=False)
    p.add_argument("--no-copy-binary", action="store_true", default=False)
    p.add_argument("--no-waveforms", action="store_true", default=False)

    a = p.parse_args()
    cfg = PipelineConfig(
        kind="continuous",
        input=InputConfig(
            data_path=a.data_path,
            data_format=a.data_format,
            n_channels=a.n_channels,
            sampling_frequency=a.sampling_frequency,
            stream_id=a.stream_id,
            binary_dtype=a.binary_dtype,
            gain_to_uv=a.gain_to_uv,
            start_sec=a.start_sec,
            end_sec=a.end_sec,
        ),
        runtime=RuntimeConfig(n_jobs=a.n_jobs, chunk_duration=a.chunk_duration, skip_if_exists=False),
        probe=ProbeConfig(
            kind="silicon",
            probe_type=a.probe_type,
            probe_pitch=a.probe_pitch,
            probe_file=a.probe_file,
        ),
        preprocess=PreprocessConfig(
            apply_phase_shift=a.apply_phase_shift,
            filter_type=a.filter_type,
            freq_min=a.freq_min,
            freq_max=a.freq_max,
            notch_freq=a.notch_freq,
            notch_q=a.notch_q,
            artifact_removal=a.artifact_removal,
            detect_bad_channels=not a.skip_bad_channel_detection,
            bad_channel_method=a.bad_channel_method,
            max_bad_channel_fraction=a.max_bad_channel_fraction,
            allow_high_bad_fraction=a.allow_high_bad_fraction,
            remove_channels=a.remove_channels,
            denoising=a.denoising,
            motion_preset=a.motion_preset,
            cache_preprocessed=a.cache_preprocessed,
        ),
        sorter=SorterConfig(
            name=a.sorter,
            group_by_shank=a.group_by_shank,
            nblocks=a.nblocks,
            ks4_th_universal=a.ks4_th_universal,
            ks4_th_learned=a.ks4_th_learned,
            ks4_batch_size=a.ks4_batch_size,
            ks4_dmin=a.ks4_dmin,
            ks4_dminx=a.ks4_dminx,
            ks4_whitening_range=a.ks4_whitening_range,
            ks4_nearest_chans=a.ks4_nearest_chans,
            ks4_max_channel_distance=a.ks4_max_channel_distance,
            ks4_artifact_threshold=a.ks4_artifact_threshold,
            ks4_templates_from_data=a.ks4_templates_from_data,
            ms5_scheme=a.ms5_scheme,
            ms5_detect_time_radius_ms=a.ms5_detect_time_radius_ms,
            ms5_npca_per_channel=a.ms5_npca_per_channel,
            ms5_npca_per_subdivision=a.ms5_npca_per_subdivision,
            ms5_scheme3_block_duration_sec=a.ms5_scheme3_block_duration_sec,
            detect_sign=a.detect_sign,
            detect_threshold=a.detect_threshold,
            tdc2_peak_sign=a.tdc2_peak_sign,
            tdc2_motion_correction=a.tdc2_motion_correction,
            sc2_motion_correction=a.sc2_motion_correction,
            lupin_motion_correction=a.lupin_motion_correction,
        ),
        postprocess=PostprocessConfig(
            remove_duplicated_spikes=a.remove_duplicated_spikes,
            duplicate_censored_ms=a.duplicate_censored_ms,
            remove_redundant_units=a.remove_redundant_units,
            redundant_threshold=a.redundant_threshold,
            max_spikes_per_unit=a.max_spikes_per_unit,
            similarity_method=a.similarity_method,
            auto_merge_mode=a.auto_merge_mode,
            curation_method=a.curation_method,
            qc_preset=a.qc_preset,
            qc_max_isi=a.qc_max_isi,
            qc_max_amp_cutoff=a.qc_max_amp_cutoff,
            qc_min_presence=a.qc_min_presence,
            qc_min_snr=a.qc_min_snr,
            curation_thresholds_file=a.curation_thresholds_file,
            unitrefine_noise_model=a.unitrefine_noise_model,
            unitrefine_sua_mua_model=a.unitrefine_sua_mua_model,
        ),
        export=ExportConfig(
            output_dir=a.output_dir,
            apply_auto_groups=not a.no_apply_auto_groups,
            copy_binary=not a.no_copy_binary,
            add_waveforms=not a.no_waveforms,
        ),
    )
    run_recipe(cfg)


if __name__ == "__main__":
    main()
