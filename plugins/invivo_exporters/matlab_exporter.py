"""Official MATLAB `.mat` and Buzsaki CellExplorer `*.spikes.cellinfo.mat` exporters via `scipy.io.savemat`."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from .base import BaseExporter, CuratedDataset, ExportArtifact, ExportOptions

logger = logging.getLogger("phy.plugins.invivo_export.matlab")

_MAX_MAT_V5_BYTES = 1_800_000_000  # ~1.8 GB safety margin below MATLAB v5 2 GB limit


def _sanitize_mat_value(val: Any) -> Any:
    if val is None:
        return ""
    if isinstance(val, (np.integer, int)):
        return int(val)
    if isinstance(val, (np.floating, float)):
        return float(val) if not np.isnan(val) else np.nan
    if isinstance(val, (np.bool_, bool)):
        return bool(val)
    return str(val)


class MatlabStructExporter(BaseExporter):
    id = "matlab"
    display_name = "MATLAB Struct (.mat)"
    category = "MATLAB Ecosystem"
    official_library = "scipy.io.savemat"
    description = "General MATLAB struct with unit spike times, amplitudes, QC table, waveforms, and ACG/ISI."
    required_modules = ("scipy",)

    def export(
        self,
        dataset: CuratedDataset,
        out_dir: Path,
        options: ExportOptions,
    ) -> ExportArtifact:
        from scipy.io import savemat

        out_dir.mkdir(parents=True, exist_ok=True)
        session = options.session_meta.session_id or "session"
        mat_path = out_dir / f"{session}_curated.mat"

        n_u = len(dataset.unit_ids)
        times_cell = np.empty((1, max(n_u, 1)), dtype=object)
        amps_cell = np.empty((1, max(n_u, 1)), dtype=object)
        wf_mean_cell = np.empty((1, max(n_u, 1)), dtype=object)
        acg_cell = np.empty((1, max(n_u, 1)), dtype=object)
        isi_cell = np.empty((1, max(n_u, 1)), dtype=object)
        sampled_wf_cell = np.empty((1, max(n_u, 1)), dtype=object)

        total_bytes = 0
        for i, uid in enumerate(dataset.unit_ids):
            idx = dataset.unit_spike_indices.get(uid, np.empty(0, dtype=np.int64))
            t_u = np.sort(dataset.spike_times_sec[idx]).astype(np.float64)
            a_u = dataset.amplitudes[idx].astype(np.float32)
            times_cell[0, i] = t_u
            amps_cell[0, i] = a_u
            total_bytes += t_u.nbytes + a_u.nbytes

            wf_mean_cell[0, i] = dataset.waveform_mean.get(uid, np.empty((0, 0), dtype=np.float32))
            acg_cell[0, i] = dataset.acg.get(uid, np.empty(0, dtype=np.int64))
            isi_cell[0, i] = dataset.isi_hist.get(uid, np.empty(0, dtype=np.int64))
            if uid in dataset.sampled_waveforms:
                sw = dataset.sampled_waveforms[uid]
                total_bytes += sw.nbytes
                sampled_wf_cell[0, i] = sw
            else:
                sampled_wf_cell[0, i] = np.empty((0, 0, 0), dtype=np.float32)

        include_sampled = bool(dataset.sampled_waveforms) and total_bytes < _MAX_MAT_V5_BYTES
        msg_note = ""
        if bool(dataset.sampled_waveforms) and not include_sampled:
            msg_note = " (skipped sampled_waveforms due to >1.8 GB MAT v5 limit; use HDF5 for full payloads)"
            logger.warning(msg_note.strip())

        unit_meta = {
            str(col): np.array([_sanitize_mat_value(v) for v in dataset.unit_table[col].tolist()], dtype=object)
            for col in dataset.unit_table.columns
        }

        payload: dict[str, Any] = {
            "session_id": session,
            "subject_id": options.session_meta.subject_id,
            "brain_region": options.session_meta.brain_region,
            "sample_rate": float(dataset.sample_rate),
            "duration_sec": float(dataset.duration_sec),
            "unit_ids": np.asarray(dataset.unit_ids, dtype=np.int32),
            "spike_times_sec": times_cell if n_u > 0 else np.empty((1, 0), dtype=object),
            "amplitudes": amps_cell if n_u > 0 else np.empty((1, 0), dtype=object),
            "waveform_mean": wf_mean_cell if n_u > 0 else np.empty((1, 0), dtype=object),
            "acg": acg_cell if n_u > 0 else np.empty((1, 0), dtype=object),
            "acg_bins_ms": dataset.acg_bins_ms if dataset.acg_bins_ms is not None else np.empty(0),
            "isi_hist": isi_cell if n_u > 0 else np.empty((1, 0), dtype=object),
            "isi_bins_ms": dataset.isi_bins_ms if dataset.isi_bins_ms is not None else np.empty(0),
            "unit_table": unit_meta,
            "probe": {
                "channel_map": dataset.channel_map,
                "channel_positions": dataset.channel_positions,
                "channel_shanks": dataset.channel_shanks,
                "channel_groups": dataset.channel_groups,
            },
        }
        if include_sampled and n_u > 0:
            payload["sampled_waveforms"] = sampled_wf_cell

        savemat(str(mat_path), payload, do_compression=True)
        return ExportArtifact(
            exporter_id=self.id,
            display_name=self.display_name,
            paths=[str(mat_path)],
            message=f"Saved MATLAB struct ({n_u} units){msg_note}.",
        )


class CellExplorerExporter(BaseExporter):
    id = "cellexplorer"
    display_name = "Buzsaki CellExplorer (.spikes.cellinfo.mat)"
    category = "MATLAB Ecosystem"
    official_library = "scipy.io.savemat"
    description = "Buzsaki Lab CellExplorer `spikes.cellinfo.mat` container format."
    required_modules = ("scipy",)

    def export(
        self,
        dataset: CuratedDataset,
        out_dir: Path,
        options: ExportOptions,
    ) -> ExportArtifact:
        from scipy.io import savemat

        out_dir.mkdir(parents=True, exist_ok=True)
        session = options.session_meta.session_id or "session"
        mat_path = out_dir / f"{session}.spikes.cellinfo.mat"

        n_u = len(dataset.unit_ids)
        times_cell = np.empty((1, max(n_u, 1)), dtype=object)
        ts_cell = np.empty((1, max(n_u, 1)), dtype=object)
        filt_wf_cell = np.empty((1, max(n_u, 1)), dtype=object)
        filt_wf_all_cell = np.empty((1, max(n_u, 1)), dtype=object)

        max_ch_0 = np.zeros(n_u, dtype=np.int32)
        max_ch_1 = np.zeros(n_u, dtype=np.int32)
        shank_id_1 = np.ones(n_u, dtype=np.int32)
        peak_volt = np.zeros(n_u, dtype=np.float32)
        totals = np.zeros(n_u, dtype=np.int64)

        for i, uid in enumerate(dataset.unit_ids):
            idx = dataset.unit_spike_indices.get(uid, np.empty(0, dtype=np.int64))
            order = np.argsort(dataset.spike_times_sec[idx])
            idx_sorted = idx[order]
            times_cell[0, i] = dataset.spike_times_sec[idx_sorted].astype(np.float64)
            ts_cell[0, i] = dataset.spike_samples[idx_sorted].astype(np.int64)
            totals[i] = len(idx_sorted)

            if uid in dataset.waveform_mean:
                wf = dataset.waveform_mean[uid]  # (T, C)
                ptps = np.ptp(wf, axis=0)
                best_local = int(np.argmax(ptps))
                wf_ch = dataset.waveform_channels.get(uid, dataset.channel_map)
                best_ch = int(wf_ch[best_local]) if best_local < len(wf_ch) else best_local
                max_ch_0[i] = best_ch
                max_ch_1[i] = best_ch + 1
                if best_ch < len(dataset.channel_shanks):
                    shank_id_1[i] = int(dataset.channel_shanks[best_ch]) + 1
                peak_volt[i] = float(ptps[best_local])
                filt_wf_cell[0, i] = wf[:, best_local].astype(np.float32)
                filt_wf_all_cell[0, i] = wf.T.astype(np.float32)  # (C, T) CellExplorer convention
            else:
                filt_wf_cell[0, i] = np.empty(0, dtype=np.float32)
                filt_wf_all_cell[0, i] = np.empty((0, 0), dtype=np.float32)

        groups = np.array([str(g) for g in dataset.unit_table["group"].tolist()], dtype=object)
        if "cell_type" in dataset.unit_table.columns:
            putative = np.array([_sanitize_mat_value(v) for v in dataset.unit_table["cell_type"].tolist()], dtype=object)
        else:
            putative = np.array(["Unknown"] * n_u, dtype=object)

        spikes_struct: dict[str, Any] = {
            "sessionName": session,
            "sr": float(dataset.sample_rate),
            "numcells": int(n_u),
            "UID": np.arange(1, n_u + 1, dtype=np.int32),
            "cluID": np.asarray(dataset.unit_ids, dtype=np.int32),
            "shankID": shank_id_1,
            "maxWaveformCh": max_ch_0,
            "maxWaveformCh1": max_ch_1,
            "peakVoltage": peak_volt,
            "total": totals,
            "region": np.array([options.session_meta.brain_region] * n_u, dtype=object),
            "putativeCellType": putative,
            "groups": groups,
            "times": times_cell if n_u > 0 else np.empty((1, 0), dtype=object),
            "ts": ts_cell if n_u > 0 else np.empty((1, 0), dtype=object),
            "filtWaveform": filt_wf_cell if n_u > 0 else np.empty((1, 0), dtype=object),
            "filtWaveform_all": filt_wf_all_cell if n_u > 0 else np.empty((1, 0), dtype=object),
        }

        savemat(str(mat_path), {"spikes": spikes_struct}, do_compression=True)
        return ExportArtifact(
            exporter_id=self.id,
            display_name=self.display_name,
            paths=[str(mat_path)],
            message=f"Saved CellExplorer spikes.cellinfo.mat ({n_u} cells).",
        )
