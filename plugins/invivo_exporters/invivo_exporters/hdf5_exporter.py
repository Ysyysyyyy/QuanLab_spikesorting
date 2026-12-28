"""Hierarchical HDF5 exporter using `h5py` (no 2 GB limit; gzip compressed)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .base import BaseExporter, CuratedDataset, ExportArtifact, ExportOptions


class HDF5Exporter(BaseExporter):
    id = "hdf5"
    display_name = "Hierarchical HDF5 (.h5)"
    category = "Standard Archive"
    official_library = "h5py"
    description = "Self-describing gzip-compressed HDF5 archive (spikes, waveforms, ACG/ISI, Clusterless, behavior)."
    required_modules = ("h5py",)

    def export(
        self,
        dataset: CuratedDataset,
        out_dir: Path,
        options: ExportOptions,
    ) -> ExportArtifact:
        import h5py

        out_dir.mkdir(parents=True, exist_ok=True)
        session = options.session_meta.session_id or "session"
        h5_path = out_dir / f"{session}_curated.h5"

        keep_mask = np.isin(dataset.spike_clusters, dataset.unit_ids)
        with h5py.File(h5_path, "w") as f:
            meta_grp = f.create_group("metadata")
            meta_grp.attrs["subject_id"] = options.session_meta.subject_id
            meta_grp.attrs["session_id"] = session
            meta_grp.attrs["lab_name"] = options.session_meta.lab_name
            meta_grp.attrs["brain_region"] = options.session_meta.brain_region
            meta_grp.attrs["sample_rate_hz"] = float(dataset.sample_rate)
            meta_grp.attrs["duration_sec"] = float(dataset.duration_sec)
            meta_grp.attrs["is_zero_whitened"] = bool(dataset.is_zero_whitened)
            if dataset.source_manifest:
                meta_grp.attrs["source_manifest_json"] = json.dumps(dataset.source_manifest, ensure_ascii=False)

            probe_grp = f.create_group("probe")
            probe_grp.create_dataset("channel_map", data=dataset.channel_map)
            probe_grp.create_dataset("channel_positions", data=dataset.channel_positions)
            probe_grp.create_dataset("channel_shanks", data=dataset.channel_shanks)
            probe_grp.create_dataset("channel_groups", data=dataset.channel_groups)

            sp_grp = f.create_group("spikes")
            sp_grp.create_dataset("times_sec", data=dataset.spike_times_sec[keep_mask], compression="gzip")
            sp_grp.create_dataset("samples", data=dataset.spike_samples[keep_mask], compression="gzip")
            sp_grp.create_dataset("clusters", data=dataset.spike_clusters[keep_mask], compression="gzip")
            sp_grp.create_dataset("amplitudes", data=dataset.amplitudes[keep_mask], compression="gzip")

            units_grp = f.create_group("units")
            units_grp.attrs["unit_ids"] = np.asarray(dataset.unit_ids, dtype=np.int32)
            units_grp.attrs["unit_table_json"] = dataset.unit_table.to_json(orient="records")

            if dataset.waveform_mean:
                wf_grp = f.create_group("waveforms")
                for uid, wf in dataset.waveform_mean.items():
                    ugrp = wf_grp.create_group(f"unit_{uid}")
                    ugrp.create_dataset("mean_uV", data=wf, compression="gzip")
                    if uid in dataset.waveform_sd:
                        ugrp.create_dataset("sd_uV", data=dataset.waveform_sd[uid], compression="gzip")

            if dataset.acg:
                acg_grp = f.create_group("acg_isi")
                if dataset.acg_bins_ms is not None:
                    acg_grp.create_dataset("acg_bins_ms", data=dataset.acg_bins_ms)
                if dataset.isi_bins_ms is not None:
                    acg_grp.create_dataset("isi_bins_ms", data=dataset.isi_bins_ms)
                for uid, arr in dataset.acg.items():
                    ugrp = acg_grp.create_group(f"unit_{uid}")
                    ugrp.create_dataset("acg", data=arr)
                    if uid in dataset.isi_hist:
                        ugrp.create_dataset("isi", data=dataset.isi_hist[uid])

            if dataset.sampled_waveforms:
                sw_grp = f.create_group("sampled_waveforms")
                for uid, sw in dataset.sampled_waveforms.items():
                    ugrp = sw_grp.create_group(f"unit_{uid}")
                    ugrp.create_dataset("waveforms_uV", data=sw, compression="gzip")
                    ugrp.create_dataset("times_sec", data=dataset.sampled_spike_times[uid], compression="gzip")

            if dataset.pc_features_sampled:
                pc_grp = f.create_group("pc_features")
                for uid, pc in dataset.pc_features_sampled.items():
                    pc_grp.create_dataset(f"unit_{uid}", data=pc, compression="gzip")

            if dataset.clusterless_marks:
                cl_grp = f.create_group("clusterless")
                for sh, payload in dataset.clusterless_marks.items():
                    sgrp = cl_grp.create_group(f"shank_{sh}")
                    sgrp.attrs["source"] = str(payload["source"])
                    sgrp.create_dataset("channel_ids", data=payload["channel_ids"])
                    sgrp.create_dataset("times_sec", data=payload["times_sec"], compression="gzip")
                    sgrp.create_dataset("cluster_ids", data=payload["cluster_ids"], compression="gzip")
                    sgrp.create_dataset("marks_uV", data=payload["marks_uV"], compression="gzip")

            if dataset.behavior_data:
                beh_grp = f.create_group("behavior")
                if "dlc" in dataset.behavior_data:
                    dlc = dataset.behavior_data["dlc"]
                    pose_grp = beh_grp.create_group("pose")
                    pose_grp.attrs["fps_hz"] = float(dlc["fps_hz"])
                    pose_grp.create_dataset("timestamps_sec", data=dlc["timestamps_sec"], compression="gzip")
                    for bp, arr in dlc["coords"].items():
                        pose_grp.create_dataset(str(bp), data=arr, compression="gzip")
                if "trials" in dataset.behavior_data:
                    tr_grp = beh_grp.create_group("trials")
                    tr_grp.attrs["trials_json"] = dataset.behavior_data["trials"].to_json(orient="records")
                if "ttl" in dataset.behavior_data:
                    ttl_grp = beh_grp.create_group("ttl")
                    ttl_grp.attrs["ttl_json"] = dataset.behavior_data["ttl"].to_json(orient="records")

        return ExportArtifact(
            exporter_id=self.id,
            display_name=self.display_name,
            paths=[str(h5_path)],
            message=f"Saved HDF5 archive ({len(dataset.unit_ids)} units).",
        )
