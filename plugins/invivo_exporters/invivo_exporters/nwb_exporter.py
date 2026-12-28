"""Official NWB 2.x exporter using `pynwb` (units, waveforms, Clusterless marks, DLC & trials)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

from .base import BaseExporter, CuratedDataset, ExportArtifact, ExportOptions


def _parse_start_time(ts_str: str | None) -> datetime:
    if ts_str:
        try:
            dt = datetime.fromisoformat(str(ts_str).replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt
        except ValueError:
            pass
    return datetime.now(timezone.utc)


class NWBExporter(BaseExporter):
    id = "nwb"
    display_name = "NWB 2.x (.nwb)"
    category = "Standard Archive"
    official_library = "pynwb"
    description = "Neurodata Without Borders 2.x (units, electrodes, waveforms, optional Clusterless/DLC/trials)."
    required_modules = ("pynwb",)

    def export(
        self,
        dataset: CuratedDataset,
        out_dir: Path,
        options: ExportOptions,
    ) -> ExportArtifact:
        from pynwb import NWBHDF5IO, NWBFile
        from pynwb.behavior import Position, SpatialSeries
        from pynwb.file import Subject
        from pynwb.misc import DynamicTable

        meta = options.session_meta
        nwbfile = NWBFile(
            session_description=meta.session_description or "In-vivo ephys curated export",
            identifier=f"{meta.subject_id}_{meta.session_id}_{uuid4().hex[:8]}",
            session_start_time=_parse_start_time(meta.session_start_time),
            experimenter=[meta.experimenter] if meta.experimenter else None,
            lab=meta.lab_name or None,
            institution=meta.institution or None,
            subject=Subject(
                subject_id=meta.subject_id or "unknown_subject",
                species=meta.species or "Mus musculus",
            ),
        )

        device = nwbfile.create_device(
            name="ephys_probe",
            description=f"In-vivo probe ({dataset.n_channels} channels, zero_whitened={dataset.is_zero_whitened})",
        )
        shank_groups: dict[int, Any] = {}
        for sh in sorted(set(int(x) for x in dataset.channel_shanks)):
            shank_groups[sh] = nwbfile.create_electrode_group(
                name=f"shank_{sh}",
                description=f"Electrode shank/tetrode group {sh}",
                location=meta.brain_region or "unknown",
                device=device,
            )

        nwbfile.add_electrode_column(name="shank_id", description="Physical shank or tetrode bundle ID")
        for idx in range(dataset.n_channels):
            pos = dataset.channel_positions[idx] if idx < len(dataset.channel_positions) else np.zeros(2)
            x_um = float(pos[0]) if len(pos) >= 1 else 0.0
            y_um = float(pos[1]) if len(pos) >= 2 else 0.0
            z_um = float(pos[2]) if len(pos) >= 3 else 0.0
            sh = int(dataset.channel_shanks[idx]) if idx < len(dataset.channel_shanks) else 0
            nwbfile.add_electrode(
                x=x_um,
                y=y_um,
                z=z_um,
                imp=np.nan,
                location=meta.brain_region or "unknown",
                filtering="300-6000 Hz",
                group=shank_groups[sh],
                shank_id=sh,
                id=int(dataset.channel_map[idx]),
            )

        # Register optional scalar unit columns on NWB units table
        skip_cols = {"cluster_id"}
        extra_cols = [c for c in dataset.unit_table.columns if c not in skip_cols]
        for col in extra_cols:
            nwbfile.add_unit_column(name=str(col), description=f"Curated unit metadata column '{col}'")

        # Determine uniform waveform shape if present
        wf_shape: tuple[int, int] | None = None
        if dataset.waveform_mean:
            first_wf = next(iter(dataset.waveform_mean.values()))
            wf_shape = (int(first_wf.shape[0]), int(first_wf.shape[1]))

        for _, row in dataset.unit_table.iterrows():
            uid = int(row["cluster_id"])
            sp_idx = dataset.unit_spike_indices.get(uid, np.empty(0, dtype=np.int64))
            t_u = dataset.spike_times_sec[sp_idx]
            kwargs: dict[str, Any] = {"id": uid, "spike_times": t_u}
            if wf_shape is not None and uid in dataset.waveform_mean:
                wm = dataset.waveform_mean[uid]
                ws = dataset.waveform_sd.get(uid, np.zeros_like(wm))
                if wm.shape == wf_shape:
                    kwargs["waveform_mean"] = wm
                    kwargs["waveform_sd"] = ws
            for col in extra_cols:
                val = row[col]
                if isinstance(val, (np.floating, float)):
                    kwargs[col] = float(val)
                elif isinstance(val, (np.integer, int)):
                    kwargs[col] = int(val)
                elif isinstance(val, (np.bool_, bool)):
                    kwargs[col] = bool(val)
                else:
                    kwargs[col] = "" if val is None or (isinstance(val, float) and np.isnan(val)) else str(val)
            nwbfile.add_unit(**kwargs)

        # Optional Tetrode Clusterless Marks inside ecephys processing module
        if dataset.clusterless_marks:
            ecephys_mod = nwbfile.create_processing_module(
                name="ecephys",
                description="Curated electrophysiology auxiliary exports (Clusterless marks)",
            )
            for sh, payload in sorted(dataset.clusterless_marks.items()):
                tbl = DynamicTable(
                    name=f"clusterless_marks_shank_{sh}",
                    description=f"Tetrode Clusterless 4-ch peak marks (source={payload['source']})",
                )
                tbl.add_column(name="spike_time", description="Spike timestamp in seconds")
                tbl.add_column(name="cluster_id", description="Phy cluster ID at export time")
                marks = payload["marks_uV"]
                for ch_i, ch_id in enumerate(payload["channel_ids"]):
                    tbl.add_column(name=f"mark_ch_{int(ch_id)}_uV", description=f"Peak amplitude uV on ch {int(ch_id)}")
                for i in range(len(payload["times_sec"])):
                    row_d: dict[str, Any] = {
                        "spike_time": float(payload["times_sec"][i]),
                        "cluster_id": int(payload["cluster_ids"][i]),
                    }
                    for ch_i, ch_id in enumerate(payload["channel_ids"]):
                        row_d[f"mark_ch_{int(ch_id)}_uV"] = float(marks[i, ch_i])
                    tbl.add_row(**row_d)
                ecephys_mod.add(tbl)

        # Optional Behavior & Trials
        if "dlc" in dataset.behavior_data:
            dlc = dataset.behavior_data["dlc"]
            beh_mod = nwbfile.create_processing_module(
                name="behavior",
                description="External DeepLabCut pose tracking attached during Phy export",
            )
            pos_container = Position(name="DLC_Position")
            for bp in dlc["bodyparts"]:
                arr = dlc["coords"][bp]
                pos_container.create_spatial_series(
                    name=str(bp),
                    data=arr[:, :2],
                    reference_frame="arena_pixels",
                    timestamps=dlc["timestamps_sec"],
                    unit="pixels",
                    description=f"DLC 2D coordinates (x, y) for {bp} at {dlc['fps_hz']} Hz",
                )
            beh_mod.add(pos_container)

        if "trials" in dataset.behavior_data:
            trials_df = dataset.behavior_data["trials"]
            extra_tcols = [c for c in trials_df.columns if c not in ("start_time", "stop_time")]
            for c in extra_tcols:
                nwbfile.add_trial_column(name=str(c), description=f"Trial column '{c}'")
            for _, trow in trials_df.iterrows():
                st = float(trow.get("start_time", 0.0))
                et = float(trow.get("stop_time", st))
                tkw: dict[str, Any] = {"start_time": st, "stop_time": et}
                for c in extra_tcols:
                    v = trow[c]
                    if isinstance(v, (np.floating, float)):
                        tkw[c] = float(v)
                    elif isinstance(v, (np.integer, int)):
                        tkw[c] = int(v)
                    else:
                        tkw[c] = str(v)
                nwbfile.add_trial(**tkw)

        if "ttl" in dataset.behavior_data:
            ttl_df = dataset.behavior_data["ttl"]
            ttl_tbl = DynamicTable(name="ttl_events", description="External TTL / task events")
            for c in ttl_df.columns:
                ttl_tbl.add_column(name=str(c), description=f"TTL column '{c}'")
            for _, r in ttl_df.iterrows():
                ttl_tbl.add_row(**{str(c): r[c].item() if hasattr(r[c], "item") else r[c] for c in ttl_df.columns})
            nwbfile.add_acquisition(ttl_tbl)

        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{meta.session_id}_curated.nwb"
        with NWBHDF5IO(str(out_path), "w") as io:
            io.write(nwbfile)

        return ExportArtifact(
            exporter_id=self.id,
            display_name=self.display_name,
            paths=[str(out_path)],
            message=f"Wrote NWB 2.x with {len(dataset.unit_ids)} unit(s).",
        )
