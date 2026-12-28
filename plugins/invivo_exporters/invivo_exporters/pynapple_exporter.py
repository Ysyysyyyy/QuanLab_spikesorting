"""Official Pynapple `TsGroup` exporter (`.npz` + metadata TSV)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .base import BaseExporter, CuratedDataset, ExportArtifact, ExportOptions


class PynappleExporter(BaseExporter):
    id = "pynapple"
    display_name = "Pynapple TsGroup (.npz)"
    category = "Manifold & Decoding"
    official_library = "pynapple"
    description = "Exports curated units as an official `pynapple.TsGroup` (.npz) ready for manifold & decoding."
    required_modules = ("pynapple",)

    def export(
        self,
        dataset: CuratedDataset,
        out_dir: Path,
        options: ExportOptions,
    ) -> ExportArtifact:
        import pynapple as nap

        sub_dir = out_dir / "pynapple"
        sub_dir.mkdir(parents=True, exist_ok=True)
        session = options.session_meta.session_id or "session"

        ts_dict: dict[int, Any] = {}
        for uid in dataset.unit_ids:
            idx = dataset.unit_spike_indices.get(uid, np.empty(0, dtype=np.int64))
            t_u = np.sort(dataset.spike_times_sec[idx])
            ts_dict[int(uid)] = nap.Ts(t=t_u, time_units="s")

        t_end = max(float(dataset.duration_sec), 1e-3)
        if dataset.unit_ids and len(dataset.spike_times_sec) > 0:
            t_end = max(t_end, float(np.max(dataset.spike_times_sec)) + 1e-3)
        ep = nap.IntervalSet(start=0.0, end=t_end, time_units="s")

        tsg = nap.TsGroup(ts_dict, time_support=ep, time_units="s")
        meta_df = dataset.unit_table.copy().set_index("cluster_id")
        meta_df = meta_df.loc[dataset.unit_ids]
        for col in meta_df.columns:
            vals = meta_df[col].tolist()
            # Keep clean primitive types for pynapple metadata
            clean_vals = [
                "" if (v is None or (isinstance(v, float) and np.isnan(v))) else v
                for v in vals
            ]
            tsg.set_info(**{str(col): clean_vals})

        npz_path = sub_dir / f"{session}_tsgroup.npz"
        tsg.save(str(npz_path))
        tsv_path = sub_dir / f"{session}_unit_metadata.tsv"
        dataset.unit_table.to_csv(tsv_path, sep="\t", index=False)

        return ExportArtifact(
            exporter_id=self.id,
            display_name=self.display_name,
            paths=[str(npz_path), str(tsv_path)],
            message=f"Saved Pynapple TsGroup ({len(dataset.unit_ids)} units).",
        )
