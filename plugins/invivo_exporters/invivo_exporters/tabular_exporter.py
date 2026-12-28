"""Tabular exporter: CSV/TSV, Apache Parquet (`pyarrow`), and Excel QC workbook (`openpyxl`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .base import BaseExporter, CuratedDataset, ExportArtifact, ExportOptions


class TabularExporter(BaseExporter):
    id = "tabular"
    display_name = "Tabular (Parquet / CSV / TSV / Excel)"
    category = "Data Science & QC"
    official_library = "pandas + pyarrow + openpyxl"
    description = "Writes `units_summary`, `spikes`, `probe_channels`, and optional Excel QC workbook."
    required_modules = ("pandas",)

    def export(
        self,
        dataset: CuratedDataset,
        out_dir: Path,
        options: ExportOptions,
    ) -> ExportArtifact:
        tab_dir = out_dir / "tabular"
        tab_dir.mkdir(parents=True, exist_ok=True)
        paths: list[str] = []

        # 1. Units summary (CSV + TSV + Parquet)
        u_csv = tab_dir / "units_summary.csv"
        u_tsv = tab_dir / "units_summary.tsv"
        dataset.unit_table.to_csv(u_csv, index=False)
        dataset.unit_table.to_csv(u_tsv, sep="\t", index=False)
        paths.extend([str(u_csv), str(u_tsv)])

        # 2. Probe geometry table
        ch_df = pd.DataFrame({
            "channel_id": dataset.channel_map,
            "shank_id": dataset.channel_shanks,
            "group": dataset.channel_groups,
            "x_um": dataset.channel_positions[:, 0] if dataset.channel_positions.shape[1] >= 1 else 0.0,
            "y_um": dataset.channel_positions[:, 1] if dataset.channel_positions.shape[1] >= 2 else 0.0,
        })
        ch_csv = tab_dir / "probe_channels.csv"
        ch_df.to_csv(ch_csv, index=False)
        paths.append(str(ch_csv))

        # 3. Spike event table
        keep_mask = np.isin(dataset.spike_clusters, dataset.unit_ids)
        sp_df = pd.DataFrame({
            "spike_time_sec": dataset.spike_times_sec[keep_mask],
            "spike_sample": dataset.spike_samples[keep_mask],
            "cluster_id": dataset.spike_clusters[keep_mask],
            "amplitude": dataset.amplitudes[keep_mask],
        })

        has_pyarrow = False
        try:
            import pyarrow  # noqa: F401

            has_pyarrow = True
        except ImportError:
            has_pyarrow = False

        if has_pyarrow:
            u_pq = tab_dir / "units_summary.parquet"
            sp_pq = tab_dir / "spikes.parquet"
            dataset.unit_table.to_parquet(u_pq, index=False)
            sp_df.to_parquet(sp_pq, index=False)
            paths.extend([str(u_pq), str(sp_pq)])
        else:
            sp_csv = tab_dir / "spikes.csv"
            sp_df.to_csv(sp_csv, index=False)
            paths.append(str(sp_csv))

        # 4. Per-unit CSVs (only when unit count is moderate to avoid tens of thousands of tiny files)
        if len(dataset.unit_ids) <= 200:
            per_unit_dir = tab_dir / "spike_times_per_unit"
            per_unit_dir.mkdir(exist_ok=True)
            for uid in dataset.unit_ids:
                idx = dataset.unit_spike_indices.get(uid, np.empty(0, dtype=np.int64))
                t_u = np.sort(dataset.spike_times_sec[idx])
                p_u = per_unit_dir / f"unit_{uid}.csv"
                pd.DataFrame({"spike_time_sec": t_u}).to_csv(p_u, index=False)
                paths.append(str(p_u))

        # 5. Excel QC workbook if openpyxl is available
        try:
            import openpyxl  # noqa: F401

            xlsx_path = tab_dir / "qc_summary.xlsx"
            with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
                dataset.unit_table.to_excel(writer, sheet_name="units", index=False)
                ch_df.to_excel(writer, sheet_name="probe_channels", index=False)
            paths.append(str(xlsx_path))
        except ImportError:
            pass

        return ExportArtifact(
            exporter_id=self.id,
            display_name=self.display_name,
            paths=paths,
            message=f"Saved tabular exports ({len(dataset.unit_ids)} units, pyarrow={has_pyarrow}).",
        )
