"""Binned firing-rate tensor `[time x unit]` exporter using `xarray` + `netCDF4`."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .base import BaseExporter, CuratedDataset, ExportArtifact, ExportOptions


class XarrayNetCDFExporter(BaseExporter):
    id = "xarray_netcdf"
    display_name = "Xarray / NetCDF Binned Rates (.nc)"
    category = "Manifold & Decoding"
    official_library = "xarray + netCDF4"
    description = "Exports `[time x unit]` spike_counts and firing_rate_hz tensor for UMAP, CEBRA & BCI."
    required_modules = ("xarray", "netCDF4")

    def export(
        self,
        dataset: CuratedDataset,
        out_dir: Path,
        options: ExportOptions,
    ) -> ExportArtifact:
        import xarray as xr

        out_dir.mkdir(parents=True, exist_ok=True)
        session = options.session_meta.session_id or "session"
        nc_path = out_dir / f"{session}_binned_rates.nc"

        bin_sec = max(float(options.bin_size_ms) / 1000.0, 1e-4)
        t_end = max(float(dataset.duration_sec), bin_sec)
        if len(dataset.unit_ids) > 0 and len(dataset.spike_times_sec) > 0:
            t_end = max(t_end, float(np.max(dataset.spike_times_sec)) + bin_sec)

        edges = np.arange(0.0, t_end + bin_sec, bin_sec, dtype=np.float64)
        if len(edges) < 2:
            edges = np.array([0.0, bin_sec], dtype=np.float64)
        centers = 0.5 * (edges[:-1] + edges[1:])
        n_bins = len(centers)
        n_units = len(dataset.unit_ids)

        counts = np.zeros((n_bins, n_units), dtype=np.float32)
        for j, uid in enumerate(dataset.unit_ids):
            idx = dataset.unit_spike_indices.get(uid, np.empty(0, dtype=np.int64))
            c, _ = np.histogram(dataset.spike_times_sec[idx], bins=edges)
            counts[:, j] = c.astype(np.float32)

        rates = counts / float(bin_sec)
        if float(options.smooth_sigma_ms) > 0.0 and n_bins > 1:
            sigma_bins = float(options.smooth_sigma_ms) / float(options.bin_size_ms)
            try:
                from scipy.ndimage import gaussian_filter1d

                rates = gaussian_filter1d(rates, sigma=sigma_bins, axis=0)
            except ImportError:
                pass

        ds_xr = xr.Dataset(
            data_vars={
                "spike_counts": (("time", "unit"), counts),
                "firing_rate_hz": (("time", "unit"), rates.astype(np.float32)),
            },
            coords={
                "time": centers,
                "unit": np.asarray(dataset.unit_ids, dtype=np.int32),
                "group": ("unit", [str(g) for g in dataset.unit_table["group"].tolist()]),
            },
            attrs={
                "session_id": session,
                "subject_id": options.session_meta.subject_id,
                "bin_size_ms": float(options.bin_size_ms),
                "smooth_sigma_ms": float(options.smooth_sigma_ms),
                "sample_rate_hz": float(dataset.sample_rate),
            },
        )
        ds_xr.to_netcdf(nc_path)

        return ExportArtifact(
            exporter_id=self.id,
            display_name=self.display_name,
            paths=[str(nc_path)],
            message=f"Saved NetCDF tensor shape=({n_bins}, {n_units}) at {options.bin_size_ms} ms.",
        )
