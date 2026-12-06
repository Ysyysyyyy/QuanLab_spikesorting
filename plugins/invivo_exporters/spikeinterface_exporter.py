"""Curated SpikeInterface `NpzSortingExtractor` and optional `SortingAnalyzer` exporter."""

from __future__ import annotations

import contextlib
import shutil
from pathlib import Path

import numpy as np

from .base import BaseExporter, CuratedDataset, ExportArtifact, ExportOptions


@contextlib.contextmanager
def _local_numpy1_argsort_compat():
    if tuple(int(x) for x in np.__version__.split(".")[:2]) >= (2, 0):
        yield
        return
    orig_argsort = np.argsort

    def _argsort_compat(a, axis=-1, kind=None, order=None, *, stable=None):
        if stable is not None:
            kind = "stable" if stable else kind
        return orig_argsort(a, axis=axis, kind=kind, order=order)

    np.argsort = _argsort_compat
    try:
        yield
    finally:
        np.argsort = orig_argsort


class SpikeInterfaceExporter(BaseExporter):
    id = "spikeinterface"
    display_name = "SpikeInterface Curated Sorting (.npz)"
    category = "SpikeInterface Ecosystem"
    official_library = "spikeinterface"
    description = "Saves curated sorting via `NpzSortingExtractor` + optional `SortingAnalyzer`."
    required_modules = ("spikeinterface",)

    def export(
        self,
        dataset: CuratedDataset,
        out_dir: Path,
        options: ExportOptions,
    ) -> ExportArtifact:
        import spikeinterface.full as si
        from spikeinterface.core.npzsortingextractor import NpzSortingExtractor

        si_dir = out_dir / "spikeinterface"
        si_dir.mkdir(parents=True, exist_ok=True)
        paths: list[str] = []

        keep_mask = np.isin(dataset.spike_clusters, dataset.unit_ids)
        samples_keep = dataset.spike_samples[keep_mask]
        labels_keep = dataset.spike_clusters[keep_mask]
        order = np.argsort(samples_keep)
        samples_sorted = samples_keep[order]
        labels_sorted = labels_keep[order]

        with _local_numpy1_argsort_compat():
            sorting = si.NumpySorting.from_samples_and_labels(
                [samples_sorted],
                [labels_sorted],
                sampling_frequency=float(dataset.sample_rate),
                unit_ids=np.asarray(dataset.unit_ids, dtype=np.int64),
            )
            for col in dataset.unit_table.columns:
                if col == "cluster_id":
                    continue
                sorting.set_property(str(col), dataset.unit_table[col].to_numpy())

            npz_path = si_dir / "curated_sorting.npz"
            NpzSortingExtractor.write_sorting(sorting, npz_path)
            paths.append(str(npz_path))

            if options.export_si_analyzer:
                an_dir = si_dir / "curated_analyzer"
                if an_dir.exists():
                    shutil.rmtree(an_dir)
                analyzer = si.create_sorting_analyzer(sorting=sorting, recording=None, format="binary_folder", folder=str(an_dir), overwrite=True)
                paths.extend(str(p) for p in sorted(an_dir.rglob("*")) if p.is_file())
                del analyzer

        return ExportArtifact(
            exporter_id=self.id,
            display_name=self.display_name,
            paths=paths,
            message=f"Saved SpikeInterface curated sorting ({len(dataset.unit_ids)} units).",
        )
