"""Official IBL ALF / ONE exporter via non-destructive `phylib.io.alf.EphysAlfCreator`."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

from .base import BaseExporter, CuratedDataset, ExportArtifact, ExportOptions


def _write_canonical_alf_subset(dataset: CuratedDataset, alf_dir: Path) -> None:
    """Fallback canonical ALF writer when templates are sparse or units were subset-filtered."""
    alf_dir.mkdir(parents=True, exist_ok=True)
    keep_mask = np.isin(dataset.spike_clusters, dataset.unit_ids)
    np.save(alf_dir / "spikes.times.npy", dataset.spike_times_sec[keep_mask].astype(np.float64))
    np.save(alf_dir / "spikes.samples.npy", dataset.spike_samples[keep_mask].astype(np.int64))
    np.save(alf_dir / "spikes.clusters.npy", dataset.spike_clusters[keep_mask].astype(np.int32))
    np.save(alf_dir / "spikes.templates.npy", dataset.spike_templates[keep_mask].astype(np.int32))
    np.save(alf_dir / "spikes.amps.npy", dataset.amplitudes[keep_mask].astype(np.float32))

    np.save(alf_dir / "channels.localCoordinates.npy", dataset.channel_positions.astype(np.float32))
    np.save(alf_dir / "channels.rawInd.npy", dataset.channel_map.astype(np.int32))
    np.save(alf_dir / "channels.shanks.npy", dataset.channel_shanks.astype(np.int32))

    dataset.unit_table.to_csv(alf_dir / "clusters.metrics.tsv", sep="\t", index=False)
    if dataset.waveform_mean:
        wfs = np.stack([dataset.waveform_mean[u] for u in dataset.unit_ids if u in dataset.waveform_mean], axis=0)
        np.save(alf_dir / "clusters.waveforms.npy", wfs.astype(np.float32))
        if dataset.unit_ids and dataset.unit_ids[0] in dataset.waveform_channels:
            chs = np.stack([dataset.waveform_channels[u] for u in dataset.unit_ids if u in dataset.waveform_channels], axis=0)
            np.save(alf_dir / "clusters.waveformsChannels.npy", chs.astype(np.int32))

    params_src = dataset.phy_dir / "params.py"
    if params_src.is_file():
        shutil.copy2(params_src, alf_dir / "params.py")


class IblAlfExporter(BaseExporter):
    id = "ibl_alf"
    display_name = "IBL ALF / ONE Directory"
    category = "Standard Archive"
    official_library = "phylib.io.alf.EphysAlfCreator"
    description = "International Brain Laboratory ALF dataset (non-destructive; preserves source temp_wh.dat)."
    required_modules = ("phylib",)

    def export(
        self,
        dataset: CuratedDataset,
        out_dir: Path,
        options: ExportOptions,
    ) -> ExportArtifact:
        from phylib.io.alf import EphysAlfCreator
        from phylib.io.model import load_model

        class _NonDestructiveAlfCreator(EphysAlfCreator):
            def rm_files(self):
                # Never delete files (e.g. temp_wh.dat) inside the source Phy directory
                return None

        alf_dir = out_dir / "ibl_alf"
        if alf_dir.exists():
            shutil.rmtree(alf_dir)

        model = None
        backend = "EphysAlfCreator"
        try:
            model = load_model(str(dataset.phy_dir / "params.py"))
            is_sparse = bool(
                getattr(getattr(model, "sparse_templates", None), "cols", None) is not None
                or (dataset.phy_dir / "template_ind.npy").is_file()
            )
            all_clusters = set(int(c) for c in np.unique(dataset.spike_clusters))
            is_subset = set(dataset.unit_ids) != all_clusters
            if is_sparse or is_subset:
                backend = "canonical_alf_subset_fallback"
                _write_canonical_alf_subset(dataset, alf_dir)
            else:
                try:
                    creator = _NonDestructiveAlfCreator(model)
                    creator.convert(alf_dir, force=True)
                except (NotImplementedError, ValueError):
                    backend = "canonical_alf_subset_fallback"
                    if alf_dir.exists():
                        shutil.rmtree(alf_dir)
                    _write_canonical_alf_subset(dataset, alf_dir)
        finally:
            if model is not None and hasattr(model, "close"):
                model.close()

        files = [str(p) for p in sorted(alf_dir.rglob("*")) if p.is_file()]
        return ExportArtifact(
            exporter_id=self.id,
            display_name=self.display_name,
            paths=files,
            message=f"Exported IBL ALF ({len(files)} files via {backend}).",
            extra={"alf_backend": backend, "alf_dir": str(alf_dir)},
        )
