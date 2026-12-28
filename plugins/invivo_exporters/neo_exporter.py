"""Official NeuralEnsemble Neo exporter (`NeoMatlabIO` and optional `NixIO`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .base import BaseExporter, CuratedDataset, ExportArtifact, ExportOptions


class NeoExporter(BaseExporter):
    id = "neo"
    display_name = "Neo (NeoMatlabIO / optional NIX)"
    category = "Standard Archive"
    official_library = "neo"
    description = "NeuralEnsemble Neo Block/Segment/SpikeTrain export (.mat via NeoMatlabIO, plus .nix if nixio installed)."
    required_modules = ("neo",)

    def export(
        self,
        dataset: CuratedDataset,
        out_dir: Path,
        options: ExportOptions,
    ) -> ExportArtifact:
        import neo
        import quantities as pq

        neo_dir = out_dir / "neo"
        neo_dir.mkdir(parents=True, exist_ok=True)
        session = options.session_meta.session_id or "session"

        t_stop = max(float(dataset.duration_sec), 1e-3)
        if len(dataset.unit_ids) > 0 and len(dataset.spike_times_sec) > 0:
            t_stop = max(t_stop, float(np.max(dataset.spike_times_sec)) + 1e-3)

        block = neo.Block(name=session)
        seg = neo.Segment(name="curated_segment")
        block.segments.append(seg)

        grp_map = dict(zip(dataset.unit_table["cluster_id"].astype(int), dataset.unit_table["group"].astype(str)))
        for uid in dataset.unit_ids:
            idx = dataset.unit_spike_indices.get(uid, np.empty(0, dtype=np.int64))
            t_u = np.sort(dataset.spike_times_sec[idx]).astype(np.float64)
            st = neo.SpikeTrain(
                times=t_u * pq.s,
                t_start=0.0 * pq.s,
                t_stop=t_stop * pq.s,
                name=f"unit_{uid}",
                cluster_id=int(uid),
                group=grp_map.get(uid, "unsorted"),
            )
            seg.spiketrains.append(st)

        paths: list[str] = []
        neo_mat = neo_dir / f"{session}_neo.mat"
        writer = neo.io.NeoMatlabIO(filename=str(neo_mat))
        writer.write_block(block)
        paths.append(str(neo_mat))

        nix_note = ""
        try:
            import nixio  # noqa: F401

            neo_nix = neo_dir / f"{session}_neo.nix"
            nix_writer = neo.io.NixIO(filename=str(neo_nix), mode="ow")
            nix_writer.write_block(block)
            nix_writer.close()
            paths.append(str(neo_nix))
            nix_note = " + NIX"
        except ImportError:
            nix_note = " (nixio not installed; skipped .nix)"

        return ExportArtifact(
            exporter_id=self.id,
            display_name=self.display_name,
            paths=paths,
            message=f"Saved NeoMatlabIO{nix_note} ({len(dataset.unit_ids)} SpikeTrains).",
        )
