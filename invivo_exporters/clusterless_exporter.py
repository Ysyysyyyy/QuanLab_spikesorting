"""Standalone Tetrode 4-ch Clusterless Mark archive (`.npz` + JSON, Deng et al. 2015)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .base import BaseExporter, CuratedDataset, ExportArtifact, ExportOptions
from .loader import extract_clusterless_marks


class ClusterlessMarkExporter(BaseExporter):
    id = "clusterless"
    display_name = "Clusterless 4-Ch Marks (.npz)"
    category = "Manifold & Decoding"
    official_library = "numpy + phylib"
    description = "Per-shank Tetrode 4-channel peak-amplitude Mark tensors for Marked Point Process decoding."
    required_modules = ("numpy",)

    def export(
        self,
        dataset: CuratedDataset,
        out_dir: Path,
        options: ExportOptions,
    ) -> ExportArtifact:
        cl_dir = out_dir / "clusterless"
        cl_dir.mkdir(parents=True, exist_ok=True)
        session = options.session_meta.session_id or "session"

        marks_dict = dataset.clusterless_marks
        if not marks_dict:
            # Compute on demand if user chose `clusterless` format directly
            keep_mask = np.isin(dataset.spike_clusters, dataset.unit_ids)
            marks_dict = extract_clusterless_marks(
                phy_dir=dataset.phy_dir,
                model=dataset.model,
                params={},
                spike_samples=dataset.spike_samples,
                spike_clusters=dataset.spike_clusters,
                sample_rate=dataset.sample_rate,
                channel_map=dataset.channel_map,
                channel_shanks=dataset.channel_shanks,
                keep_all_events=bool(options.clusterless_keep_all_events),
                selected_spike_mask=keep_mask,
            )

        npz_payload: dict[str, Any] = {}
        meta_summary: dict[str, Any] = {
            "session_id": session,
            "keep_all_events": bool(options.clusterless_keep_all_events),
            "sample_rate_hz": float(dataset.sample_rate),
            "shanks": {},
        }
        for sh, p in sorted(marks_dict.items()):
            npz_payload[f"shank_{sh}_times_sec"] = p["times_sec"]
            npz_payload[f"shank_{sh}_samples"] = p["samples"]
            npz_payload[f"shank_{sh}_cluster_ids"] = p["cluster_ids"]
            npz_payload[f"shank_{sh}_marks_uV"] = p["marks_uV"]
            npz_payload[f"shank_{sh}_channel_ids"] = p["channel_ids"]
            meta_summary["shanks"][str(sh)] = {
                "n_events": int(len(p["times_sec"])),
                "channel_ids": [int(c) for c in p["channel_ids"]],
                "source": str(p["source"]),
            }

        npz_path = cl_dir / f"{session}_clusterless_marks.npz"
        json_path = cl_dir / "clusterless_metadata.json"
        np.savez_compressed(npz_path, **npz_payload)
        json_path.write_text(json.dumps(meta_summary, indent=2, ensure_ascii=False), encoding="utf-8")

        return ExportArtifact(
            exporter_id=self.id,
            display_name=self.display_name,
            paths=[str(npz_path), str(json_path)],
            message=f"Saved Clusterless marks across {len(marks_dict)} shank(s).",
        )
