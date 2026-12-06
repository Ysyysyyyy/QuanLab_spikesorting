"""Orchestrator running selected pluggable exporters, hashing outputs, and syncing SQLModel catalog."""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from .alf_exporter import IblAlfExporter
from .base import CuratedDataset, ExportArtifact, ExportOptions, ExporterRegistry
from .clusterless_exporter import ClusterlessMarkExporter
from .hdf5_exporter import HDF5Exporter
from .matlab_exporter import CellExplorerExporter, MatlabStructExporter
from .neo_exporter import NeoExporter
from .nwb_exporter import NWBExporter
from .pynapple_exporter import PynappleExporter
from .spikeinterface_exporter import SpikeInterfaceExporter
from .tabular_exporter import TabularExporter
from .xarray_exporter import XarrayNetCDFExporter

logger = logging.getLogger("phy.plugins.invivo_export.runner")


def build_default_registry(extra_custom_dirs: list[Path] | None = None) -> ExporterRegistry:
    """Create a registry populated with all 11 official built-in exporters + custom plugins."""
    registry = ExporterRegistry()
    for cls in (
        NWBExporter,
        PynappleExporter,
        IblAlfExporter,
        MatlabStructExporter,
        CellExplorerExporter,
        HDF5Exporter,
        TabularExporter,
        XarrayNetCDFExporter,
        SpikeInterfaceExporter,
        NeoExporter,
        ClusterlessMarkExporter,
    ):
        registry.register(cls())

    candidate_dirs = [
        Path(__file__).resolve().parent / "custom",
        Path.home() / ".phy" / "invivo_exporters" / "custom",
    ]
    if extra_custom_dirs:
        candidate_dirs.extend(extra_custom_dirs)
    seen: set[Path] = set()
    for d in candidate_dirs:
        rd = d.resolve() if d.exists() else d
        if rd not in seen:
            seen.add(rd)
            registry.discover_custom_dir(d)
    return registry


def resolve_export_dir(phy_dir: Path, options: ExportOptions) -> Path:
    """Resolve output directory (`<phy_dir>/../exports/<timestamp>/` or `latest/` or explicit)."""
    if options.output_dir:
        return Path(options.output_dir).resolve()
    base = phy_dir.resolve().parent / "exports"
    sub = "latest" if options.use_latest_dir else datetime.now().strftime("%Y%m%d_%H%M%S")
    return base / sub


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _try_sync_catalog(phy_dir: Path, options: ExportOptions) -> str | None:
    """Optionally sync Phy curation back to SQLModel `catalog.sqlite` if `neuroflow_ephys` is available."""
    if not options.sync_catalog:
        return None
    manifest_path = phy_dir.parent / "run_manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        run_id = manifest_data.get("run_id")
        if not run_id:
            return None
        from neuroflow_ephys.catalog.store import CatalogStore
        from neuroflow_ephys.core.paths import PathResolver

        resolver = PathResolver.from_env(cwd=phy_dir.parent)
        if resolver.catalog_db is None or not resolver.catalog_db.is_file():
            return None
        store = CatalogStore(resolver.catalog_db)
        cur = store.sync_phy_curation(
            run_id=str(run_id),
            phy_dir=phy_dir,
            resolver=resolver,
            curator=options.curator,
            notes="Synced via InVivoCustomExportPlugin",
        )
        return f"Synced catalog {resolver.catalog_db.name} curation v{cur.version} for {run_id}"
    except Exception as exc:
        logger.debug(f"Optional catalog sync skipped: {exc}")
        return None


def run_export(
    dataset: CuratedDataset,
    options: ExportOptions,
    registry: ExporterRegistry | None = None,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Execute each selected exporter safely, compute SHA-256 checksums, and write `export_manifest.json`."""
    reg = registry or build_default_registry()
    out_dir = resolve_export_dir(dataset.phy_dir, options)
    out_dir.mkdir(parents=True, exist_ok=True)

    fmt_ids = list(options.formats)
    n_total = max(len(fmt_ids), 1)
    artifacts: list[dict[str, Any]] = []

    for idx, fmt_id in enumerate(fmt_ids):
        if progress_cb:
            progress_cb(idx, n_total, f"Exporting {fmt_id}...")
        try:
            exp = reg.get(fmt_id)
            avail, reason = exp.is_available()
            if not avail:
                art = ExportArtifact(
                    exporter_id=fmt_id,
                    display_name=exp.display_name,
                    status="skipped",
                    message=reason,
                )
            else:
                art = exp.export(dataset, out_dir, options)
        except Exception as exc:
            logger.exception(f"Exporter '{fmt_id}' failed: {exc}")
            art = ExportArtifact(
                exporter_id=fmt_id,
                display_name=fmt_id,
                status="error",
                message=f"{type(exc).__name__}: {exc}",
            )

        file_hashes: dict[str, str] = {}
        for p_str in art.paths:
            p = Path(p_str)
            if p.is_file():
                try:
                    rel = str(p.relative_to(out_dir)).replace("\\", "/")
                except ValueError:
                    rel = str(p)
                file_hashes[rel] = _sha256_file(p)

        artifacts.append({
            "exporter_id": art.exporter_id,
            "display_name": art.display_name,
            "status": art.status,
            "message": art.message,
            "paths": art.paths,
            "sha256": file_hashes,
            "extra": art.extra,
        })

    catalog_msg = _try_sync_catalog(dataset.phy_dir, options)

    manifest = {
        "schema_version": "1.0",
        "timestamp": datetime.now().isoformat(),
        "phy_dir": str(dataset.phy_dir),
        "output_dir": str(out_dir),
        "session_id": options.session_meta.session_id,
        "subject_id": options.session_meta.subject_id,
        "brain_region": options.session_meta.brain_region,
        "groups": list(options.groups),
        "n_units": len(dataset.unit_ids),
        "unit_ids": dataset.unit_ids,
        "sample_rate_hz": dataset.sample_rate,
        "duration_sec": dataset.duration_sec,
        "is_zero_whitened": dataset.is_zero_whitened,
        "catalog_sync": catalog_msg,
        "artifacts": artifacts,
    }
    manifest_path = out_dir / "export_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    if progress_cb:
        progress_cb(n_total, n_total, f"Done -> {out_dir}")
    return manifest
