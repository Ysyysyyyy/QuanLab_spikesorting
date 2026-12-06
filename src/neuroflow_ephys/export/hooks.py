"""Extension protocols & live delegation to pluggable Phy exporters (`plugins/invivo_exporters`)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Protocol

from ..core.manifest import RunManifest


class DownstreamExporter(Protocol):
    """Protocol implemented by downstream exporters (NWB, Pynapple, BCI feature tensors)."""

    def export(self, manifest: RunManifest, output_path: Path) -> Path: ...


def _ensure_exporters_on_path() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    for cand in (repo_root / "plugins", Path.home() / ".phy"):
        if (cand / "invivo_exporters" / "__init__.py").is_file():
            cs = str(cand)
            if cs not in sys.path:
                sys.path.insert(0, cs)
            return


def export_phy_curated(
    phy_dir: str | Path,
    formats: list[str],
    output_dir: str | Path | None = None,
    **option_overrides: Any,
) -> dict[str, Any]:
    """Run pluggable `invivo_exporters` headlessly on a Phy directory."""
    _ensure_exporters_on_path()
    from invivo_exporters import ExportOptions, build_default_registry, load_from_phy_dir, run_export

    opts = ExportOptions(
        formats=formats,
        output_dir=str(output_dir) if output_dir else None,
        **option_overrides,
    )
    dataset = load_from_phy_dir(phy_dir, opts)
    return run_export(dataset, opts, registry=build_default_registry())


def export_nwb_placeholder(manifest: RunManifest, output_path: Path) -> Path:
    """Delegate NWB export for a `RunManifest` when `phy_rel_path` is present."""
    if not manifest.phy_rel_path:
        raise ValueError(f"RunManifest '{manifest.run_id}' has no phy_rel_path to export.")
    raise NotImplementedError(
        "Use `export_phy_curated(phy_dir, formats=['nwb'], output_dir=...)` or `nf-ephys export`."
    )
