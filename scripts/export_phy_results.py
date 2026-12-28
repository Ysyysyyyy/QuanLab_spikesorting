"""Standalone headless CLI for exporting curated Phy results to official formats."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _locate_exporters() -> None:
    here = Path(__file__).resolve().parent
    repo = here.parent
    for cand in (repo / "plugins", here, Path.home() / ".phy"):
        if (cand / "invivo_exporters" / "__init__.py").is_file():
            cs = str(cand)
            if cs not in sys.path:
                sys.path.insert(0, cs)
            return
    raise RuntimeError("Could not locate `invivo_exporters` package.")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="export_phy_results",
        description="Export curated Phy results to NWB, Pynapple, IBL ALF, MATLAB, CellExplorer, HDF5, Parquet/Excel, NetCDF, SpikeInterface, Neo, or Clusterless Marks.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("phy_dir", nargs="?", default=None, help="Path to Phy export directory (or params.py).")
    p.add_argument("--formats", nargs="+", default=None, help="Exporter IDs (e.g. nwb pynapple ibl_alf tabular).")
    p.add_argument("--all", action="store_true", help="Run all available exporters.")
    p.add_argument("--list-formats", action="store_true", help="List all built-in + custom exporters and exit.")
    p.add_argument("--output-dir", type=str, default=None, help="Explicit output directory.")
    p.add_argument("--latest", action="store_true", help="Write into `<phy_dir>/../exports/latest/` instead of timestamped subfolder.")
    p.add_argument("--groups", nargs="+", default=["good", "mua"], help="Cluster groups to include.")
    p.add_argument("--clusters", nargs="+", type=int, default=None, help="Optional explicit cluster IDs to export.")
    p.add_argument("--include-sampled-waveforms", action="store_true", help="Include subsampled single-spike waveforms.")
    p.add_argument("--max-spikes-per-unit", type=int, default=500, help="Max sampled spikes per unit for single-spike waveforms/PC.")
    p.add_argument("--include-pc", action="store_true", help="Include subsampled PC features.")
    p.add_argument("--bin-ms", type=float, default=20.0, help="Bin width (ms) for Xarray/NetCDF firing rates.")
    p.add_argument("--smooth-ms", type=float, default=0.0, help="Gaussian smoothing sigma (ms) for Xarray/NetCDF.")
    p.add_argument("--clusterless", action="store_true", help="Extract Tetrode 4-ch Clusterless peak marks.")
    p.add_argument("--clusterless-filtered", action="store_true", help="Restrict Clusterless marks to selected unit groups only.")
    p.add_argument("--si-analyzer", action="store_true", help="Also write SpikeInterface SortingAnalyzer binary_folder.")
    p.add_argument("--dlc-csv", type=str, default=None, help="Optional DeepLabCut 30 Hz MultiIndex CSV.")
    p.add_argument("--dlc-fps", type=float, default=30.0, help="DLC video frame rate (Hz).")
    p.add_argument("--events-csv", type=str, default=None, help="Optional Trial Events CSV/TSV.")
    p.add_argument("--ttl-csv", type=str, default=None, help="Optional TTL Events CSV/TSV.")
    p.add_argument("--subject-id", type=str, default=None, help="Override Subject ID metadata.")
    p.add_argument("--session-id", type=str, default=None, help="Override Session ID metadata.")
    p.add_argument("--brain-region", type=str, default=None, help="Override Brain Region metadata.")
    p.add_argument("--preset", type=str, default=None, help="Optional preset JSON path.")
    p.add_argument("--no-sync-catalog", action="store_true", help="Skip optional SQLModel catalog sync.")
    return p


def main(argv: list[str] | None = None) -> int:
    _locate_exporters()
    from invivo_exporters import (
        BehaviorAttachments,
        ExportOptions,
        SessionMetadata,
        build_default_registry,
        load_from_phy_dir,
        load_preset,
        prefill_session_metadata,
        run_export,
    )

    parser = build_parser()
    args = parser.parse_args(argv)
    registry = build_default_registry()

    if args.list_formats:
        for exp in registry.list_exporters():
            avail, reason = exp.is_available()
            tag = "OK" if avail else f"MISSING ({reason})"
            print(f"  {exp.id:<16} | {exp.category:<24} | {exp.official_library:<28} | {tag}")
        return 0

    if not args.phy_dir:
        parser.error("phy_dir is required unless --list-formats is specified.")

    phy_path = Path(args.phy_dir).resolve()
    if phy_path.is_file():
        phy_path = phy_path.parent

    opts = load_preset(Path(args.preset)) if args.preset else ExportOptions()
    if args.all:
        opts.formats = [e.id for e in registry.list_exporters() if e.is_available()[0]]
    elif args.formats:
        opts.formats = list(args.formats)
    opts.output_dir = args.output_dir
    opts.use_latest_dir = bool(args.latest)
    opts.groups = tuple(args.groups)
    opts.selected_cluster_ids = args.clusters
    opts.include_sampled_waveforms = bool(args.include_sampled_waveforms)
    opts.max_spikes_per_unit = int(args.max_spikes_per_unit)
    opts.include_pc_features = bool(args.include_pc)
    opts.bin_size_ms = float(args.bin_ms)
    opts.smooth_sigma_ms = float(args.smooth_ms)
    opts.include_clusterless_marks = bool(args.clusterless) or ("clusterless" in opts.formats)
    opts.clusterless_keep_all_events = not bool(args.clusterless_filtered)
    opts.export_si_analyzer = bool(args.si_analyzer)
    opts.sync_catalog = not bool(args.no_sync_catalog)

    meta_auto, _ = prefill_session_metadata(phy_path)
    opts.session_meta = SessionMetadata(
        subject_id=args.subject_id or meta_auto.subject_id,
        session_id=args.session_id or meta_auto.session_id,
        lab_name=meta_auto.lab_name,
        experimenter=meta_auto.experimenter,
        brain_region=args.brain_region or meta_auto.brain_region,
        species=meta_auto.species,
        session_start_time=meta_auto.session_start_time,
    )
    opts.behavior = BehaviorAttachments(
        dlc_csv=args.dlc_csv,
        dlc_fps=float(args.dlc_fps),
        trial_events_csv=args.events_csv,
        ttl_events_csv=args.ttl_csv,
    )

    dataset = load_from_phy_dir(phy_path, opts)
    manifest = run_export(dataset, opts, registry=registry)
    print(json.dumps({
        "output_dir": manifest["output_dir"],
        "n_units": manifest["n_units"],
        "artifacts": [
            {"id": a["exporter_id"], "status": a["status"], "message": a["message"]}
            for a in manifest["artifacts"]
        ],
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
