"""Phy 2.1 export, verification, and downstream NWB/Pynapple extension hooks."""

from .hooks import DownstreamExporter, export_nwb_placeholder

__all__ = [
    "DownstreamExporter",
    "export_nwb_placeholder",
    "export_to_phy_bundle",
    "verify_phy_export",
]


def __getattr__(name: str):
    if name in ("export_to_phy_bundle", "verify_phy_export"):
        from .phy import export_to_phy_bundle, verify_phy_export

        return export_to_phy_bundle if name == "export_to_phy_bundle" else verify_phy_export
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
