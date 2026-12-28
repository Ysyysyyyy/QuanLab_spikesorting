"""Standalone Desktop Workbench GUI for In-Vivo Electrophysiology Suite.

Base package import stays zero-heavy-dependency (no top-level PyQt5 or matplotlib)
so headless CLI and CI environments can import `invivo_gui.spec_loader` safely.
"""

from __future__ import annotations

__version__ = "1.0.0"

SPEC_LOADER_EXPORTS = (
    "ParamSpec",
    "ScriptSpec",
    "build_batch_jobs",
    "build_cli_args",
    "build_full_command",
    "discover_all_script_specs",
    "introspect_script_params",
    "resolve_scripts_root",
)
