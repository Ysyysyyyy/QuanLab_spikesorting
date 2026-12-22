"""Phy GUI Launcher for Windows Device Guard / Enterprise Policy Environments.

This script launches the Phy TemplateGUI directly through the official Python
interpreter, bypassing the pip-generated `phy.exe` wrapper that is often blocked
by Windows Defender Application Control (WDAC) or Device Guard policies.

It also incorporates automatic Traitlets 5.x compatibility patches, preventing
the common `TypeError: object of type 'LazyConfigValue' has no len()` crash in
`phy.utils.plugin.attach_plugins`.

Usage:
    python launch_phy.py "path/to/params.py"
    python launch_phy.py template-gui "path/to/params.py"
    python launch_phy.py "path/to/params.py" --n-spikes-waveforms 10000
"""
from __future__ import annotations

import os
import sys
from pathlib import Path


def ensure_phy_waveform_config(n_spikes_waveforms: int = 1000) -> None:
    """Ensure ~/.phy/phy_config.py configures high waveform cloud density and Traitlets 5.x compatibility."""
    try:
        phy_dir = Path.home() / ".phy"
        phy_dir.mkdir(parents=True, exist_ok=True)
        config_file = phy_dir / "phy_config.py"
        
        # Check if custom in-vivo tetrode plugins exist in ~/.phy/plugins/
        plugins_dir = phy_dir / "plugins"
        plugins_dir.mkdir(parents=True, exist_ok=True)
        plugin_file = plugins_dir / "invivo_tetrode_plugins.py"
        curation_plugin_file = plugins_dir / "invivo_curation_plugins.py"
        export_plugin_file = plugins_dir / "invivo_export_plugins.py"

        plugins_list = []
        if plugin_file.exists():
            plugins_list = ['TetrodeReclusterPlugin', 'InVivoTetrodeMetricsPlugin']
        if curation_plugin_file.exists():
            plugins_list.extend(['InVivoCurationPlugin', 'InVivoPhyUXGuardPlugin'])
        if export_plugin_file.exists():
            plugins_list.append('InVivoCustomExportPlugin')
            
        # Explicitly initialize plugin lists to prevent LazyConfigValue len() error in Traitlets 5.x
        content = (
            "# Auto-generated Phy Configuration for Multichannel Tetrode Sorting\n"
            "c = get_config()\n"
            f"c.TemplateGUI.n_spikes_waveforms = {n_spikes_waveforms}\n"
            "# Official quality color coding: Green=good (SUA), Blue=mua (MUA), Red=noise (Noise)\n"
            "c.TemplateGUI.color_scheme = 'group'\n"
            "c.ClusterScatterView.color_scheme = 'group'\n"
            "c.RasterView.color_scheme = 'group'\n"
            "c.TemplateView.color_scheme = 'group'\n"
            "c.TraceView.color_scheme = 'group'\n"
            "# In-vivo Correlogram defaults: 500 ms window for Theta (4-12 Hz) oscillations & Bursting\n"
            "c.CorrelogramView.correlogram_window = 0.5\n"
            "c.CorrelogramView.correlogram_bin = 0.002\n"
            "# Plugin discovery directories\n"
            f"c.Plugins.dirs = [r'{plugins_dir}']\n"
            "# Traitlets 5.x compatibility: explicitly initialize plugin lists to prevent LazyConfigValue errors\n"
            "c.BaseController.default_plugins = []\n"
            "c.TemplateController.default_plugins = []\n"
            "c.TemplateGUI.default_plugins = []\n"
            "c.BaseController.plugins = []\n"
            f"c.TemplateController.plugins = {plugins_list}\n"
            f"c.TemplateGUI.plugins = {plugins_list}\n"
        )
        config_file.write_text(content, encoding="utf-8")
        
        # Ensure ~/.phy/TemplateGUI/state.json defaults to official group coloring
        state_file = phy_dir / "TemplateGUI" / "state.json"
        if state_file.exists():
            import json
            try:
                state_data = json.loads(state_file.read_text(encoding="utf-8"))
                for view_name in ("ClusterScatterView", "RasterView", "TemplateView", "TraceView"):
                    if view_name in state_data and isinstance(state_data[view_name], dict):
                        state_data[view_name]["color_scheme"] = "group"
                state_file.write_text(json.dumps(state_data, indent=2), encoding="utf-8")
            except Exception:
                pass
    except Exception:
        pass


_target_n_spikes = 1000

def apply_traitlets_lazy_config_hotfix(n_spikes: int = 1000) -> None:
    global _target_n_spikes
    _target_n_spikes = n_spikes
    """Hotfix Traitlets 5.x LazyConfigValue to prevent 'LazyConfigValue has no len()' in phy."""
    try:
        from traitlets.config.loader import LazyConfigValue
        if not hasattr(LazyConfigValue, "__len__"):
            LazyConfigValue.__len__ = lambda self: 0
        if not hasattr(LazyConfigValue, "__iter__"):
            LazyConfigValue.__iter__ = lambda self: iter([])
        if not hasattr(LazyConfigValue, "__bool__"):
            LazyConfigValue.__bool__ = lambda self: False
    except Exception:
        pass

    try:
        import phy.utils.plugin as pup
        orig_attach = pup.attach_plugins

        def safe_attach_plugins(controller, *args, **kwargs):
            from traitlets.config.loader import LazyConfigValue
            for attr in ("default_plugins", "plugins"):
                if hasattr(controller, attr):
                    val = getattr(controller, attr)
                    if isinstance(val, LazyConfigValue):
                        setattr(controller, attr, [])
            if "plugins" in kwargs and isinstance(kwargs["plugins"], LazyConfigValue):
                kwargs["plugins"] = []
            # Ensure plugin directory is scanned
            p_dir = Path.home() / ".phy" / "plugins"
            if p_dir.exists():
                cur_dirs = list(kwargs.get("dirs") or [])
                if str(p_dir) not in [str(d) for d in cur_dirs]:
                    cur_dirs.append(str(p_dir))
                kwargs["dirs"] = cur_dirs
            # Directly configure requested waveform display count on controller
            try:
                controller.n_spikes_waveforms = _target_n_spikes
            except Exception:
                pass
            return orig_attach(controller, *args, **kwargs)

        pup.attach_plugins = safe_attach_plugins
    except Exception:
        pass


def main() -> None:
    raw_args = sys.argv[1:]
    if not raw_args or raw_args[0] in ("-h", "--help"):
        print("Usage: python launch_phy.py <path_to_params.py> [--n-spikes-waveforms N] [--keep-phy-cache] [phy template-gui options...]")
        print("  --n-spikes-waveforms N   Number of waveforms per cluster in Phy WaveformView (default: 5000)")
        print("  --keep-phy-cache         Keep Phy joblib disk cache enabled even on long Windows paths")
        sys.exit(0 if raw_args else 1)

    n_spikes = 5000
    keep_phy_cache = False

    # Parse optional flags
    filtered_args = []
    i = 0
    while i < len(raw_args):
        if raw_args[i] == "--n-spikes-waveforms" and i + 1 < len(raw_args):
            try:
                n_spikes = int(raw_args[i + 1])
            except ValueError:
                pass
            i += 2
        elif raw_args[i].startswith("--n-spikes-waveforms="):
            try:
                n_spikes = int(raw_args[i].split("=")[1])
            except ValueError:
                pass
            i += 1
        elif raw_args[i] == "--keep-phy-cache":
            keep_phy_cache = True
            i += 1
        else:
            filtered_args.append(raw_args[i])
            i += 1

    # Windows MAX_PATH (260-char) guard for joblib cache inside long dataset directories
    if os.name == "nt" and not keep_phy_cache and "PHY_DISABLE_CACHE" not in os.environ:
        target_cand = next((Path(a) for a in filtered_args if not a.startswith("-") and a != "template-gui"), None)
        if target_cand is not None:
            resolved_dir = target_cand.parent if target_cand.name.endswith(".py") else target_cand
            if len(str(resolved_dir.resolve())) >= 100:
                os.environ["PHY_DISABLE_CACHE"] = "1"
                print(
                    f"[WIN-PATH GUARD] Path length ({len(str(resolved_dir.resolve()))} chars) >= 100; "
                    "auto-set PHY_DISABLE_CACHE=1 to prevent joblib 260-char MAX_PATH errors."
                )

    # Apply configuration and Traitlets 5.x compatibility hotfixes
    ensure_phy_waveform_config(n_spikes)
    apply_traitlets_lazy_config_hotfix(n_spikes)

    if filtered_args[0] != "template-gui":
        args = ["template-gui"] + filtered_args
    else:
        args = filtered_args

    print("=" * 70)
    print("  LAUNCHING PHY TEMPLATE GUI (Direct Python Interface)")
    print("=" * 70)
    print(f"  Phy Waveform Display Settings:")
    print(f"    - Active Waveform Budget : {n_spikes} spikes per cluster (Configured directly on controller)")
    print("    - Change Waveform Count  : Press ':' (colon), type ':wn 2000' (or :wn 5000), press Enter.")
    print("")
    print("  [KEYBOARD SHORTCUT CHECKLIST]:")
    print("    1. Switch Windows input method to pure English (ENG); Chinese IME will intercept G/M/N/W keys!")
    print("    2. Make sure Caps Lock is OFF.")
    print("    3. Click on the ClusterView table to ensure keyboard focus before pressing shortcuts.")
    print("")
    print("  [IN-VIVO SOTA RE-CLUSTERING SUITE (9 Full-Parameter Engines)]:")
    print("    - Press 'Alt+K' (KlustaKwik Auto) : MaskedKlustaKwik C++ BIC split (14 params)")
    print("    - Press 'Alt+T' (KlustaKwik K)    : MaskedKlustaKwik custom target K=20 split (14 params)")
    print("    - Press 'Alt+W' (Wave_clus 3.0)   : Official cluster_64.exe SPC + template matching (21 params)")
    print("    - Press 'Alt+Q' (K-Means)         : Standardized scikit-learn KMeans split (7 params)")
    print("    - Press 'u'     (UMAP+HDBSCAN)    : Non-linear manifold + density clustering (11 params)")
    print("    - Press 'i'     (Short-ISI)       : Biophysical refractory peeler < 1.5 ms (3 params)")
    print("    - Press 'x'     (Mahalanobis)     : Robust MCD / Ledoit-Wolf halo outlier stripping (5 params)")
    print("    - Press 'b'     (BIC-GMM)         : Bayesian GMM model-selection split (9 params)")
    print("    - Press 'y'     (ISO-SPLIT 6)     : MountainSort 5 recursive dip-test split (4 params)")
    print("  [MANUAL CURATION, DENOISING & OFFICIAL QC]:")
    print("    - Press 'Alt+A' (Amp Cutoff)      : Full-spike MAD/IQR/Percentile/Manual amplitude stripper")
    print("    - Press 'Alt+R' (Waveform Match)  : Template Pearson r & L2 residual outlier stripper")
    print("    - Press 'Alt+I' (IsoForest)       : Isolation Forest non-parametric halo stripper")
    print("    - Press 'Alt+L' (LOF)             : Local Outlier Factor density-ratio halo stripper")
    print("    - Press 'Alt+D' (Dup & Sync)      : <0.3ms duplicate & multi-shank sync artifact peeler")
    print("    - Press 'Alt+O' (Direct Density)  : Built-in sklearn HDBSCAN / OPTICS split (no UMAP)")
    print("    - Press 'Alt+S' (Time Drift)      : Epoch window / time-cut / joint time+PC drift split")
    print("    - Press 'Alt+P' (Merge Inspector) : Pairwise CCG + template similarity + drift check")
    print("    - Press 'Alt+J' (Official QC)     : Bombcell / IBL / Allen OpenScope / CellExplorer")
    print("    - Press 'Ctrl+Shift+C' (Columns)  : ClusterView Column Manager (Minimal/Standard/All)")
    print("    - Press 'Ctrl + Z' (Undo)         : Instantly undo any split or curation action (Atomic)!")
    print("    - Press 'Ctrl+Shift+E' (Export)   : Open Custom Multi-Format Export GUI (NWB/Pynapple/ALF/MAT/HDF5/Parquet/NetCDF)")
    print("")
    print("  [STANDARD PHY NAVIGATION]:")
    print("    - Toggle Mean / Cloud    : Press 'm' to toggle between mean waveform and raw waveform clouds.")
    print("    - Zoom Amplitude         : Press 'Ctrl + Up' / 'Ctrl + Down' to scale waveform amplitude.")
    print("    - Zoom Time              : Press 'Ctrl + Right' / 'Ctrl + Left' to stretch/narrow time axis.")
    print("    - Waveform Menu          : In WaveformView tab, click menu -> 'View settings' to set count.")
    print("    - All Shortcuts Help     : Press 'h' or '?' anywhere inside Phy to show interactive help.")
    print("=" * 70)

    from phy.apps import phycli
    sys.argv = ["phy"] + args
    phycli()


if __name__ == "__main__":
    main()
