"""Standalone PyQt5 Desktop Workbench Launcher for In-Vivo Electrophysiology Suite.

Usage:
    python launch_gui.py
    python launch_gui.py --phy-dir path/to/phy_export
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _ensure_gui_pkg_on_path() -> Path:
    here = Path(__file__).resolve().parent
    if (here / "invivo_gui" / "__init__.py").is_file() and str(here) not in sys.path:
        sys.path.insert(0, str(here))
    return here


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Launch the In-Vivo Electrophysiology PyQt5 Desktop Workbench.")
    parser.add_argument("--phy-dir", type=str, default=None, help="Optional Phy/result directory to open directly in QC Visualizer.")
    args = parser.parse_args(argv)

    scripts_root = _ensure_gui_pkg_on_path()

    try:
        from PyQt5.QtCore import Qt
        from PyQt5.QtWidgets import QApplication
    except ImportError as exc:
        print(f"[ERROR] PyQt5 is required to launch the GUI workbench: {exc}", file=sys.stderr)
        return 1

    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    from invivo_gui.main_window import InVivoWorkbenchWindow

    phy_dir = Path(args.phy_dir).expanduser().resolve() if args.phy_dir else None
    win = InVivoWorkbenchWindow(scripts_root=scripts_root, initial_phy_dir=phy_dir)
    win.show()
    return int(app.exec_())


if __name__ == "__main__":
    raise SystemExit(main())
