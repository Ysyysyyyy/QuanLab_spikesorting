"""Pluggable Custom Export GUI & Save-Hook Plugin for Phy 2.1.0 (`InVivoCustomExportPlugin`).

Provides:
- `File > Export Curated Results...` (`Ctrl+Shift+E`) native PyQt5 3-tab export dialog
- Optional `Ctrl+S` (`save_clustering`) auto-export hook using saved preset (`~/.phy/invivo_export_presets.json`)
- Dynamic discovery of all 11 built-in official exporters + user-dropped `~/.phy/invivo_exporters/custom/*.py`
- Standalone operation on both `v2.0+` (`plugins/`) and `v1.x` / `~/.phy/plugins/`
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

try:
    from phy import IPlugin, connect
except ImportError:
    class IPlugin:
        pass

    def connect(*args, **kwargs):
        def decorator(f):
            return f

        return decorator

logger = logging.getLogger("phy.plugins.invivo_export")


def _ensure_exporters_on_path() -> None:
    """Locate sibling `invivo_exporters` package from repo, flat root, or `~/.phy/`."""
    here = Path(__file__).resolve().parent
    candidates = [
        here,
        here.parent,
        Path.home() / ".phy",
    ]
    for c in candidates:
        if (c / "invivo_exporters" / "__init__.py").is_file():
            cs = str(c)
            if cs not in sys.path:
                sys.path.insert(0, cs)
            return


def _open_folder_in_explorer(path: Path) -> None:
    try:
        if os.name == "nt":
            os.startfile(str(path))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path)])
    except Exception as exc:
        logger.warning(f"Could not open folder {path}: {exc}")


def _build_export_dialog(controller: Any, plugin_ref: "InVivoCustomExportPlugin", parent: Any = None):
    """Construct modal PyQt5 3-tab ExportCuratedDialog (lazy-importing PyQt5)."""
    from PyQt5.QtCore import Qt
    from PyQt5.QtWidgets import (
        QApplication,
        QCheckBox,
        QDialog,
        QDoubleSpinBox,
        QFileDialog,
        QFormLayout,
        QGroupBox,
        QHBoxLayout,
        QLabel,
        QLineEdit,
        QMessageBox,
        QProgressBar,
        QPushButton,
        QScrollArea,
        QSpinBox,
        QTabWidget,
        QTextEdit,
        QVBoxLayout,
        QWidget,
    )

    _ensure_exporters_on_path()
    from invivo_exporters import (
        BehaviorAttachments,
        ExportOptions,
        SessionMetadata,
        build_default_registry,
        load_from_controller,
        load_preset,
        prefill_session_metadata,
        resolve_export_dir,
        run_export,
        save_preset,
    )

    phy_dir = Path(controller.model.dir_path)
    preset = load_preset()
    meta_auto, _ = prefill_session_metadata(phy_dir)
    if preset.session_meta.subject_id == "unknown_subject":
        preset.session_meta.subject_id = meta_auto.subject_id
    if preset.session_meta.session_id == "unknown_session":
        preset.session_meta.session_id = meta_auto.session_id
    if preset.session_meta.brain_region == "unknown":
        preset.session_meta.brain_region = meta_auto.brain_region
    if preset.session_meta.session_start_time is None:
        preset.session_meta.session_start_time = meta_auto.session_start_time

    registry = build_default_registry()
    selected_clusters = list(getattr(controller.supervisor, "selected", []) or [])

    class ExportCuratedDialog(QDialog):
        def __init__(self, parent=None):
            super().__init__(parent)
            self.setWindowTitle("Export Curated Electrophysiology Results (In-Vivo Suite)")
            self.resize(760, 620)
            self._last_out_dir: Path | None = None

            root = QVBoxLayout(self)
            tabs = QTabWidget(self)
            root.addWidget(tabs, 1)

            # -----------------------------------------------------------------
            # Tab 1: Formats & Output
            # -----------------------------------------------------------------
            tab1 = QWidget()
            t1_layout = QVBoxLayout(tab1)

            fmt_scroll = QScrollArea()
            fmt_scroll.setWidgetResizable(True)
            fmt_host = QWidget()
            fmt_vbox = QVBoxLayout(fmt_host)
            self.fmt_checks: dict[str, QCheckBox] = {}
            preset_fmts = set(preset.formats)
            for exp in registry.list_exporters():
                avail, reason = exp.is_available()
                label = f"[{exp.category}] {exp.display_name}  ({exp.official_library})"
                if not avail:
                    label += f"  —  [Unavailable: {reason}]"
                cb = QCheckBox(label)
                cb.setToolTip(exp.description)
                cb.setEnabled(avail)
                cb.setChecked(avail and exp.id in preset_fmts)
                self.fmt_checks[exp.id] = cb
                fmt_vbox.addWidget(cb)
            fmt_vbox.addStretch(1)
            fmt_scroll.setWidget(fmt_host)
            t1_layout.addWidget(fmt_scroll, 1)

            out_box = QGroupBox("Output Destination")
            out_form = QFormLayout(out_box)
            out_row = QHBoxLayout()
            self.out_edit = QLineEdit(preset.output_dir or "")
            self.out_edit.setPlaceholderText("<phy_dir>/../exports/<timestamp>/ (leave blank for default)")
            btn_browse_out = QPushButton("Browse...")
            btn_browse_out.clicked.connect(self._browse_out_dir)
            out_row.addWidget(self.out_edit, 1)
            out_row.addWidget(btn_browse_out)
            out_form.addRow("Output Folder:", out_row)

            self.cb_latest = QCheckBox("Write to fixed `latest/` subfolder (overwrite instead of timestamped folder)")
            self.cb_latest.setChecked(bool(preset.use_latest_dir))
            out_form.addRow(self.cb_latest)
            t1_layout.addWidget(out_box)
            tabs.addTab(tab1, "1. Formats & Output")

            # -----------------------------------------------------------------
            # Tab 2: Units & Data Layers
            # -----------------------------------------------------------------
            tab2 = QWidget()
            t2_layout = QVBoxLayout(tab2)

            grp_box = QGroupBox("Unit Group Filter")
            grp_row = QHBoxLayout(grp_box)
            self.cb_good = QCheckBox("good")
            self.cb_mua = QCheckBox("mua")
            self.cb_noise = QCheckBox("noise")
            self.cb_unsorted = QCheckBox("unsorted")
            self.cb_good.setChecked("good" in preset.groups)
            self.cb_mua.setChecked("mua" in preset.groups)
            self.cb_noise.setChecked("noise" in preset.groups)
            self.cb_unsorted.setChecked("unsorted" in preset.groups)
            self.cb_selected_only = QCheckBox(f"Selected clusters only ({len(selected_clusters)} selected)")
            self.cb_selected_only.setEnabled(len(selected_clusters) > 0)
            for w in (self.cb_good, self.cb_mua, self.cb_noise, self.cb_unsorted, self.cb_selected_only):
                grp_row.addWidget(w)
            t2_layout.addWidget(grp_box)

            layer_box = QGroupBox("Electrophysiology Payload Layers")
            layer_form = QFormLayout(layer_box)
            self.cb_wf_mean = QCheckBox("Mean & SD Waveforms (physical uV, zero-whitened if snippet)")
            self.cb_wf_mean.setChecked(bool(preset.include_waveforms_mean))
            layer_form.addRow(self.cb_wf_mean)

            self.cb_acg = QCheckBox("ACG & ISI Histograms")
            self.cb_acg.setChecked(bool(preset.include_acg_isi))
            layer_form.addRow(self.cb_acg)

            self.cb_sampled_wf = QCheckBox("Sampled Single-Spike Waveforms (subsampled per unit)")
            self.cb_sampled_wf.setChecked(bool(preset.include_sampled_waveforms))
            self.spin_max_sp = QSpinBox()
            self.spin_max_sp.setRange(10, 50000)
            self.spin_max_sp.setValue(int(preset.max_spikes_per_unit))
            layer_form.addRow(self.cb_sampled_wf, self.spin_max_sp)

            self.cb_pc = QCheckBox("Sampled PCA Features (pc_features.npy)")
            self.cb_pc.setChecked(bool(preset.include_pc_features))
            layer_form.addRow(self.cb_pc)

            self.spin_bin_ms = QDoubleSpinBox()
            self.spin_bin_ms.setRange(1.0, 5000.0)
            self.spin_bin_ms.setValue(float(preset.bin_size_ms))
            self.spin_smooth_ms = QDoubleSpinBox()
            self.spin_smooth_ms.setRange(0.0, 1000.0)
            self.spin_smooth_ms.setValue(float(preset.smooth_sigma_ms))
            bin_row = QHBoxLayout()
            bin_row.addWidget(QLabel("Bin (ms):"))
            bin_row.addWidget(self.spin_bin_ms)
            bin_row.addWidget(QLabel("Gaussian smooth (ms):"))
            bin_row.addWidget(self.spin_smooth_ms)
            layer_form.addRow("Binned Rates (Xarray/NetCDF):", bin_row)

            self.cb_si_an = QCheckBox("Also write SpikeInterface SortingAnalyzer (`binary_folder`)")
            self.cb_si_an.setChecked(bool(preset.export_si_analyzer))
            layer_form.addRow(self.cb_si_an)

            self.cb_clusterless = QCheckBox("Extract Tetrode 4-ch Clusterless Peak Marks (Deng et al. 2015)")
            self.cb_clusterless.setChecked(bool(preset.include_clusterless_marks))
            self.cb_cl_all = QCheckBox("Keep ALL events (incl. hash/noise)")
            self.cb_cl_all.setChecked(bool(preset.clusterless_keep_all_events))
            layer_form.addRow(self.cb_clusterless, self.cb_cl_all)

            t2_layout.addWidget(layer_box)
            t2_layout.addStretch(1)
            tabs.addTab(tab2, "2. Units & Data Layers")

            # -----------------------------------------------------------------
            # Tab 3: Session Metadata & Optional Behavior Attachments
            # -----------------------------------------------------------------
            tab3 = QWidget()
            t3_layout = QVBoxLayout(tab3)
            meta_box = QGroupBox("Session Metadata (auto-prefilled from run_manifest.json if present)")
            meta_form = QFormLayout(meta_box)
            self.ed_subj = QLineEdit(preset.session_meta.subject_id)
            self.ed_sess = QLineEdit(preset.session_meta.session_id)
            self.ed_region = QLineEdit(preset.session_meta.brain_region)
            self.ed_lab = QLineEdit(preset.session_meta.lab_name)
            self.ed_exp = QLineEdit(preset.session_meta.experimenter)
            self.ed_desc = QLineEdit(preset.session_meta.session_description)
            meta_form.addRow("Subject ID:", self.ed_subj)
            meta_form.addRow("Session ID:", self.ed_sess)
            meta_form.addRow("Brain Region:", self.ed_region)
            meta_form.addRow("Lab / Experimenter:", self._pair(self.ed_lab, self.ed_exp))
            meta_form.addRow("Description:", self.ed_desc)
            t3_layout.addWidget(meta_box)

            beh_box = QGroupBox("Optional Behavior / TTL Attachments (embedded into NWB & HDF5; leave blank if pure ephys)")
            beh_form = QFormLayout(beh_box)
            self.ed_dlc = QLineEdit(preset.behavior.dlc_csv or "")
            self.spin_dlc_fps = QDoubleSpinBox()
            self.spin_dlc_fps.setRange(1.0, 1000.0)
            self.spin_dlc_fps.setValue(float(preset.behavior.dlc_fps))
            beh_form.addRow("DLC Tracking CSV:", self._browse_row(self.ed_dlc, "Select DLC CSV", "CSV (*.csv)"))
            beh_form.addRow("DLC Frame Rate (Hz):", self.spin_dlc_fps)

            self.ed_trials = QLineEdit(preset.behavior.trial_events_csv or "")
            beh_form.addRow("Trial Events CSV/TSV:", self._browse_row(self.ed_trials, "Select Trial Events", "Tables (*.csv *.tsv)"))

            self.ed_ttl = QLineEdit(preset.behavior.ttl_events_csv or "")
            beh_form.addRow("TTL Events CSV/TSV:", self._browse_row(self.ed_ttl, "Select TTL Events", "Tables (*.csv *.tsv)"))
            t3_layout.addWidget(beh_box)
            t3_layout.addStretch(1)
            tabs.addTab(tab3, "3. Metadata & Behavior")

            # -----------------------------------------------------------------
            # Footer Hooks, Progress & Action Buttons
            # -----------------------------------------------------------------
            hook_row = QHBoxLayout()
            self.cb_save_first = QCheckBox("Save Phy before export if dirty")
            self.cb_save_first.setChecked(bool(preset.save_phy_before_export))
            self.cb_auto_save = QCheckBox("Auto-export on Ctrl+S using saved preset")
            self.cb_auto_save.setChecked(bool(preset.auto_export_on_save))
            self.cb_sync_cat = QCheckBox("Sync SQLModel catalog if run_manifest.json exists")
            self.cb_sync_cat.setChecked(bool(preset.sync_catalog))
            hook_row.addWidget(self.cb_save_first)
            hook_row.addWidget(self.cb_auto_save)
            hook_row.addWidget(self.cb_sync_cat)
            root.addLayout(hook_row)

            self.progress = QProgressBar()
            self.progress.setValue(0)
            root.addWidget(self.progress)

            self.log_box = QTextEdit()
            self.log_box.setReadOnly(True)
            self.log_box.setMaximumHeight(115)
            root.addWidget(self.log_box)

            btn_row = QHBoxLayout()
            btn_save_preset = QPushButton("Save Preset")
            btn_save_preset.clicked.connect(self._on_save_preset)
            self.btn_open_dir = QPushButton("Open Output Folder")
            self.btn_open_dir.setEnabled(False)
            self.btn_open_dir.clicked.connect(lambda: self._last_out_dir and _open_folder_in_explorer(self._last_out_dir))
            btn_export = QPushButton("Export Now")
            btn_export.setDefault(True)
            btn_export.clicked.connect(self._on_export)
            btn_close = QPushButton("Close")
            btn_close.clicked.connect(self.reject)
            btn_row.addWidget(btn_save_preset)
            btn_row.addWidget(self.btn_open_dir)
            btn_row.addStretch(1)
            btn_row.addWidget(btn_export)
            btn_row.addWidget(btn_close)
            root.addLayout(btn_row)

        def _pair(self, w1: QWidget, w2: QWidget) -> QWidget:
            box = QWidget()
            lay = QHBoxLayout(box)
            lay.setContentsMargins(0, 0, 0, 0)
            lay.addWidget(w1)
            lay.addWidget(w2)
            return box

        def _browse_row(self, edit: QLineEdit, title: str, filt: str) -> QWidget:
            box = QWidget()
            lay = QHBoxLayout(box)
            lay.setContentsMargins(0, 0, 0, 0)
            btn = QPushButton("Browse...")
            btn.clicked.connect(lambda: self._pick_file(edit, title, filt))
            lay.addWidget(edit, 1)
            lay.addWidget(btn)
            return box

        def _pick_file(self, edit: QLineEdit, title: str, filt: str) -> None:
            p, _ = QFileDialog.getOpenFileName(self, title, str(phy_dir.parent), filt)
            if p:
                edit.setText(p)

        def _browse_out_dir(self) -> None:
            d = QFileDialog.getExistingDirectory(self, "Select Export Folder", str(phy_dir.parent))
            if d:
                self.out_edit.setText(d)

        def _collect_options(self) -> ExportOptions:
            fmts = [fid for fid, cb in self.fmt_checks.items() if cb.isChecked()]
            grps = tuple(
                g
                for g, cb in (
                    ("good", self.cb_good),
                    ("mua", self.cb_mua),
                    ("noise", self.cb_noise),
                    ("unsorted", self.cb_unsorted),
                )
                if cb.isChecked()
            )
            return ExportOptions(
                formats=fmts,
                output_dir=self.out_edit.text().strip() or None,
                use_latest_dir=self.cb_latest.isChecked(),
                groups=grps or ("good", "mua"),
                selected_cluster_ids=selected_clusters if self.cb_selected_only.isChecked() else None,
                include_waveforms_mean=self.cb_wf_mean.isChecked(),
                include_acg_isi=self.cb_acg.isChecked(),
                include_sampled_waveforms=self.cb_sampled_wf.isChecked(),
                max_spikes_per_unit=int(self.spin_max_sp.value()),
                include_pc_features=self.cb_pc.isChecked(),
                bin_size_ms=float(self.spin_bin_ms.value()),
                smooth_sigma_ms=float(self.spin_smooth_ms.value()),
                include_clusterless_marks=self.cb_clusterless.isChecked(),
                clusterless_keep_all_events=self.cb_cl_all.isChecked(),
                export_si_analyzer=self.cb_si_an.isChecked(),
                save_phy_before_export=self.cb_save_first.isChecked(),
                auto_export_on_save=self.cb_auto_save.isChecked(),
                sync_catalog=self.cb_sync_cat.isChecked(),
                session_meta=SessionMetadata(
                    subject_id=self.ed_subj.text().strip() or "unknown_subject",
                    session_id=self.ed_sess.text().strip() or "unknown_session",
                    brain_region=self.ed_region.text().strip() or "unknown",
                    lab_name=self.ed_lab.text().strip() or "QuanLab",
                    experimenter=self.ed_exp.text().strip() or "default_user",
                    session_description=self.ed_desc.text().strip() or "In-vivo ephys recording",
                    session_start_time=preset.session_meta.session_start_time,
                ),
                behavior=BehaviorAttachments(
                    dlc_csv=self.ed_dlc.text().strip() or None,
                    dlc_fps=float(self.spin_dlc_fps.value()),
                    trial_events_csv=self.ed_trials.text().strip() or None,
                    ttl_events_csv=self.ed_ttl.text().strip() or None,
                ),
            )

        def _on_save_preset(self) -> None:
            opts = self._collect_options()
            p = save_preset(opts)
            self.log_box.append(f"[Preset] Saved preferences -> {p}")

        def _on_export(self) -> None:
            opts = self._collect_options()
            if not opts.formats:
                QMessageBox.warning(self, "No Format Selected", "Select at least one export format.")
                return
            save_preset(opts)

            plugin_ref._is_exporting = True
            try:
                sup = getattr(controller, "supervisor", None)
                is_dirty = (
                    bool(sup.is_dirty())
                    if sup is not None and callable(getattr(sup, "is_dirty", None))
                    else bool(getattr(sup, "_is_dirty", False))
                )
                if opts.save_phy_before_export and sup is not None and is_dirty:
                    self.log_box.append("[Phy] Saving unsaved manual curation changes...")
                    QApplication.processEvents()
                    sup.save()

                self.log_box.append("[Export] Extracting curated units & payloads...")
                QApplication.processEvents()
                dataset = load_from_controller(controller, opts)

                def _prog(i: int, n: int, msg: str) -> None:
                    self.progress.setMaximum(max(n, 1))
                    self.progress.setValue(i)
                    self.log_box.append(f"[{i}/{n}] {msg}")
                    QApplication.processEvents()

                manifest = run_export(dataset, opts, registry=registry, progress_cb=_prog)
                self._last_out_dir = Path(manifest["output_dir"])
                self.btn_open_dir.setEnabled(True)

                for art in manifest["artifacts"]:
                    self.log_box.append(f"  - {art['exporter_id']} [{art['status']}]: {art['message']}")
                if manifest.get("catalog_sync"):
                    self.log_box.append(f"  - [Catalog] {manifest['catalog_sync']}")
            except Exception as exc:
                self.log_box.append(f"[ERROR] {type(exc).__name__}: {exc}")
                QMessageBox.critical(self, "Export Failed", f"{type(exc).__name__}: {exc}")
            finally:
                plugin_ref._is_exporting = False

    return ExportCuratedDialog(parent if parent is not None else getattr(controller, "gui", None))


class InVivoCustomExportPlugin(IPlugin):
    """Adds `Ctrl+Shift+E` multi-format export GUI and optional `Ctrl+S` auto-export hook."""

    def __init__(self) -> None:
        self._is_exporting = False

    def attach_to_controller(self, controller: Any) -> None:
        _ensure_exporters_on_path()
        import invivo_exporters

        bound_supervisors: set[int] = set()

        def _bind_supervisor_save_hook() -> None:
            sup = getattr(controller, "supervisor", None)
            if sup is None or id(sup) in bound_supervisors:
                return
            bound_supervisors.add(id(sup))

            @connect(sender=sup)
            def on_save_clustering(sender, spike_clusters, groups, *labels):
                if self._is_exporting:
                    return
                preset = invivo_exporters.load_preset()
                if not preset.auto_export_on_save or not preset.formats:
                    return
                self._is_exporting = True
                try:
                    logger.info("Running auto-export on save using saved preset...")
                    dataset = invivo_exporters.load_from_controller(controller, preset)
                    manifest = invivo_exporters.run_export(dataset, preset)
                    logger.info(f"Auto-export completed -> {manifest['output_dir']}")
                except Exception as exc:
                    logger.warning(f"Auto-export on save failed: {exc}")
                finally:
                    self._is_exporting = False

        # Support controllers that already have `.supervisor` attached; otherwise bind
        # as soon as BaseController._set_supervisor() finishes (`controller_ready`).
        _bind_supervisor_save_hook()

        @connect(sender=controller)
        def on_controller_ready(sender):
            _bind_supervisor_save_hook()

        @connect(sender=controller)
        def on_gui_ready(sender, gui):
            _bind_supervisor_save_hook()

            def _open_export_dialog():
                dlg = _build_export_dialog(controller, self, parent=gui)
                dlg.exec_()

            if hasattr(gui, "file_actions") and hasattr(gui.file_actions, "add"):
                gui.file_actions.add(
                    _open_export_dialog,
                    name="Export Curated Results...",
                    shortcut="Ctrl+Shift+E",
                    alias="export_curated",
                    set_busy=False,
                    docstring="Export curated spikes, waveforms, Clusterless marks, and behavior to NWB/Pynapple/ALF/MAT/HDF5.",
                )
            else:
                from PyQt5.QtWidgets import QAction

                act = QAction("Export Curated Results...", gui)
                act.setShortcut("Ctrl+Shift+E")
                act.triggered.connect(_open_export_dialog)
                menu = gui.get_menu("&File") if hasattr(gui, "get_menu") else None
                if menu is not None:
                    menu.addAction(act)
