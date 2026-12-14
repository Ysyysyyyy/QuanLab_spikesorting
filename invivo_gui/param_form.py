"""Dynamic PyQt5 full-parameter form generator, drag-and-drop batch panel, and preset IO."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .spec_loader import ParamSpec, ScriptSpec, build_cli_args, build_full_command


class PathDropLineEdit(QLineEdit):
    """QLineEdit accepting file/folder drag-and-drop from Windows Explorer."""

    def __init__(self, text: str = "", parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.setAcceptDrops(True)

    def dragEnterEvent(self, event) -> None:  # type: ignore[override]
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dropEvent(self, event) -> None:  # type: ignore[override]
        urls = event.mimeData().urls()
        if urls:
            local = urls[0].toLocalFile()
            if local:
                self.setText(local)
                event.acceptProposedAction()
                return
        super().dropEvent(event)


class BatchFileListWidget(QListWidget):
    """Multi-file drag-and-drop list for batch concurrent job submission."""

    files_changed = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setMinimumHeight(90)
        self.setMaximumHeight(160)
        self.setSelectionMode(QListWidget.ExtendedSelection)

    def dragEnterEvent(self, event) -> None:  # type: ignore[override]
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dragMoveEvent(self, event) -> None:  # type: ignore[override]
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragMoveEvent(event)

    def dropEvent(self, event) -> None:  # type: ignore[override]
        urls = event.mimeData().urls()
        if urls:
            added = 0
            existing = {self.item(i).text() for i in range(self.count())}
            for u in urls:
                local = u.toLocalFile()
                if local and local not in existing:
                    self.addItem(local)
                    existing.add(local)
                    added += 1
            if added:
                self.files_changed.emit()
            event.acceptProposedAction()
            return
        super().dropEvent(event)


class OptionalNumericWidget(QWidget):
    """Pairs an `Auto (None)` toggle with a SpinBox or DoubleSpinBox."""

    valueChanged = pyqtSignal()

    def __init__(self, *, is_float: bool, default: float | int | None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.is_float = is_float
        self.default = default
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)

        self.cb_auto = QCheckBox("自动/默认 (None)")
        if is_float:
            self.spin: QSpinBox | QDoubleSpinBox = QDoubleSpinBox()
            self.spin.setDecimals(4)
            self.spin.setRange(-1e9, 1e9)
            self.spin.setSingleStep(0.5)
        else:
            self.spin = QSpinBox()
            self.spin.setRange(-2_000_000_000, 2_000_000_000)
        self.spin.setMinimumWidth(140)

        self.set_value(default)
        self.cb_auto.toggled.connect(self._on_auto_toggled)
        self.spin.valueChanged.connect(lambda _: self.valueChanged.emit())

        lay.addWidget(self.cb_auto)
        lay.addWidget(self.spin, 1)

    def _on_auto_toggled(self, checked: bool) -> None:
        self.spin.setEnabled(not checked)
        self.valueChanged.emit()

    def value(self) -> float | int | None:
        if self.cb_auto.isChecked():
            return None
        return float(self.spin.value()) if self.is_float else int(self.spin.value())

    def set_value(self, val: Any) -> None:
        self.cb_auto.blockSignals(True)
        self.spin.blockSignals(True)
        if val is None:
            self.cb_auto.setChecked(True)
            self.spin.setEnabled(False)
            self.spin.setValue(0.0 if self.is_float else 0)
        else:
            self.cb_auto.setChecked(False)
            self.spin.setEnabled(True)
            self.spin.setValue(float(val) if self.is_float else int(val))
        self.cb_auto.blockSignals(False)
        self.spin.blockSignals(False)


def _discover_available_exporter_ids(scripts_root: Path) -> list[str]:
    """Lazily discover exporter IDs from sibling `invivo_exporters` if present."""
    for cand in (scripts_root, scripts_root.parent / "plugins", Path.home() / ".phy"):
        if (cand / "invivo_exporters" / "__init__.py").is_file():
            cs = str(cand)
            if cs not in sys.path:
                sys.path.insert(0, cs)
            try:
                from invivo_exporters import build_default_registry

                return build_default_registry().ids()
            except Exception:
                break
    return [
        "nwb",
        "pynapple",
        "ibl_alf",
        "matlab",
        "cellexplorer",
        "hdf5",
        "tabular",
        "xarray_netcdf",
        "spikeinterface",
        "neo",
        "clusterless",
    ]


class _ParamRowWidgets:
    """Holds widget + value accessor for one ParamSpec row."""

    def __init__(
        self,
        spec: ParamSpec,
        group_box: QGroupBox,
        label_widget: QWidget,
        field_widget: QWidget,
        getter,
        setter,
    ) -> None:
        self.spec = spec
        self.group_box = group_box
        self.label_widget = label_widget
        self.field_widget = field_widget
        self.getter = getter
        self.setter = setter


class ScriptParamForm(QWidget):
    """Full-parameter dynamic PyQt5 form + batch list + live CLI preview for one ScriptSpec."""

    params_changed = pyqtSignal()

    def __init__(self, spec: ScriptSpec, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.spec = spec
        self._rows: list[_ParamRowWidgets] = []
        self._groups: list[tuple[QGroupBox, list[_ParamRowWidgets]]] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        # Header
        title_lbl = QLabel(f"<b>{spec.display_name}</b>  <code>{spec.script_filename}</code>")
        title_lbl.setStyleSheet("font-size: 14px;")
        sub_lbl = QLabel(spec.subtitle)
        sub_lbl.setWordWrap(True)
        sub_lbl.setStyleSheet("color: #4b5563;")
        root.addWidget(title_lbl)
        root.addWidget(sub_lbl)

        # Search + Preset toolbar
        tb = QHBoxLayout()
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("搜索参数名 / 说明 (如 sorter, threshold, alignment, wavelet, car)...")
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.textChanged.connect(self._apply_filter)

        self.cb_modified_only = QCheckBox("仅显示已修改/必填")
        self.cb_modified_only.toggled.connect(self._apply_filter)

        btn_reset = QPushButton("恢复默认")
        btn_reset.clicked.connect(self.reset_defaults)
        btn_save_preset = QPushButton("保存预设 (.json)")
        btn_save_preset.clicked.connect(self._on_save_preset_dialog)
        btn_load_preset = QPushButton("加载预设 (.json)")
        btn_load_preset.clicked.connect(self._on_load_preset_dialog)

        tb.addWidget(self.search_edit, 1)
        tb.addWidget(self.cb_modified_only)
        tb.addWidget(btn_reset)
        tb.addWidget(btn_save_preset)
        tb.addWidget(btn_load_preset)
        root.addLayout(tb)

        # Scrollable grouped parameter form
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        host = QWidget()
        host_vbox = QVBoxLayout(host)
        host_vbox.setSpacing(8)

        if not spec.params:
            empty_lbl = QLabel("该工具无需额外命令行参数，可直接点击下方按钮运行。")
            empty_lbl.setStyleSheet("padding: 12px; color: #374151;")
            host_vbox.addWidget(empty_lbl)
        else:
            grouped: dict[str, list[ParamSpec]] = {}
            for p in spec.params:
                grouped.setdefault(p.group, []).append(p)

            for gname, plist in grouped.items():
                gbox = QGroupBox(gname)
                form = QFormLayout(gbox)
                form.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)
                form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
                g_rows: list[_ParamRowWidgets] = []
                for p in plist:
                    row_obj = self._create_param_row(p, gbox, form)
                    self._rows.append(row_obj)
                    g_rows.append(row_obj)
                self._groups.append((gbox, g_rows))
                host_vbox.addWidget(gbox)

        host_vbox.addStretch(1)
        scroll.setWidget(host)
        root.addWidget(scroll, 1)

        # Optional Batch Multi-File Panel
        self.batch_box: QGroupBox | None = None
        self.batch_list: BatchFileListWidget | None = None
        self.batch_out_edit: PathDropLineEdit | None = None
        if spec.supports_batch:
            self._build_batch_panel(root)

        # Extra CLI + Live Command Preview
        cmd_box = QGroupBox("命令行预览与额外透传参数 (Live CLI Preview)")
        cmd_lay = QVBoxLayout(cmd_box)
        extra_row = QHBoxLayout()
        extra_row.addWidget(QLabel("额外 CLI 参数:"))
        self.extra_args_edit = QLineEdit()
        self.extra_args_edit.setPlaceholderText("可选：手动追加任意原始参数，例如 --custom-flag value")
        self.extra_args_edit.textChanged.connect(self._on_any_param_changed)
        extra_row.addWidget(self.extra_args_edit, 1)

        btn_copy_cmd = QPushButton("复制命令")
        btn_copy_cmd.clicked.connect(self._copy_preview_command)
        extra_row.addWidget(btn_copy_cmd)
        cmd_lay.addLayout(extra_row)

        self.preview_edit = QPlainTextEdit()
        self.preview_edit.setReadOnly(True)
        self.preview_edit.setMaximumHeight(58)
        self.preview_edit.setFont(QFont("Consolas", 9))
        cmd_lay.addWidget(self.preview_edit)
        root.addWidget(cmd_box)

        self._refresh_preview()

    def _create_param_row(self, p: ParamSpec, gbox: QGroupBox, form: QFormLayout) -> _ParamRowWidgets:
        req_tag = " <span style='color:#dc2626;'>*</span>" if p.required else ""
        lbl = QLabel(f"<b>{p.name}</b>{req_tag}")
        lbl.setToolTip(p.help_text or p.name)

        field_host = QWidget()
        vbox = QVBoxLayout(field_host)
        vbox.setContentsMargins(0, 0, 0, 2)
        vbox.setSpacing(2)

        top_row = QHBoxLayout()
        top_row.setContentsMargins(0, 0, 0, 0)

        getter = None
        setter = None

        if p.value_type == "bool":
            cb = QCheckBox("启用 (True)" if p.default is not True else "启用 (默认 True)")
            cb.setChecked(bool(p.default))
            cb.toggled.connect(self._on_any_param_changed)
            top_row.addWidget(cb)
            top_row.addStretch(1)
            getter = cb.isChecked
            setter = lambda v, w=cb: w.setChecked(bool(v))

        elif p.value_type == "choice" and p.choices:
            combo = QComboBox()
            for c in p.choices:
                combo.addItem(str(c), c)
            if p.default is not None:
                idx = combo.findData(p.default)
                if idx < 0:
                    idx = combo.findText(str(p.default))
                if idx >= 0:
                    combo.setCurrentIndex(idx)
            elif p.default is None:
                combo.insertItem(0, "(默认/None)", None)
                combo.setCurrentIndex(0)
            combo.currentIndexChanged.connect(self._on_any_param_changed)
            top_row.addWidget(combo, 1)
            getter = lambda w=combo: w.currentData()
            setter = lambda v, w=combo: self._set_combo(w, v)

        elif p.value_type in ("int", "float"):
            is_f = p.value_type == "float"
            if p.default is None and not p.required:
                opt_w = OptionalNumericWidget(is_float=is_f, default=None)
                opt_w.valueChanged.connect(self._on_any_param_changed)
                top_row.addWidget(opt_w, 1)
                getter = opt_w.value
                setter = opt_w.set_value
            else:
                if is_f:
                    sp: QSpinBox | QDoubleSpinBox = QDoubleSpinBox()
                    sp.setDecimals(4)
                    sp.setRange(-1e9, 1e9)
                    sp.setSingleStep(0.5)
                    sp.setValue(float(p.default if p.default is not None else 0.0))
                else:
                    sp = QSpinBox()
                    sp.setRange(-2_000_000_000, 2_000_000_000)
                    sp.setValue(int(p.default if p.default is not None else 0))
                sp.valueChanged.connect(self._on_any_param_changed)
                top_row.addWidget(sp, 1)
                getter = (lambda w=sp: float(w.value())) if is_f else (lambda w=sp: int(w.value()))
                setter = (lambda v, w=sp: w.setValue(float(v or 0.0))) if is_f else (lambda v, w=sp: w.setValue(int(v or 0)))

        elif self.spec.id == "export_phy_results" and p.name in ("--formats", "--groups"):
            opts_list = (
                _discover_available_exporter_ids(self.spec.script_path.parent)
                if p.name == "--formats"
                else ["good", "mua", "noise", "unsorted"]
            )
            default_set = set(p.default or [])
            checks: dict[str, QCheckBox] = {}
            chk_host = QWidget()
            chk_lay = QHBoxLayout(chk_host)
            chk_lay.setContentsMargins(0, 0, 0, 0)
            for item_id in opts_list:
                cb = QCheckBox(item_id)
                cb.setChecked(item_id in default_set)
                cb.toggled.connect(self._on_any_param_changed)
                checks[item_id] = cb
                chk_lay.addWidget(cb)
            top_row.addWidget(chk_host)

            def _get_checks(cdict=checks):
                return [k for k, box in cdict.items() if box.isChecked()]

            def _set_checks(val, cdict=checks):
                sel = set(val or [])
                for k, box in cdict.items():
                    box.setChecked(k in sel)

            getter = _get_checks
            setter = _set_checks

        elif p.value_type in ("list_str", "list_int"):
            le = QLineEdit(" ".join(str(x) for x in (p.default or [])))
            le.setPlaceholderText("多个值用空格分隔 (space-separated)")
            le.textChanged.connect(self._on_any_param_changed)
            top_row.addWidget(le, 1)
            getter = lambda w=le: w.text().strip()
            setter = lambda v, w=le: w.setText(" ".join(str(x) for x in v) if isinstance(v, (list, tuple)) else str(v or ""))

        else:
            le = PathDropLineEdit("" if p.default is None else str(p.default))
            if p.path_kind:
                le.setPlaceholderText("可拖拽文件/目录至此，或点击右侧浏览...")
            elif p.default is None:
                le.setPlaceholderText("留空使用默认 (None)")
            le.textChanged.connect(self._on_any_param_changed)
            top_row.addWidget(le, 1)

            if p.path_kind == "file":
                btn_f = QPushButton("选择文件...")
                btn_f.clicked.connect(lambda _, e=le, ps=p: self._pick_file(e, ps))
                top_row.addWidget(btn_f)
            elif p.path_kind in ("dir", "save_dir"):
                btn_d = QPushButton("选择目录...")
                btn_d.clicked.connect(lambda _, e=le, ps=p: self._pick_dir(e, ps))
                top_row.addWidget(btn_d)
            elif p.path_kind == "file_or_dir":
                btn_f = QPushButton("文件...")
                btn_f.clicked.connect(lambda _, e=le, ps=p: self._pick_file(e, ps))
                btn_d = QPushButton("目录...")
                btn_d.clicked.connect(lambda _, e=le, ps=p: self._pick_dir(e, ps))
                top_row.addWidget(btn_f)
                top_row.addWidget(btn_d)

            if p.name in ("--channel-groups", "--probe-file"):
                btn_grp_ed = QPushButton("可视化编组...")
                btn_grp_ed.clicked.connect(self._open_tetrode_group_editor)
                top_row.addWidget(btn_grp_ed)

            getter = lambda w=le: (w.text().strip() or None) if not p.required else w.text().strip()
            setter = lambda v, w=le: w.setText("" if v is None else str(v))

        vbox.addLayout(top_row)
        if p.help_text:
            hl = QLabel(p.help_text)
            hl.setWordWrap(True)
            hl.setStyleSheet("color: #6b7280; font-size: 11px;")
            vbox.addWidget(hl)

        form.addRow(lbl, field_host)
        return _ParamRowWidgets(p, gbox, lbl, field_host, getter, setter)

    @staticmethod
    def _set_combo(combo: QComboBox, val: Any) -> None:
        idx = combo.findData(val)
        if idx < 0:
            idx = combo.findText(str(val))
        if idx >= 0:
            combo.setCurrentIndex(idx)

    def _pick_file(self, edit: QLineEdit, p: ParamSpec) -> None:
        start_dir = edit.text().strip() or str(self.spec.script_path.parent)
        path, _ = QFileDialog.getOpenFileName(self, f"选择 {p.name}", start_dir, p.file_filter)
        if path:
            edit.setText(path)

    def _pick_dir(self, edit: QLineEdit, p: ParamSpec) -> None:
        start_dir = edit.text().strip() or str(self.spec.script_path.parent)
        path = QFileDialog.getExistingDirectory(self, f"选择 {p.name} 目录", start_dir)
        if path:
            edit.setText(path)

    def _open_tetrode_group_editor(self) -> None:
        from .tetrode_group_editor import TetrodeGroupEditorDialog

        vals = self.get_values()
        dlg = TetrodeGroupEditorDialog(
            initial_spec=str(vals.get("--channel-groups") or ""),
            index_base=int(vals.get("--channel-index-base") or 0),
            probe_file=str(vals.get("--probe-file") or ""),
            parent=self,
        )
        if dlg.exec_():
            if dlg.result_mode == "channel_groups":
                self.set_values(
                    {
                        "--channel-groups": dlg.result_channel_groups or None,
                        "--channel-index-base": dlg.result_index_base,
                        "--probe-file": None,
                    }
                )
            elif dlg.result_mode == "probe_file":
                self.set_values(
                    {
                        "--probe-file": dlg.result_probe_file,
                        "--channel-groups": None,
                    }
                )

    def _build_batch_panel(self, root_lay: QVBoxLayout) -> None:
        box = QGroupBox("批量多文件并发队列 (Batch Multi-File / Folder Queue — 支持直接拖入)")
        box.setCheckable(True)
        box.setChecked(False)
        lay = QVBoxLayout(box)

        self.batch_list = BatchFileListWidget()
        self.batch_list.files_changed.connect(self._on_any_param_changed)
        lay.addWidget(self.batch_list)

        btn_row = QHBoxLayout()
        btn_add_files = QPushButton("添加多个文件...")
        btn_add_files.clicked.connect(self._add_batch_files)
        btn_scan_dir = QPushButton("扫描目录添加...")
        btn_scan_dir.clicked.connect(self._scan_batch_dir)
        btn_rm = QPushButton("移除选中")
        btn_rm.clicked.connect(self._remove_selected_batch)
        btn_clr = QPushButton("清空")
        btn_clr.clicked.connect(self._clear_batch)
        btn_row.addWidget(btn_add_files)
        btn_row.addWidget(btn_scan_dir)
        btn_row.addWidget(btn_rm)
        btn_row.addWidget(btn_clr)
        btn_row.addStretch(1)
        lay.addLayout(btn_row)

        if self.spec.batch_output_param:
            out_row = QHBoxLayout()
            out_row.addWidget(QLabel("批量输出总目录:"))
            self.batch_out_edit = PathDropLineEdit("")
            self.batch_out_edit.setPlaceholderText("留空则在每个输入文件同级自动建立 <stem>_<tool> 子目录")
            btn_bout = QPushButton("浏览...")
            btn_bout.clicked.connect(self._pick_batch_out)
            out_row.addWidget(self.batch_out_edit, 1)
            out_row.addWidget(btn_bout)
            lay.addLayout(out_row)

        self.batch_box = box
        root_lay.addWidget(box)

    def _add_batch_files(self) -> None:
        assert self.batch_list is not None
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "选择批量输入文件",
            str(self.spec.script_path.parent),
            "Recordings (*.plx *.rhd *.rhs *.bin *.dat);;All Files (*)",
        )
        if files:
            existing = {self.batch_list.item(i).text() for i in range(self.batch_list.count())}
            for f in files:
                if f not in existing:
                    self.batch_list.addItem(f)
                    existing.add(f)

    def _scan_batch_dir(self) -> None:
        assert self.batch_list is not None
        d = QFileDialog.getExistingDirectory(self, "选择要扫描的目录", str(self.spec.script_path.parent))
        if not d:
            return
        folder = Path(d)
        exts = {".plx", ".rhd", ".rhs"}
        found = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in exts)
        if not found:
            QMessageBox.information(self, "未找到文件", f"目录 {d} 下未找到 .plx / .rhd / .rhs 文件。")
            return
        existing = {self.batch_list.item(i).text() for i in range(self.batch_list.count())}
        for p in found:
            ps = str(p)
            if ps not in existing:
                self.batch_list.addItem(ps)
                existing.add(ps)

    def _remove_selected_batch(self) -> None:
        assert self.batch_list is not None
        for item in self.batch_list.selectedItems():
            self.batch_list.takeItem(self.batch_list.row(item))

    def _clear_batch(self) -> None:
        assert self.batch_list is not None
        self.batch_list.clear()

    def _pick_batch_out(self) -> None:
        assert self.batch_out_edit is not None
        d = QFileDialog.getExistingDirectory(self, "选择批量输出总目录", str(self.spec.script_path.parent))
        if d:
            self.batch_out_edit.setText(d)

    def _apply_filter(self) -> None:
        q = self.search_edit.text().strip().lower()
        mod_only = self.cb_modified_only.isChecked()
        for gbox, g_rows in self._groups:
            any_visible = False
            for r in g_rows:
                val = r.getter()
                is_mod = r.spec.required or (val != r.spec.default)
                match_q = (
                    not q
                    or q in r.spec.name.lower()
                    or q in r.spec.help_text.lower()
                    or q in r.spec.group.lower()
                )
                vis = match_q and (not mod_only or is_mod)
                r.label_widget.setVisible(vis)
                r.field_widget.setVisible(vis)
                if vis:
                    any_visible = True
            gbox.setVisible(any_visible)

    def _on_any_param_changed(self, *args) -> None:
        self._refresh_preview()
        if self.cb_modified_only.isChecked():
            self._apply_filter()
        self.params_changed.emit()

    def _refresh_preview(self) -> None:
        try:
            cmd = build_full_command(self.spec, self.get_values(), extra_args=self.extra_args_edit.text())
            self.preview_edit.setPlainText(" ".join(f'"{c}"' if " " in c else c for c in cmd))
        except ValueError as exc:
            self.preview_edit.setPlainText(f"[待补全必填项] {exc}")

    def _copy_preview_command(self) -> None:
        from PyQt5.QtWidgets import QApplication

        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(self.preview_edit.toPlainText())

    def get_values(self) -> dict[str, Any]:
        return {r.spec.name: r.getter() for r in self._rows}

    def set_values(self, values: dict[str, Any]) -> None:
        for r in self._rows:
            if r.spec.name in values:
                r.setter(values[r.spec.name])
        self._refresh_preview()

    def reset_defaults(self) -> None:
        for r in self._rows:
            r.setter(r.spec.default)
        self.extra_args_edit.clear()
        self._refresh_preview()

    def validate_required(self) -> tuple[bool, str]:
        vals = self.get_values()
        for r in self._rows:
            if r.spec.required:
                v = vals.get(r.spec.name)
                if v is None or (isinstance(v, str) and not v.strip()):
                    return False, f"请填写必填参数: {r.spec.name}"
        return True, ""

    def get_cli_args(self) -> list[str]:
        return build_cli_args(self.spec, self.get_values(), extra_args=self.extra_args_edit.text())

    def get_extra_args(self) -> str:
        return self.extra_args_edit.text()

    def get_batch_inputs(self) -> list[str]:
        if self.batch_list is None:
            return []
        return [self.batch_list.item(i).text().strip() for i in range(self.batch_list.count()) if self.batch_list.item(i).text().strip()]

    def get_batch_output_root(self) -> str:
        if self.batch_out_edit is None:
            return ""
        return self.batch_out_edit.text().strip()

    def _on_save_preset_dialog(self) -> None:
        p, _ = QFileDialog.getSaveFileName(self, "保存参数预设", str(self.spec.script_path.parent / f"{self.spec.id}_preset.json"), "JSON (*.json)")
        if p:
            self.save_preset_json(Path(p))

    def _on_load_preset_dialog(self) -> None:
        p, _ = QFileDialog.getOpenFileName(self, "加载参数预设", str(self.spec.script_path.parent), "JSON (*.json)")
        if p:
            self.load_preset_json(Path(p))

    def save_preset_json(self, path: Path) -> None:
        payload = {
            "script_id": self.spec.id,
            "values": self.get_values(),
            "extra_args": self.extra_args_edit.text(),
        }
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def load_preset_json(self, path: Path) -> None:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            vals = payload.get("values", payload)
            if isinstance(vals, dict):
                self.set_values(vals)
            if "extra_args" in payload:
                self.extra_args_edit.setText(str(payload["extra_args"] or ""))
