"""Interactive PyQt5 Tetrode Channel Group Editor backed by official ProbeInterface."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)


def _import_tg():
    here = Path(__file__).resolve().parent
    for cand in (here.parent, here.parents[1] / "scripts" if len(here.parents) > 1 else here.parent):
        if (cand / "tetrode_grouping.py").is_file():
            cs = str(cand)
            if cs not in sys.path:
                sys.path.insert(0, cs)
            import tetrode_grouping as tg  # type: ignore

            return tg
    from neuroflow_ephys.probes import tetrode_grouping as tg  # type: ignore

    return tg


class TetrodeGroupEditorWidget(QWidget):
    """Visual editor for default or arbitrary non-contiguous tetrode channel groups."""

    apply_channel_groups_requested = pyqtSignal(str, int)  # (groups_spec_str, index_base)
    apply_probe_file_requested = pyqtSignal(str)  # (saved_probe_path,)

    def __init__(self, *, show_apply_buttons: bool = True, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._tg = _import_tg()
        self._groups: list[list[int]] = self._tg.default_tetrode_groups(16)
        self._syncing_text = False

        from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
        from matplotlib.figure import Figure
        from matplotlib import pyplot as plt

        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans", "Arial"]
        plt.rcParams["axes.unicode_minus"] = False

        root = QVBoxLayout(self)

        # Top mode & array parameters
        cfg_box = QGroupBox("Tetrode 通道编组模式与阵列参数 (Channel Grouping Mode)")
        cfg_lay = QHBoxLayout(cfg_box)

        self.rb_default = QRadioButton("默认连续分组 (0,1,2,3 | 4,5,6,7 ...)")
        self.rb_custom = QRadioButton("自定义自由分组 (例如 1,2,4,5)")
        self.rb_default.setChecked(True)
        self.rb_default.toggled.connect(self._on_mode_toggled)

        cfg_lay.addWidget(self.rb_default)
        cfg_lay.addWidget(self.rb_custom)
        cfg_lay.addSpacing(12)

        cfg_lay.addWidget(QLabel("总通道数:"))
        self.sp_nch = QSpinBox()
        self.sp_nch.setRange(4, 256)
        self.sp_nch.setSingleStep(4)
        self.sp_nch.setValue(16)
        self.sp_nch.valueChanged.connect(self._on_nch_or_base_changed)
        cfg_lay.addWidget(self.sp_nch)

        cfg_lay.addWidget(QLabel("编号显示:"))
        self.cb_base = QComboBox()
        self.cb_base.addItem("0-based (0..N-1)", 0)
        self.cb_base.addItem("1-based (PLX 1..N)", 1)
        self.cb_base.currentIndexChanged.connect(self._on_nch_or_base_changed)
        cfg_lay.addWidget(self.cb_base)

        cfg_lay.addWidget(QLabel("丝间距(um):"))
        self.sp_pitch = QDoubleSpinBox()
        self.sp_pitch.setRange(5.0, 200.0)
        self.sp_pitch.setValue(25.0)
        self.sp_pitch.valueChanged.connect(self._redraw_canvas)
        cfg_lay.addWidget(self.sp_pitch)
        cfg_lay.addStretch(1)
        root.addWidget(cfg_box)

        # Main 3-column splitter: Unassigned pool | Group table | Live 2D Probe Plot
        split = QSplitter(Qt.Horizontal)

        # Left: Unassigned channels
        left_box = QGroupBox("未分配通道池 (多选后点击编组)")
        left_lay = QVBoxLayout(left_box)
        self.pool_list = QListWidget()
        self.pool_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        left_lay.addWidget(self.pool_list, 1)

        mid_btns = QHBoxLayout()
        self.btn_make_grp = QPushButton("编为新 Tetrode →")
        self.btn_make_grp.clicked.connect(self._on_make_group_from_selection)
        self.btn_auto_fill = QPushButton("自动补齐剩余")
        self.btn_auto_fill.clicked.connect(self._on_auto_fill_remaining)
        mid_btns.addWidget(self.btn_make_grp)
        mid_btns.addWidget(self.btn_auto_fill)
        left_lay.addLayout(mid_btns)
        split.addWidget(left_box)

        # Center: Group table + text editor
        cen_box = QGroupBox("已定义 Tetrode 分组 (支持点击与文本双向同步)")
        cen_lay = QVBoxLayout(cen_box)
        self.grp_table = QTableWidget(0, 4)
        self.grp_table.setHorizontalHeaderLabels(["Tetrode", "线数", "0-based 通道", "1-based (PLX)"])
        self.grp_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.grp_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.grp_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.grp_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        cen_lay.addWidget(self.grp_table, 1)

        tbl_btns = QHBoxLayout()
        self.btn_del_grp = QPushButton("← 解散选中组")
        self.btn_del_grp.clicked.connect(self._on_remove_selected_group)
        self.btn_up = QPushButton("上移")
        self.btn_up.clicked.connect(lambda: self._move_group(-1))
        self.btn_down = QPushButton("下移")
        self.btn_down.clicked.connect(lambda: self._move_group(1))
        self.btn_reset_def = QPushButton("恢复默认连续")
        self.btn_reset_def.clicked.connect(self._reset_to_default)
        for b in (self.btn_del_grp, self.btn_up, self.btn_down, self.btn_reset_def):
            tbl_btns.addWidget(b)
        cen_lay.addLayout(tbl_btns)

        txt_row = QHBoxLayout()
        txt_row.addWidget(QLabel("快速文本:"))
        self.text_edit = QLineEdit()
        self.text_edit.setPlaceholderText("例如: 1,2,4,5; 0,3,6,7 (分号分隔组，随上面编号基数解析)")
        self.text_edit.textChanged.connect(self._on_text_edited)
        txt_row.addWidget(self.text_edit, 1)
        cen_lay.addLayout(txt_row)

        self.lbl_status = QLabel("状态: 就绪")
        self.lbl_status.setStyleSheet("color: #16a34a; font-weight: bold;")
        cen_lay.addWidget(self.lbl_status)
        split.addWidget(cen_box)

        # Right: Live 2D Probe Preview
        right_box = QGroupBox("2D 探针布局实时核验 (官方 ProbeInterface)")
        r_lay = QVBoxLayout(right_box)
        self.fig = Figure(figsize=(4.4, 4.2), dpi=100)
        self.canvas = FigureCanvasQTAgg(self.fig)
        r_lay.addWidget(self.canvas, 1)
        split.addWidget(right_box)
        split.setSizes([230, 420, 360])
        root.addWidget(split, 1)

        # Bottom file I/O and Apply buttons
        bot = QHBoxLayout()
        btn_import = QPushButton("导入官方 .json / .prb...")
        btn_import.clicked.connect(self._on_import_probe)
        btn_export = QPushButton("保存为官方 .json / .prb...")
        btn_export.clicked.connect(self._on_export_probe)
        bot.addWidget(btn_import)
        bot.addWidget(btn_export)
        bot.addStretch(1)

        if show_apply_buttons:
            btn_apply_cg = QPushButton("应用为 --channel-groups")
            btn_apply_cg.setObjectName("PrimaryBtn")
            btn_apply_cg.clicked.connect(self._on_apply_channel_groups)
            btn_apply_pf = QPushButton("保存并应用为 --probe-file")
            btn_apply_pf.clicked.connect(self._on_save_and_apply_probe_file)
            bot.addWidget(btn_apply_cg)
            bot.addWidget(btn_apply_pf)
        root.addLayout(bot)

        self._refresh_all_views()
        self._update_edit_enabled()

    @property
    def index_base(self) -> int:
        return int(self.cb_base.currentData() or 0)

    def is_default_mode(self) -> bool:
        return self.rb_default.isChecked()

    def get_groups_0based(self) -> list[list[int]]:
        return [list(g) for g in self._groups]

    def get_formatted_spec(self) -> str:
        return self._tg.format_channel_groups_spec(self._groups, index_base=self.index_base)

    def load_spec_string(self, spec: str, *, index_base: int = 0) -> None:
        idx = self.cb_base.findData(int(index_base))
        if idx >= 0:
            self.cb_base.setCurrentIndex(idx)
        if spec.strip():
            groups = self._tg.parse_channel_groups_spec(spec, index_base=int(index_base), min_group_size=2)
            max_ch = max((c for g in groups for c in g), default=15)
            needed = max(int(self.sp_nch.value()), ((max_ch // 4) + 1) * 4)
            self.sp_nch.blockSignals(True)
            self.sp_nch.setValue(needed)
            self.sp_nch.blockSignals(False)
            self._groups = groups
            self.rb_custom.setChecked(True)
        else:
            self.rb_default.setChecked(True)
            self._reset_to_default()
        self._refresh_all_views()

    def load_probe_file(self, path: Path) -> None:
        pg = self._tg.load_probegroup_from_file(path)
        groups = self._tg.extract_tetrode_groups_from_probegroup(pg)
        max_ch = max((c for g in groups for c in g), default=15)
        needed = max(int(self.sp_nch.value()), ((max_ch // 4) + 1) * 4)
        self.sp_nch.blockSignals(True)
        self.sp_nch.setValue(needed)
        self.sp_nch.blockSignals(False)
        self._groups = groups
        self.rb_custom.setChecked(True)
        self._refresh_all_views()
        self.lbl_status.setText(f"状态: 已导入 {path.name} ({len(groups)} 组)")
        self.lbl_status.setStyleSheet("color: #16a34a; font-weight: bold;")

    def _on_mode_toggled(self) -> None:
        if self.rb_default.isChecked():
            n_ch = int(self.sp_nch.value())
            if n_ch % 4 != 0:
                n_ch = ((n_ch + 3) // 4) * 4
                self.sp_nch.setValue(n_ch)
            self._groups = self._tg.default_tetrode_groups(n_ch)
            self._refresh_all_views()
        self._update_edit_enabled()

    def _update_edit_enabled(self) -> None:
        custom = self.rb_custom.isChecked()
        for w in (self.pool_list, self.btn_make_grp, self.btn_auto_fill, self.btn_del_grp, self.btn_up, self.btn_down, self.text_edit):
            w.setEnabled(custom)

    def _on_nch_or_base_changed(self) -> None:
        n_ch = int(self.sp_nch.value())
        if self.rb_default.isChecked():
            if n_ch % 4 == 0:
                self._groups = self._tg.default_tetrode_groups(n_ch)
        else:
            # Drop out-of-range channels cleanly
            self._groups = [sorted(c for c in g if 0 <= c < n_ch) for g in self._groups]
            self._groups = [g for g in self._groups if len(g) >= 2]
        self._refresh_all_views()

    def _reset_to_default(self) -> None:
        n_ch = int(self.sp_nch.value())
        if n_ch % 4 != 0:
            n_ch = ((n_ch + 3) // 4) * 4
            self.sp_nch.setValue(n_ch)
        self._groups = self._tg.default_tetrode_groups(n_ch)
        self._refresh_all_views()

    def _on_make_group_from_selection(self) -> None:
        items = self.pool_list.selectedItems()
        chans = sorted(int(it.data(Qt.UserRole)) for it in items)
        if len(chans) < 2 or len(chans) > 4:
            QMessageBox.warning(self, "通道数无效", f"请选择 2~4 个通道组成一个 Tetrode（当前选择了 {len(chans)} 个）。")
            return
        self.rb_custom.setChecked(True)
        self._groups.append(chans)
        self._refresh_all_views()

    def _on_auto_fill_remaining(self) -> None:
        used = {c for g in self._groups for c in g}
        rem = [c for c in range(int(self.sp_nch.value())) if c not in used]
        if len(rem) < 2:
            return
        self.rb_custom.setChecked(True)
        for i in range(0, len(rem), 4):
            chunk = rem[i : i + 4]
            if len(chunk) >= 2:
                self._groups.append(sorted(chunk))
        self._refresh_all_views()

    def _on_remove_selected_group(self) -> None:
        sel = self.grp_table.selectedItems()
        if not sel:
            return
        rows = sorted({it.row() for it in sel}, reverse=True)
        self.rb_custom.setChecked(True)
        for r in rows:
            if 0 <= r < len(self._groups):
                self._groups.pop(r)
        self._refresh_all_views()

    def _move_group(self, delta: int) -> None:
        sel = self.grp_table.selectedItems()
        if not sel:
            return
        r = sel[0].row()
        nr = r + delta
        if 0 <= r < len(self._groups) and 0 <= nr < len(self._groups):
            self._groups[r], self._groups[nr] = self._groups[nr], self._groups[r]
            self._refresh_all_views()
            self.grp_table.selectRow(nr)

    def _on_text_edited(self, txt: str) -> None:
        if self._syncing_text or not self.rb_custom.isChecked():
            return
        if not txt.strip():
            self._groups = []
            self._refresh_pool_and_table(update_text=False)
            self.lbl_status.setText("状态: 请至少定义一个包含 2~4 根通道的分组")
            self.lbl_status.setStyleSheet("color: #d97706; font-weight: bold;")
            return
        try:
            parsed = self._tg.parse_channel_groups_spec(
                txt,
                index_base=self.index_base,
                n_channels=int(self.sp_nch.value()),
                min_group_size=2,
                max_group_size=4,
            )
            self._groups = parsed
            self._refresh_pool_and_table(update_text=False)
            self._redraw_canvas()
            self.lbl_status.setText(f"状态: 校验通过 ({len(parsed)} 个 Tetrode)")
            self.lbl_status.setStyleSheet("color: #16a34a; font-weight: bold;")
        except ValueError as exc:
            self.lbl_status.setText(f"分组冲突/错误: {exc}")
            self.lbl_status.setStyleSheet("color: #dc2626; font-weight: bold;")

    def _refresh_all_views(self) -> None:
        self._refresh_pool_and_table(update_text=True)
        self._redraw_canvas()
        self.lbl_status.setText(f"状态: 校验通过 ({len(self._groups)} 个 Tetrode)")
        self.lbl_status.setStyleSheet("color: #16a34a; font-weight: bold;")

    def _refresh_pool_and_table(self, *, update_text: bool) -> None:
        n_ch = int(self.sp_nch.value())
        used = {c for g in self._groups for c in g}

        self.pool_list.clear()
        for c in range(n_ch):
            if c not in used:
                lbl = f"PLX #{c + 1} (ch {c})" if self.index_base == 1 else f"ch {c} (PLX #{c + 1})"
                it = QListWidgetItem(lbl)
                it.setData(Qt.UserRole, c)
                self.pool_list.addItem(it)

        self.grp_table.setRowCount(len(self._groups))
        for r, grp in enumerate(self._groups):
            self.grp_table.setItem(r, 0, QTableWidgetItem(f"Tetrode {r + 1}"))
            self.grp_table.setItem(r, 1, QTableWidgetItem(str(len(grp))))
            self.grp_table.setItem(r, 2, QTableWidgetItem(", ".join(str(c) for c in grp)))
            self.grp_table.setItem(r, 3, QTableWidgetItem(", ".join(str(c + 1) for c in grp)))

        if update_text:
            self._syncing_text = True
            self.text_edit.setText(self.get_formatted_spec())
            self._syncing_text = False

    def _redraw_canvas(self) -> None:
        self.fig.clear()
        ax = self.fig.add_subplot(1, 1, 1)
        if not self._groups:
            ax.text(0.5, 0.5, "暂无分组", ha="center", va="center", transform=ax.transAxes)
            self.canvas.draw_idle()
            return
        pg = self._tg.build_tetrode_probegroup(
            self._groups,
            pitch=float(self.sp_pitch.value()),
            inter_tetrode_spacing=300.0,
        )
        import matplotlib

        cmap = matplotlib.colormaps["tab20"]
        for g_idx, pr in enumerate(pg.probes):
            pos = pr.contact_positions
            devs = pr.device_channel_indices
            color = cmap(g_idx % 20)
            ax.scatter(pos[:, 0], pos[:, 1], color=[color], s=140, edgecolors="#0f172a", linewidths=0.8)
            for (x, y), ch in zip(pos, devs):
                disp = int(ch) + self.index_base
                ax.text(x, y, str(disp), fontsize=7.5, ha="center", va="center", color="white", fontweight="bold")
            ax.text(float(pos[:, 0].max()) + 12.0, float(pos[:, 1].mean()), f"T{g_idx + 1}", fontsize=8, va="center", color="#334155")
        ax.set_title(f"{len(self._groups)} Tetrodes ({'1-based PLX' if self.index_base == 1 else '0-based Phy'})", fontsize=9.5)
        ax.set_xlabel("X (um)")
        ax.set_ylabel("Y (um)")
        ax.set_aspect("equal", adjustable="datalim")
        ax.margins(0.18)
        self.fig.tight_layout()
        self.canvas.draw_idle()

    def _on_import_probe(self) -> None:
        p, _ = QFileDialog.getOpenFileName(self, "导入官方 ProbeInterface 文件", str(Path.cwd()), "Probe Files (*.json *.prb);;All (*)")
        if p:
            try:
                self.load_probe_file(Path(p))
            except Exception as exc:
                QMessageBox.critical(self, "导入失败", f"{type(exc).__name__}: {exc}")

    def _save_probe_dialog(self) -> Path | None:
        if not self._groups:
            QMessageBox.warning(self, "分组为空", "请至少保留一个 Tetrode 分组后再保存。")
            return None
        p, _ = QFileDialog.getSaveFileName(
            self,
            "保存为官方 ProbeInterface 文件",
            str(Path.cwd() / "custom_tetrodes.json"),
            "ProbeInterface JSON (*.json);;PRB (*.prb)",
        )
        if not p:
            return None
        pg = self._tg.build_tetrode_probegroup(self._groups, pitch=float(self.sp_pitch.value()), inter_tetrode_spacing=300.0)
        return self._tg.save_tetrode_probegroup(pg, Path(p))

    def _on_export_probe(self) -> None:
        saved = self._save_probe_dialog()
        if saved is not None:
            QMessageBox.information(self, "保存成功", f"已保存官方 ProbeInterface 文件:\n{saved}")

    def _on_apply_channel_groups(self) -> None:
        if not self._groups:
            QMessageBox.warning(self, "分组为空", "请至少定义一个 Tetrode 分组。")
            return
        spec_str = "" if self.is_default_mode() else self.get_formatted_spec()
        self.apply_channel_groups_requested.emit(spec_str, self.index_base)

    def _on_save_and_apply_probe_file(self) -> None:
        saved = self._save_probe_dialog()
        if saved is not None:
            self.apply_probe_file_requested.emit(str(saved))


class TetrodeGroupEditorDialog(QDialog):
    """Modal dialog wrapper around `TetrodeGroupEditorWidget` launched from `ScriptParamForm`."""

    def __init__(self, *, initial_spec: str = "", index_base: int = 0, probe_file: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("自定义 Tetrode 通道分组编辑器 (Official ProbeInterface)")
        self.resize(1060, 620)
        self.result_mode: str | None = None  # "channel_groups" | "probe_file"
        self.result_channel_groups: str = ""
        self.result_index_base: int = index_base
        self.result_probe_file: str = ""

        lay = QVBoxLayout(self)
        self.editor = TetrodeGroupEditorWidget(show_apply_buttons=True, parent=self)
        if probe_file and Path(probe_file).is_file():
            try:
                self.editor.load_probe_file(Path(probe_file))
            except Exception:
                pass
        elif initial_spec.strip():
            try:
                self.editor.load_spec_string(initial_spec, index_base=index_base)
            except Exception:
                pass

        self.editor.apply_channel_groups_requested.connect(self._on_apply_cg)
        self.editor.apply_probe_file_requested.connect(self._on_apply_pf)
        lay.addWidget(self.editor, 1)

    def _on_apply_cg(self, spec: str, base: int) -> None:
        self.result_mode = "channel_groups"
        self.result_channel_groups = spec
        self.result_index_base = base
        self.accept()

    def _on_apply_pf(self, path_str: str) -> None:
        self.result_mode = "probe_file"
        self.result_probe_file = path_str
        self.accept()
