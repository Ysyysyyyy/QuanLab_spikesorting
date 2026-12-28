"""Main 4-Tab PyQt5 Desktop Workbench Window for In-Vivo Electrophysiology Suite."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QColor, QFont
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .job_manager import JOB_CANCELLED, JOB_DONE, JOB_FAILED, JOB_QUEUED, JOB_RUNNING, JobQueueManager
from .param_form import ScriptParamForm
from .spec_loader import ScriptSpec, build_batch_jobs, discover_all_script_specs, resolve_scripts_root
from .tetrode_group_editor import TetrodeGroupEditorWidget
from .visualizers import ProbeAndFilePreviewWidget, SortingQCVisualizerWidget

_SETTINGS_PATH = Path.home() / ".phy" / "invivo_gui_settings.json"

_APP_QSS = """
QMainWindow, QWidget {
    font-family: "Microsoft YaHei", "Segoe UI", sans-serif;
    font-size: 12px;
}
QGroupBox {
    font-weight: bold;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    margin-top: 10px;
    padding-top: 8px;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
    color: #0f172a;
}
QPushButton {
    padding: 5px 12px;
    border: 1px solid #cbd5e1;
    border-radius: 4px;
    background: #ffffff;
}
QPushButton:hover {
    background: #f1f5f9;
}
QPushButton#PrimaryBtn {
    background: #2563eb;
    color: #ffffff;
    border-color: #1d4ed8;
    font-weight: bold;
}
QPushButton#PrimaryBtn:hover {
    background: #1d4ed8;
}
QPushButton#DangerBtn {
    background: #dc2626;
    color: #ffffff;
    border-color: #b91c1c;
}
"""


def _open_folder_native(path: Path) -> None:
    import subprocess

    if os.name == "nt":
        os.startfile(str(path))  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)])


class InVivoWorkbenchWindow(QMainWindow):
    """Unified full-parameter, multi-task concurrent GUI + QC visualizer workbench."""

    def __init__(self, scripts_root: Path | None = None, initial_phy_dir: Path | None = None) -> None:
        super().__init__()
        self.scripts_root = resolve_scripts_root(scripts_root)
        self.specs: list[ScriptSpec] = discover_all_script_specs(self.scripts_root)
        self.spec_by_id: dict[str, ScriptSpec] = {s.id: s for s in self.specs}
        self._forms: dict[str, ScriptParamForm] = {}
        self._active_script_id: str | None = None
        self._selected_log_job_id: int | None = None

        self.setWindowTitle("In-Vivo Electrophysiology Workbench (多通道在体电生理一站式工作台)")
        self.resize(1380, 880)
        self.setStyleSheet(_APP_QSS)

        settings = self._load_settings()
        max_conc = int(settings.get("max_concurrent", 2))
        auto_cap = bool(settings.get("auto_thread_cap", True))
        self.job_manager = JobQueueManager(max_concurrent=max_conc, auto_thread_cap=auto_cap, parent=self)
        self.job_manager.job_added.connect(self._on_job_added)
        self.job_manager.job_updated.connect(self._on_job_updated)
        self.job_manager.job_log.connect(self._on_job_log)
        self.job_manager.queue_summary_changed.connect(self._on_queue_summary)

        central = QWidget()
        self.setCentralWidget(central)
        main_lay = QHBoxLayout(central)
        splitter = QSplitter(Qt.Horizontal)

        # --- Left Navigation Sidebar ---
        nav_host = QWidget()
        nav_lay = QVBoxLayout(nav_host)
        nav_lay.setContentsMargins(4, 4, 4, 4)
        nav_title = QLabel("<b>工具箱导航 (All 12 Tools)</b>")
        nav_lay.addWidget(nav_title)

        self.nav_tree = QTreeWidget()
        self.nav_tree.setHeaderHidden(True)
        self.nav_tree.currentItemChanged.connect(self._on_nav_item_changed)
        self._populate_nav_tree()
        nav_lay.addWidget(self.nav_tree, 1)

        btn_install = QPushButton("一键安装/更新 Phy 插件")
        btn_install.clicked.connect(self._run_install_plugins)
        nav_lay.addWidget(btn_install)
        splitter.addWidget(nav_host)

        # --- Right 4-Tab Workspace ---
        self.tabs = QTabWidget()
        splitter.addWidget(self.tabs)
        splitter.setSizes([290, 1070])
        main_lay.addWidget(splitter, 1)

        # Tab 1: Configure & Batch
        tab1 = QWidget()
        t1_lay = QVBoxLayout(tab1)
        self.form_stack = QStackedWidget()
        for spec in self.specs:
            frm = ScriptParamForm(spec)
            self._forms[spec.id] = frm
            self.form_stack.addWidget(frm)
        t1_lay.addWidget(self.form_stack, 1)

        act_bar = QHBoxLayout()
        self.btn_run_single = QPushButton("立即加入队列运行 (Enqueue & Run)")
        self.btn_run_single.setObjectName("PrimaryBtn")
        self.btn_run_single.clicked.connect(self._on_enqueue_single)

        self.btn_run_batch = QPushButton("批量提交多文件到并发队列 (Batch Enqueue)")
        self.btn_run_batch.clicked.connect(self._on_enqueue_batch)

        btn_sync_probe = QPushButton("预览当前探针布局 →")
        btn_sync_probe.clicked.connect(self._sync_probe_preview)

        act_bar.addWidget(self.btn_run_single)
        act_bar.addWidget(self.btn_run_batch)
        act_bar.addWidget(btn_sync_probe)
        act_bar.addStretch(1)
        t1_lay.addLayout(act_bar)
        self.tabs.addTab(tab1, "1. 参数配置与批量提交")

        # Tab 2: Concurrent Queue & Streaming Logs
        tab2 = QWidget()
        self._build_queue_tab(tab2)
        self.tabs.addTab(tab2, "2. 并发任务队列与实时日志 (0)")

        # Tab 3: Sorting QC Visualizer
        self.qc_widget = SortingQCVisualizerWidget()
        self.qc_widget.open_in_phy_requested.connect(self._launch_phy_for_dir)
        self.qc_widget.export_results_requested.connect(self._jump_to_export_for_dir)
        self.tabs.addTab(self.qc_widget, "3. 分选结果 QC 可视化")

        # Tab 4: Probe Group Editor & PLX Inspector
        tab4_tabs = QTabWidget()
        self.group_editor = TetrodeGroupEditorWidget(show_apply_buttons=True)
        self.group_editor.apply_channel_groups_requested.connect(self._apply_channel_groups_to_form)
        self.group_editor.apply_probe_file_requested.connect(self._apply_probe_file_to_form)
        self.probe_widget = ProbeAndFilePreviewWidget()
        tab4_tabs.addTab(self.group_editor, "自定义 Tetrode 通道分组编辑器")
        tab4_tabs.addTab(self.probe_widget, "2D 探针预览与 .plx 录前体检")
        self.tabs.addTab(tab4_tabs, "4. 通道分组与 .plx 体检")

        # Select last or first tool
        last_id = settings.get("last_script_id")
        if last_id in self._forms:
            self.select_script(last_id)
        elif self.specs:
            self.select_script(self.specs[0].id)

        if initial_phy_dir is not None:
            self.qc_widget.load_folder(initial_phy_dir)
            self.tabs.setCurrentIndex(2)

        # System CPU / RAM Monitor Timer
        self._sys_timer = QTimer(self)
        self._sys_timer.timeout.connect(self._update_sys_meters)
        self._sys_timer.start(1500)
        self._update_sys_meters()
        self.statusBar().showMessage(f"就绪 | 脚本根目录: {self.scripts_root}")

    def _populate_nav_tree(self) -> None:
        cat_nodes: dict[str, QTreeWidgetItem] = {}
        for spec in self.specs:
            parent_item = cat_nodes.get(spec.category)
            if parent_item is None:
                parent_item = QTreeWidgetItem([spec.category])
                parent_item.setFlags(parent_item.flags() & ~Qt.ItemIsSelectable)
                self.nav_tree.addTopLevelItem(parent_item)
                parent_item.setExpanded(True)
                cat_nodes[spec.category] = parent_item
            child = QTreeWidgetItem([spec.display_name])
            child.setData(0, Qt.UserRole, spec.id)
            child.setToolTip(0, f"{spec.script_filename}\n{spec.subtitle}")
            parent_item.addChild(child)

    def select_script(self, script_id: str) -> None:
        if script_id not in self._forms:
            return
        self._active_script_id = script_id
        self.form_stack.setCurrentWidget(self._forms[script_id])
        spec = self.spec_by_id[script_id]
        self.btn_run_batch.setEnabled(spec.supports_batch)
        # Sync tree selection
        for i in range(self.nav_tree.topLevelItemCount()):
            top = self.nav_tree.topLevelItem(i)
            for j in range(top.childCount()):
                ch = top.child(j)
                if ch.data(0, Qt.UserRole) == script_id:
                    self.nav_tree.setCurrentItem(ch)
                    return

    def _on_nav_item_changed(self, cur: QTreeWidgetItem | None, _prev) -> None:
        if cur is None:
            return
        sid = cur.data(0, Qt.UserRole)
        if sid and sid in self._forms:
            self.select_script(sid)
            self.tabs.setCurrentIndex(0)

    def _build_queue_tab(self, tab: QWidget) -> None:
        lay = QVBoxLayout(tab)

        # Concurrency + Resource Bar
        top = QHBoxLayout()
        top.addWidget(QLabel("最大并发任务数:"))
        self.sp_conc = QSpinBox()
        self.sp_conc.setRange(1, max(2, os.cpu_count() or 8))
        self.sp_conc.setValue(self.job_manager.max_concurrent)
        self.sp_conc.valueChanged.connect(self.job_manager.set_max_concurrent)
        top.addWidget(self.sp_conc)

        self.cb_cap_threads = QCheckBox("并发时自动限制单任务 BLAS/OMP 线程 (防 CPU 过载)")
        self.cb_cap_threads.setChecked(self.job_manager.auto_thread_cap)
        self.cb_cap_threads.toggled.connect(self.job_manager.set_auto_thread_cap)
        top.addWidget(self.cb_cap_threads)
        top.addStretch(1)

        top.addWidget(QLabel("CPU:"))
        self.pb_cpu = QProgressBar()
        self.pb_cpu.setFixedWidth(110)
        top.addWidget(self.pb_cpu)
        top.addWidget(QLabel("RAM:"))
        self.pb_ram = QProgressBar()
        self.pb_ram.setFixedWidth(130)
        top.addWidget(self.pb_ram)
        lay.addLayout(top)

        # Splitter: Job Table + Log Viewer
        vsplit = QSplitter(Qt.Vertical)
        tbl_host = QWidget()
        tbl_lay = QVBoxLayout(tbl_host)
        tbl_lay.setContentsMargins(0, 0, 0, 0)

        self.job_table = QTableWidget(0, 6)
        self.job_table.setHorizontalHeaderLabels(["ID", "任务名称", "状态", "进度 / 提示", "耗时", "输出目录"])
        self.job_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.job_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.job_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.job_table.horizontalHeader().setSectionResizeMode(5, QHeaderView.Stretch)
        self.job_table.itemSelectionChanged.connect(self._on_job_row_selected)
        tbl_lay.addWidget(self.job_table, 1)

        jbtn = QHBoxLayout()
        btn_stop = QPushButton("停止选中")
        btn_stop.setObjectName("DangerBtn")
        btn_stop.clicked.connect(self._stop_selected_job)
        btn_stop_all = QPushButton("全部停止")
        btn_stop_all.clicked.connect(self.job_manager.cancel_all)
        btn_retry = QPushButton("重试选中")
        btn_retry.clicked.connect(self._retry_selected_job)
        btn_open_out = QPushButton("打开输出目录")
        btn_open_out.clicked.connect(self._open_selected_output)
        btn_phy = QPushButton("启动 Phy 精修")
        btn_phy.clicked.connect(self._launch_phy_from_selected_job)
        btn_qc = QPushButton("一键 QC 可视化")
        btn_qc.clicked.connect(self._visualize_selected_job)
        btn_clear = QPushButton("清理已完成")
        btn_clear.clicked.connect(self._clear_finished_jobs)
        for b in (btn_stop, btn_stop_all, btn_retry, btn_open_out, btn_phy, btn_qc, btn_clear):
            jbtn.addWidget(b)
        jbtn.addStretch(1)
        tbl_lay.addLayout(jbtn)
        vsplit.addWidget(tbl_host)

        log_host = QWidget()
        log_lay = QVBoxLayout(log_host)
        log_lay.setContentsMargins(0, 0, 0, 0)
        lhdr = QHBoxLayout()
        self.lbl_log_title = QLabel("<b>实时输出日志</b> (点击上方任务查看)")
        btn_export_log = QPushButton("导出日志...")
        btn_export_log.clicked.connect(self._export_selected_log)
        lhdr.addWidget(self.lbl_log_title)
        lhdr.addStretch(1)
        lhdr.addWidget(btn_export_log)
        log_lay.addLayout(lhdr)

        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setFont(QFont("Consolas", 9))
        self.log_view.setStyleSheet("QPlainTextEdit { background: #0f172a; color: #e2e8f0; }")
        log_lay.addWidget(self.log_view, 1)
        vsplit.addWidget(log_host)
        vsplit.setSizes([280, 340])

        lay.addWidget(vsplit, 1)

    def _update_sys_meters(self) -> None:
        try:
            import psutil

            cpu = int(psutil.cpu_percent(interval=None))
            vm = psutil.virtual_memory()
            self.pb_cpu.setValue(cpu)
            self.pb_cpu.setFormat(f"{cpu}%")
            self.pb_ram.setValue(int(vm.percent))
            self.pb_ram.setFormat(f"{vm.used / (1024**3):.1f}/{vm.total / (1024**3):.0f} GB")
        except Exception:
            pass
        # Refresh running elapsed times
        for r in range(self.job_table.rowCount()):
            id_item = self.job_table.item(r, 0)
            if id_item is None:
                continue
            rec = self.job_manager.get_job(int(id_item.text()))
            if rec is not None and rec.status == JOB_RUNNING:
                self.job_table.item(r, 4).setText(f"{rec.elapsed_sec:.1f} s")

    def _current_form(self) -> ScriptParamForm | None:
        if self._active_script_id is None:
            return None
        return self._forms.get(self._active_script_id)

    def _on_enqueue_single(self) -> None:
        frm = self._current_form()
        if frm is None:
            return
        ok, msg = frm.validate_required()
        if not ok:
            QMessageBox.warning(self, "参数不完整", msg)
            return
        vals = frm.get_values()
        argv = frm.get_cli_args()
        in_p = str(vals.get(frm.spec.batch_input_param or "", "") or "")
        out_p = str(vals.get(frm.spec.batch_output_param or "", "") or "")
        title = f"{frm.spec.id}" + (f" | {Path(in_p).name}" if in_p else "")
        jid = self.job_manager.enqueue(
            title=title,
            script_id=frm.spec.id,
            script_path=frm.spec.script_path,
            argv=argv,
            input_path=in_p,
            output_dir=out_p,
            interactive_gui=frm.spec.interactive_gui,
        )
        self.tabs.setCurrentIndex(1)
        self._select_job_in_table(jid)

    def _on_enqueue_batch(self) -> None:
        frm = self._current_form()
        if frm is None or not frm.spec.supports_batch:
            return
        inputs = frm.get_batch_inputs()
        if not inputs:
            QMessageBox.warning(self, "批量列表为空", "请先在批量多文件列表中添加或拖入至少一个文件/目录。")
            return
        jobs = build_batch_jobs(
            frm.spec,
            inputs,
            frm.get_batch_output_root() or None,
            frm.get_values(),
            extra_args=frm.get_extra_args(),
        )
        last_jid = None
        for title, jvals, argv in jobs:
            in_p = str(jvals.get(frm.spec.batch_input_param or "", "") or "")
            out_p = str(jvals.get(frm.spec.batch_output_param or "", "") or "")
            last_jid = self.job_manager.enqueue(
                title=title,
                script_id=frm.spec.id,
                script_path=frm.spec.script_path,
                argv=argv,
                input_path=in_p,
                output_dir=out_p,
                interactive_gui=frm.spec.interactive_gui,
            )
        self.tabs.setCurrentIndex(1)
        if last_jid is not None:
            self._select_job_in_table(last_jid)

    def _run_install_plugins(self) -> None:
        if "install_phy_plugins" not in self.spec_by_id:
            QMessageBox.warning(self, "未找到脚本", "未找到 install_phy_plugins.py。")
            return
        spec = self.spec_by_id["install_phy_plugins"]
        jid = self.job_manager.enqueue(
            title="install_phy_plugins",
            script_id=spec.id,
            script_path=spec.script_path,
            argv=[],
        )
        self.tabs.setCurrentIndex(1)
        self._select_job_in_table(jid)

    def _sync_probe_preview(self) -> None:
        frm = self._current_form()
        if frm is not None:
            self.probe_widget.sync_from_form_values(frm.spec.id, frm.get_values())
        self.tabs.setCurrentIndex(3)

    def _apply_channel_groups_to_form(self, spec: str, index_base: int) -> None:
        frm = self._current_form()
        if frm is not None:
            frm.set_values(
                {
                    "--channel-groups": spec or None,
                    "--channel-index-base": index_base,
                    "--probe-file": None,
                }
            )
            self.tabs.setCurrentIndex(0)

    def _apply_probe_file_to_form(self, probe_path: str) -> None:
        frm = self._current_form()
        if frm is not None:
            frm.set_values({"--probe-file": probe_path, "--channel-groups": None})
            self.tabs.setCurrentIndex(0)

    def _on_job_added(self, job_id: int) -> None:
        rec = self.job_manager.get_job(job_id)
        if rec is None:
            return
        row = self.job_table.rowCount()
        self.job_table.insertRow(row)
        self.job_table.setItem(row, 0, QTableWidgetItem(str(rec.job_id)))
        self.job_table.setItem(row, 1, QTableWidgetItem(rec.title))
        self.job_table.setItem(row, 2, QTableWidgetItem(rec.status))
        self.job_table.setItem(row, 3, QTableWidgetItem(rec.progress_hint))
        self.job_table.setItem(row, 4, QTableWidgetItem("0.0 s"))
        self.job_table.setItem(row, 5, QTableWidgetItem(rec.output_dir))
        self._style_status_cell(row, rec.status)

    def _on_job_updated(self, job_id: int) -> None:
        rec = self.job_manager.get_job(job_id)
        if rec is None:
            return
        for row in range(self.job_table.rowCount()):
            if int(self.job_table.item(row, 0).text()) == job_id:
                self.job_table.item(row, 2).setText(rec.status)
                self.job_table.item(row, 3).setText(rec.progress_hint)
                self.job_table.item(row, 4).setText(f"{rec.elapsed_sec:.1f} s")
                self._style_status_cell(row, rec.status)
                break

    @staticmethod
    def _status_color(status: str) -> QColor:
        return {
            JOB_QUEUED: QColor("#64748b"),
            JOB_RUNNING: QColor("#2563eb"),
            JOB_DONE: QColor("#16a34a"),
            JOB_FAILED: QColor("#dc2626"),
            JOB_CANCELLED: QColor("#d97706"),
        }.get(status, QColor("#0f172a"))

    def _style_status_cell(self, row: int, status: str) -> None:
        it = self.job_table.item(row, 2)
        if it is not None:
            it.setForeground(self._status_color(status))

    def _on_job_log(self, job_id: int, line: str) -> None:
        if self._selected_log_job_id == job_id:
            self.log_view.appendPlainText(line)

    def _on_queue_summary(self, queued: int, running: int, finished: int) -> None:
        self.tabs.setTabText(1, f"2. 并发任务队列与实时日志 (运行:{running} 排队:{queued} 完成:{finished})")

    def _select_job_in_table(self, job_id: int) -> None:
        for row in range(self.job_table.rowCount()):
            if int(self.job_table.item(row, 0).text()) == job_id:
                self.job_table.selectRow(row)
                return

    def _selected_job_id(self) -> int | None:
        sel = self.job_table.selectedItems()
        if not sel:
            return None
        return int(self.job_table.item(sel[0].row(), 0).text())

    def _on_job_row_selected(self) -> None:
        jid = self._selected_job_id()
        self._selected_log_job_id = jid
        if jid is None:
            return
        rec = self.job_manager.get_job(jid)
        if rec is None:
            return
        self.lbl_log_title.setText(f"<b>实时日志 #{rec.job_id}: {rec.title}</b> [{rec.status}]")
        self.log_view.setPlainText("\n".join(rec.log_lines))
        sb = self.log_view.verticalScrollBar()
        if sb is not None:
            sb.setValue(sb.maximum())

    def _stop_selected_job(self) -> None:
        jid = self._selected_job_id()
        if jid is not None:
            self.job_manager.cancel_job(jid)

    def _retry_selected_job(self) -> None:
        jid = self._selected_job_id()
        if jid is not None:
            new_id = self.job_manager.retry_job(jid)
            if new_id is not None:
                self._select_job_in_table(new_id)

    def _open_selected_output(self) -> None:
        jid = self._selected_job_id()
        if jid is None:
            return
        rec = self.job_manager.get_job(jid)
        if rec and rec.output_dir and Path(rec.output_dir).exists():
            _open_folder_native(Path(rec.output_dir))
        else:
            QMessageBox.information(self, "目录不可用", "该任务尚未设置或生成输出目录。")

    def _resolve_job_phy_dir(self, output_dir: str) -> Path | None:
        if not output_dir:
            return None
        p = Path(output_dir)
        if (p / "params.py").is_file():
            return p
        if (p / "phy_export" / "params.py").is_file():
            return p / "phy_export"
        return p if p.is_dir() else None

    def _launch_phy_from_selected_job(self) -> None:
        jid = self._selected_job_id()
        if jid is None:
            return
        rec = self.job_manager.get_job(jid)
        if rec is None:
            return
        phy_dir = self._resolve_job_phy_dir(rec.output_dir)
        if phy_dir is None or not (phy_dir / "params.py").is_file():
            QMessageBox.warning(self, "未找到 Phy 目录", f"输出目录下未找到 params.py: {rec.output_dir}")
            return
        self._launch_phy_for_dir(str(phy_dir))

    def _launch_phy_for_dir(self, phy_dir: str) -> None:
        spec = self.spec_by_id.get("launch_phy")
        if spec is None:
            QMessageBox.warning(self, "未找到脚本", "未找到 launch_phy.py。")
            return
        p = Path(phy_dir)
        target = str(p / "params.py") if (p / "params.py").is_file() else phy_dir
        self.job_manager.enqueue(
            title=f"launch_phy | {p.name}",
            script_id=spec.id,
            script_path=spec.script_path,
            argv=[target],
            input_path=target,
            output_dir=str(p),
            interactive_gui=True,
        )

    def _jump_to_export_for_dir(self, phy_dir: str) -> None:
        if "export_phy_results" in self._forms:
            self.select_script("export_phy_results")
            self._forms["export_phy_results"].set_values({"phy_dir": phy_dir})
            self.tabs.setCurrentIndex(0)

    def _visualize_selected_job(self) -> None:
        jid = self._selected_job_id()
        if jid is None:
            return
        rec = self.job_manager.get_job(jid)
        if rec is None or not rec.output_dir:
            QMessageBox.warning(self, "无输出目录", "所选任务未记录输出目录。")
            return
        self.qc_widget.load_folder(Path(rec.output_dir))
        self.tabs.setCurrentIndex(2)

    def _clear_finished_jobs(self) -> None:
        self.job_manager.remove_finished()
        for row in range(self.job_table.rowCount() - 1, -1, -1):
            st = self.job_table.item(row, 2).text()
            if st in (JOB_DONE, JOB_FAILED, JOB_CANCELLED):
                self.job_table.removeRow(row)

    def _export_selected_log(self) -> None:
        p, _ = QFileDialog.getSaveFileName(self, "导出日志", str(Path.cwd() / "job_log.txt"), "Text (*.txt)")
        if p:
            Path(p).write_text(self.log_view.toPlainText(), encoding="utf-8")

    @staticmethod
    def _load_settings() -> dict[str, Any]:
        try:
            if _SETTINGS_PATH.is_file():
                data = json.loads(_SETTINGS_PATH.read_text(encoding="utf-8"))
                return data if isinstance(data, dict) else {}
        except Exception:
            pass
        return {}

    def _save_settings(self) -> None:
        try:
            _SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "max_concurrent": self.job_manager.max_concurrent,
                "auto_thread_cap": self.job_manager.auto_thread_cap,
                "last_script_id": self._active_script_id,
            }
            _SETTINGS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except Exception:
            pass

    def closeEvent(self, event) -> None:  # type: ignore[override]
        running = self.job_manager.running_count()
        if running > 0:
            reply = QMessageBox.question(
                self,
                "任务仍在运行",
                f"当前仍有 {running} 个后台任务正在运行，确定停止全部任务并退出吗？",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                event.ignore()
                return
        self._sys_timer.stop()
        self.job_manager.shutdown_all()
        self._save_settings()
        super().closeEvent(event)
