"""Interactive Matplotlib visualizations & pure-Python QC/probe/PLX diagnostic loaders."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)


def _resolve_phy_dir(folder: Path) -> Path:
    """Accept either `phy_export/` or a parent result directory containing `phy_export/`."""
    p = Path(folder).expanduser().resolve()
    if p.is_file() and p.name == "params.py":
        return p.parent
    if (p / "params.py").is_file() or (p / "spike_times.npy").is_file():
        return p
    if (p / "phy_export" / "params.py").is_file() or (p / "phy_export" / "spike_times.npy").is_file():
        return p / "phy_export"
    return p


def _parse_params_py(params_path: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if not params_path.is_file():
        return out
    tree = ast.parse(params_path.read_text(encoding="utf-8"), filename=str(params_path))
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                out[node.targets[0].id] = ast.literal_eval(node.value)
            except (ValueError, SyntaxError):
                pass
    return out


def _read_tsv_or_csv(path: Path) -> pd.DataFrame | None:
    if not path.is_file():
        return None
    sep = "\t" if path.suffix.lower() == ".tsv" else ","
    try:
        return pd.read_csv(path, sep=sep)
    except Exception:
        return None


def load_phy_qc_summary(folder: Path) -> dict[str, Any]:
    """Load Phy/sorting directory into pure numpy + DataFrame QC structures (zero memmap leaks)."""
    phy_dir = _resolve_phy_dir(folder)
    if not (phy_dir / "spike_times.npy").is_file():
        raise FileNotFoundError(f"未找到 spike_times.npy，请确认选择了有效的 Phy 或分选结果目录: {folder}")

    params = _parse_params_py(phy_dir / "params.py")
    sample_rate = float(params.get("sample_rate", 30000.0) or 30000.0)
    gain_to_uv = float(params.get("gain_to_uV", 1.0) or 1.0)

    spike_samples = np.array(np.load(phy_dir / "spike_times.npy"), dtype=np.int64).reshape(-1)
    spike_times_sec = spike_samples.astype(np.float64) / sample_rate
    duration_sec = float(spike_times_sec.max()) if len(spike_times_sec) > 0 else 0.0

    sc_path = phy_dir / "spike_clusters.npy"
    st_path = phy_dir / "spike_templates.npy"
    if sc_path.is_file():
        spike_clusters = np.array(np.load(sc_path), dtype=np.int64).reshape(-1)
    elif st_path.is_file():
        spike_clusters = np.array(np.load(st_path), dtype=np.int64).reshape(-1)
    else:
        spike_clusters = np.zeros(len(spike_samples), dtype=np.int64)

    spike_templates = (
        np.array(np.load(st_path), dtype=np.int64).reshape(-1)
        if st_path.is_file()
        else spike_clusters.copy()
    )

    ch_map_path = phy_dir / "channel_map.npy"
    ch_pos_path = phy_dir / "channel_positions.npy"
    ch_shanks_path = phy_dir / "channel_shanks.npy"
    ch_groups_path = phy_dir / "channel_groups.npy"

    channel_map = np.array(np.load(ch_map_path), dtype=np.int32).reshape(-1) if ch_map_path.is_file() else None
    channel_positions = np.array(np.load(ch_pos_path), dtype=np.float32) if ch_pos_path.is_file() else None
    if ch_shanks_path.is_file():
        channel_shanks = np.array(np.load(ch_shanks_path), dtype=np.int32).reshape(-1)
    elif ch_groups_path.is_file():
        channel_shanks = np.array(np.load(ch_groups_path), dtype=np.int32).reshape(-1)
    else:
        channel_shanks = None

    tmps_path = phy_dir / "templates.npy"
    tind_path = phy_dir / "template_ind.npy"
    templates = np.array(np.load(tmps_path), dtype=np.float32) if tmps_path.is_file() else None
    template_ind = np.array(np.load(tind_path), dtype=np.int32) if tind_path.is_file() else None

    # Unit metadata from cluster_info.tsv + cluster_group.tsv + quality_metrics.csv
    info_df = _read_tsv_or_csv(phy_dir / "cluster_info.tsv")
    grp_df = _read_tsv_or_csv(phy_dir / "cluster_group.tsv")
    qm_df = None
    for qm_cand in (
        phy_dir / "quality_metrics.csv",
        phy_dir.parent / "quality_metrics.csv",
    ):
        qm_df = _read_tsv_or_csv(qm_cand)
        if qm_df is not None:
            break

    unique_cids, counts = np.unique(spike_clusters, return_counts=True)
    count_map = {int(c): int(n) for c, n in zip(unique_cids, counts)}

    grp_map: dict[int, str] = {}
    if grp_df is not None and "cluster_id" in grp_df.columns and "group" in grp_df.columns:
        for cid, grp in zip(grp_df["cluster_id"], grp_df["group"]):
            grp_map[int(cid)] = str(grp)

    unit_df = pd.DataFrame(
        {
            "cluster_id": unique_cids.astype(int),
            "n_spikes": [count_map[int(c)] for c in unique_cids],
            "firing_rate_hz": [
                (count_map[int(c)] / duration_sec) if duration_sec > 0 else 0.0 for c in unique_cids
            ],
            "group": [grp_map.get(int(c), "unsorted") for c in unique_cids],
        }
    )

    if info_df is not None and "cluster_id" in info_df.columns:
        info_clean = info_df.copy()
        info_clean["cluster_id"] = pd.to_numeric(info_clean["cluster_id"], errors="coerce")
        info_clean = info_clean.dropna(subset=["cluster_id"]).copy()
        info_clean["cluster_id"] = info_clean["cluster_id"].astype(int)
        if "group" in info_clean.columns and grp_map:
            info_clean["group"] = [grp_map.get(int(c), str(g)) for c, g in zip(info_clean["cluster_id"], info_clean["group"])]
        merge_cols = [c for c in info_clean.columns if c == "cluster_id" or c not in unit_df.columns]
        if len(merge_cols) > 1:
            unit_df = unit_df.merge(info_clean[merge_cols], on="cluster_id", how="left")
        if not grp_map and "group" in info_clean.columns:
            inf_g = dict(zip(info_clean["cluster_id"], info_clean["group"].astype(str)))
            unit_df["group"] = [inf_g.get(int(c), g) for c, g in zip(unit_df["cluster_id"], unit_df["group"])]

    if qm_df is not None:
        id_col = "cluster_id" if "cluster_id" in qm_df.columns else ("unit_id" if "unit_id" in qm_df.columns else qm_df.columns[0])
        qm_clean = qm_df.copy()
        qm_clean["cluster_id"] = pd.to_numeric(qm_clean[id_col], errors="coerce")
        qm_clean = qm_clean.dropna(subset=["cluster_id"]).copy()
        qm_clean["cluster_id"] = qm_clean["cluster_id"].astype(int)
        extra_cols = [c for c in qm_clean.columns if c == "cluster_id" or c not in unit_df.columns]
        if len(extra_cols) > 1:
            unit_df = unit_df.merge(qm_clean[extra_cols], on="cluster_id", how="left")

    # Ensure shank column exists (infer from dominant template channel if missing)
    if "sh" not in unit_df.columns and "shank" not in unit_df.columns:
        sh_list: list[int] = []
        for cid in unit_df["cluster_id"]:
            sh_val = 0
            if templates is not None and channel_shanks is not None:
                mask = spike_clusters == int(cid)
                if np.any(mask):
                    tids = spike_templates[mask]
                    vals, tcounts = np.unique(tids, return_counts=True)
                    dom_tid = int(vals[int(np.argmax(tcounts))])
                    if 0 <= dom_tid < templates.shape[0]:
                        best_local_ch = int(np.argmax(np.ptp(templates[dom_tid], axis=0)))
                        ch_idx = int(template_ind[dom_tid, best_local_ch]) if template_ind is not None else best_local_ch
                        if 0 <= ch_idx < len(channel_shanks):
                            sh_val = int(channel_shanks[ch_idx])
            sh_list.append(sh_val)
        unit_df["sh"] = sh_list
    elif "sh" not in unit_df.columns and "shank" in unit_df.columns:
        unit_df["sh"] = unit_df["shank"]

    unit_df["group"] = unit_df["group"].fillna("unsorted").astype(str)

    return {
        "phy_dir": phy_dir,
        "sample_rate": sample_rate,
        "gain_to_uv": gain_to_uv,
        "duration_sec": duration_sec,
        "n_spikes": int(len(spike_times_sec)),
        "spike_times_sec": spike_times_sec,
        "spike_clusters": spike_clusters,
        "spike_templates": spike_templates,
        "templates": templates,
        "template_ind": template_ind,
        "channel_map": channel_map,
        "channel_positions": channel_positions,
        "channel_shanks": channel_shanks,
        "unit_df": unit_df,
    }


def compute_unit_diagnostics(
    data: dict[str, Any],
    unit_id: int,
    *,
    acg_win_ms: float = 50.0,
    bin_ms: float = 1.0,
    rate_bin_sec: float | None = None,
) -> dict[str, Any]:
    """Compute template waveforms, ISI histogram, symmetric ACG, and firing-rate drift for one unit."""
    mask = data["spike_clusters"] == int(unit_id)
    times = np.sort(data["spike_times_sec"][mask])

    # 1. Template waveform on dominant channel / top-4 channels
    wf_matrix = None
    wf_channels: list[int] = []
    templates = data.get("templates")
    template_ind = data.get("template_ind")
    if templates is not None and np.any(mask):
        tids = data["spike_templates"][mask]
        vals, cnts = np.unique(tids, return_counts=True)
        dom_tid = int(vals[int(np.argmax(cnts))])
        if 0 <= dom_tid < templates.shape[0]:
            tpl = templates[dom_tid]  # (T, C)
            ptp = np.ptp(tpl, axis=0)
            top_k = np.argsort(ptp)[::-1][: min(4, tpl.shape[1])]
            wf_matrix = tpl[:, top_k]
            if template_ind is not None and dom_tid < template_ind.shape[0]:
                wf_channels = [int(template_ind[dom_tid, k]) for k in top_k]
            else:
                wf_channels = [int(k) for k in top_k]

    # 2. ISI (0..50 ms) & refractory violation (<1.5 ms)
    isi_edges = np.arange(0.0, 50.0 + 1.0, 1.0)
    isi_centers = 0.5 * (isi_edges[:-1] + isi_edges[1:])
    isi_counts = np.zeros(len(isi_centers), dtype=np.int64)
    isi_viol_pct = 0.0
    if len(times) >= 2:
        isis_ms = np.diff(times) * 1000.0
        isi_counts, _ = np.histogram(isis_ms, bins=isi_edges)
        isi_viol_pct = 100.0 * float(np.mean(isis_ms < 1.5))

    # 3. Symmetric ACG
    n_bins = max(3, int(round((2.0 * acg_win_ms) / bin_ms)))
    if n_bins % 2 == 0:
        n_bins += 1
    half_ms = 0.5 * n_bins * bin_ms
    acg_edges = np.linspace(-half_ms, half_ms, n_bins + 1)
    acg_centers = 0.5 * (acg_edges[:-1] + acg_edges[1:])
    acg_counts = np.zeros(len(acg_centers), dtype=np.int64)
    if len(times) >= 2:
        t_sub = times[:50000] if len(times) > 50000 else times
        half_sec = half_ms / 1000.0
        diffs_list: list[np.ndarray] = []
        shift = 1
        while shift < len(t_sub):
            dt = t_sub[shift:] - t_sub[:-shift]
            m = dt <= half_sec
            if not np.any(m):
                break
            diffs_list.append(dt[m] * 1000.0)
            shift += 1
        if diffs_list:
            pos = np.concatenate(diffs_list)
            acg_counts, _ = np.histogram(np.concatenate([-pos, pos]), bins=acg_edges)

    # 4. Firing rate over session time
    dur = max(float(data.get("duration_sec") or 0.0), float(times[-1]) if len(times) > 0 else 1.0, 1.0)
    if rate_bin_sec is None:
        rate_bin_sec = max(0.2, dur / 40.0)
    r_edges = np.arange(0.0, dur + rate_bin_sec, rate_bin_sec)
    if len(r_edges) < 2:
        r_edges = np.array([0.0, dur], dtype=np.float64)
    r_counts, _ = np.histogram(times, bins=r_edges)
    r_centers = 0.5 * (r_edges[:-1] + r_edges[1:])
    r_hz = r_counts.astype(np.float64) / np.maximum(np.diff(r_edges), 1e-6)

    return {
        "unit_id": int(unit_id),
        "n_spikes": int(len(times)),
        "sample_rate": float(data["sample_rate"]),
        "wf_matrix": wf_matrix,
        "wf_channels": wf_channels,
        "isi_centers_ms": isi_centers,
        "isi_counts": isi_counts,
        "isi_viol_pct": isi_viol_pct,
        "acg_centers_ms": acg_centers,
        "acg_counts": acg_counts,
        "rate_times_sec": r_centers,
        "rate_hz": r_hz,
    }


def build_probe_preview_coords(
    probe_kind: str,
    n_channels: int,
    *,
    probe_type: str = "linear",
    probe_pitch: float = 25.0,
    inter_tetrode_spacing: float = 300.0,
    probe_file: Path | None = None,
    channel_groups: str | None = None,
    channel_index_base: int = 0,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Generate 2D `(x_um, y_um)` and group IDs for Tetrode, Silicon, or custom `.json`/`.prb` probes."""
    if probe_file is not None and probe_file.is_file():
        try:
            import probeinterface as pi

            p_str = str(probe_file)
            pg = pi.read_prb(p_str) if p_str.lower().endswith(".prb") else pi.read_probeinterface(p_str)
            pts: list[list[float]] = []
            grps: list[int] = []
            for p_idx, pr in enumerate(pg.probes):
                pos = pr.contact_positions
                sh = pr.shank_ids if getattr(pr, "shank_ids", None) is not None else [p_idx] * len(pos)
                for xy, s in zip(pos, sh):
                    pts.append([float(xy[0]), float(xy[1])])
                    grps.append(int(s) if str(s).lstrip("-").isdigit() else p_idx)
            if pts:
                return (
                    np.array(pts, dtype=np.float64),
                    np.array(grps, dtype=np.int32),
                    f"Custom Probe: {probe_file.name} ({len(pg.probes)} probe(s))",
                )
        except Exception:
            pass

    n_ch = max(1, int(n_channels))
    if probe_kind == "tetrode" and channel_groups and channel_groups.strip():
        try:
            import sys as _sys

            here = Path(__file__).resolve().parent
            for cand in (here.parent, here.parents[1] / "scripts" if len(here.parents) > 1 else here.parent):
                if (cand / "tetrode_grouping.py").is_file() and str(cand) not in _sys.path:
                    _sys.path.insert(0, str(cand))
                    break
            import tetrode_grouping as tg  # type: ignore

            groups, pg = tg.resolve_tetrode_groups(
                n_channels=n_ch,
                channel_groups=channel_groups,
                channel_index_base=channel_index_base,
                pitch=probe_pitch,
                inter_tetrode_spacing=inter_tetrode_spacing,
            )
            pts_l = []
            grps_l = []
            for g_idx, pr in enumerate(pg.probes):
                for xy in pr.contact_positions:
                    pts_l.append([float(xy[0]), float(xy[1])])
                    grps_l.append(g_idx)
            return (
                np.array(pts_l, dtype=np.float64),
                np.array(grps_l, dtype=np.int32),
                f"Custom Tetrode Groups ({len(groups)} tetrodes)",
            )
        except Exception:
            pass
    if probe_kind == "tetrode":
        n_tet = max(1, n_ch // 4)
        n_total = n_tet * 4
        coords = np.zeros((n_total, 2), dtype=np.float64)
        groups = np.zeros(n_total, dtype=np.int32)
        offsets = np.array([[0.0, 0.0], [probe_pitch, 0.0], [0.0, probe_pitch], [probe_pitch, probe_pitch]])
        for t in range(n_tet):
            base_x = t * float(inter_tetrode_spacing)
            for w in range(4):
                idx = t * 4 + w
                coords[idx] = [base_x + offsets[w, 0], offsets[w, 1]]
                groups[idx] = t
        return coords, groups, f"Tetrode Array ({n_tet} tetrodes / {n_total} ch, pitch={probe_pitch} um)"

    # Silicon linear or staggered
    coords = np.zeros((n_ch, 2), dtype=np.float64)
    groups = np.zeros(n_ch, dtype=np.int32)
    for i in range(n_ch):
        x = (float(probe_pitch) if i % 2 == 1 else 0.0) if probe_type == "staggered" else 0.0
        y = i * float(probe_pitch)
        coords[i] = [x, y]
    return coords, groups, f"Silicon {probe_type.capitalize()} ({n_ch} ch, pitch={probe_pitch} um)"


def inspect_plx_quick(plx_path: Path) -> dict[str, Any]:
    """Read Plexon `.plx` hardware header and per-channel spike counts via `neo.rawio.PlexonRawIO`."""
    p = Path(plx_path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"PLX 文件不存在: {p}")

    from neo.rawio.plexonrawio import PlexonRawIO

    reader = PlexonRawIO(filename=str(p))
    reader.parse_header()

    sr = float(reader._global_ssampling_rate)
    file_gb = p.stat().st_size / (1024**3)
    ch_counts: dict[int, int] = {}
    min_ts = None
    max_ts = None
    for idx, (chan_id, _unit_id) in enumerate(reader.internal_unit_ids):
        cnt = int(reader.spike_count(0, 0, idx))
        cid = int(chan_id)
        ch_counts[cid] = ch_counts.get(cid, 0) + cnt
        if cnt > 0:
            ts = reader.get_spike_timestamps(0, 0, idx)
            if len(ts) > 0:
                min_ts = int(ts[0]) if min_ts is None else min(min_ts, int(ts[0]))
                max_ts = int(ts[-1]) if max_ts is None else max(max_ts, int(ts[-1]))

    streams: list[str] = []
    for s_idx in range(reader.signal_streams_count()):
        s_info = reader.header["signal_streams"][s_idx]
        sid = s_info["id"]
        ssize = reader.get_signal_size(0, 0, s_idx)
        sch = [ch for ch in reader.header["signal_channels"] if ch["stream_id"] == sid]
        if sch and ssize > 0:
            ssr = float(sch[0]["sampling_rate"])
            streams.append(f"{sid}: {len(sch)} ch @ {ssr:.0f} Hz ({ssize / ssr:.1f} s)")

    dur_sec = (max_ts / sr) if max_ts is not None else 0.0
    return {
        "file_path": str(p),
        "file_size_gb": file_gb,
        "sample_rate_hz": sr,
        "duration_sec": dur_sec,
        "total_spikes": int(sum(ch_counts.values())),
        "channel_counts": dict(sorted(ch_counts.items())),
        "continuous_streams": streams,
    }


def _configure_mpl_cjk():
    import matplotlib
    from matplotlib import pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False
    return matplotlib


class _PlxInspectWorker(QThread):
    completed = pyqtSignal(dict)
    failed = pyqtSignal(str)

    def __init__(self, plx_path: Path, parent=None) -> None:
        super().__init__(parent)
        self.plx_path = plx_path

    def run(self) -> None:
        try:
            self.completed.emit(inspect_plx_quick(self.plx_path))
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class SortingQCVisualizerWidget(QWidget):
    """Interactive Phy/Sorting QC Overview + Single-Unit Waveform/ISI/ACG/Drift Inspector."""

    open_in_phy_requested = pyqtSignal(str)
    export_results_requested = pyqtSignal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        _configure_mpl_cjk()
        from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg, NavigationToolbar2QT
        from matplotlib.figure import Figure

        self._Figure = Figure
        self._Canvas = FigureCanvasQTAgg
        self._Toolbar = NavigationToolbar2QT

        self._data: dict[str, Any] | None = None
        self._current_unit_id: int | None = None

        root = QVBoxLayout(self)

        # Top path & action bar
        top = QHBoxLayout()
        top.addWidget(QLabel("Phy / 结果目录:"))
        self.dir_edit = QLineEdit()
        self.dir_edit.setPlaceholderText("选择 phy_export 目录或上层分选结果目录...")
        btn_browse = QPushButton("浏览...")
        btn_browse.clicked.connect(self._browse_dir)
        btn_load = QPushButton("加载并可视化")
        btn_load.clicked.connect(self.load_current_path)
        self.btn_open_phy = QPushButton("在 Phy 中打开")
        self.btn_open_phy.setEnabled(False)
        self.btn_open_phy.clicked.connect(self._emit_open_phy)
        self.btn_export = QPushButton("多格式导出...")
        self.btn_export.setEnabled(False)
        self.btn_export.clicked.connect(self._emit_export)
        btn_save_fig = QPushButton("保存当前图表 (PNG/SVG)")
        btn_save_fig.clicked.connect(self._save_active_figure)

        top.addWidget(self.dir_edit, 1)
        top.addWidget(btn_browse)
        top.addWidget(btn_load)
        top.addWidget(self.btn_open_phy)
        top.addWidget(self.btn_export)
        top.addWidget(btn_save_fig)
        root.addLayout(top)

        # KPI Cards
        kpi_row = QHBoxLayout()
        self.kpi_labels: dict[str, QLabel] = {}
        for key, title in (
            ("total", "总单元数"),
            ("good", "Good (SUA)"),
            ("mua", "MUA"),
            ("noise", "Noise"),
            ("spikes", "总 Spike 数"),
            ("dur", "记录时长"),
            ("sr", "采样率"),
        ):
            card = QFrame()
            card.setFrameShape(QFrame.StyledPanel)
            card.setStyleSheet("QFrame { background: #f8fafc; border: 1px solid #cbd5e1; border-radius: 6px; padding: 4px; }")
            cl = QVBoxLayout(card)
            cl.setContentsMargins(8, 4, 8, 4)
            t_lbl = QLabel(title)
            t_lbl.setStyleSheet("color: #64748b; font-size: 11px; border: none;")
            v_lbl = QLabel("--")
            v_lbl.setStyleSheet("color: #0f172a; font-size: 15px; font-weight: bold; border: none;")
            cl.addWidget(t_lbl)
            cl.addWidget(v_lbl)
            kpi_row.addWidget(card)
            self.kpi_labels[key] = v_lbl
        root.addLayout(kpi_row)

        # Sub-tabs: Overview vs Unit Inspector
        self.sub_tabs = QTabWidget()
        root.addWidget(self.sub_tabs, 1)

        # --- Sub-tab 1: Overview ---
        ov_tab = QWidget()
        ov_lay = QVBoxLayout(ov_tab)
        scatter_ctrl = QHBoxLayout()
        scatter_ctrl.addWidget(QLabel("散点图 X 轴:"))
        self.cb_x_metric = QComboBox()
        self.cb_x_metric.currentIndexChanged.connect(self._redraw_overview)
        scatter_ctrl.addWidget(self.cb_x_metric)
        self.cb_x_log = QCheckBox("X 对数")
        self.cb_x_log.toggled.connect(self._redraw_overview)
        scatter_ctrl.addWidget(self.cb_x_log)

        scatter_ctrl.addWidget(QLabel("Y 轴:"))
        self.cb_y_metric = QComboBox()
        self.cb_y_metric.currentIndexChanged.connect(self._redraw_overview)
        scatter_ctrl.addWidget(self.cb_y_metric)
        self.cb_y_log = QCheckBox("Y 对数")
        self.cb_y_log.toggled.connect(self._redraw_overview)
        scatter_ctrl.addWidget(self.cb_y_log)
        scatter_ctrl.addStretch(1)
        ov_lay.addLayout(scatter_ctrl)

        self.ov_fig = self._Figure(figsize=(10, 4.6), dpi=100)
        self.ov_canvas = self._Canvas(self.ov_fig)
        self.ov_toolbar = self._Toolbar(self.ov_canvas, ov_tab)
        ov_lay.addWidget(self.ov_toolbar)
        ov_lay.addWidget(self.ov_canvas, 1)
        self.sub_tabs.addTab(ov_tab, "总览图 (Per-Shank 产出 & 质控散点)")

        # --- Sub-tab 2: Unit Inspector ---
        unit_tab = QWidget()
        unit_lay = QVBoxLayout(unit_tab)
        splitter = QSplitter(Qt.Horizontal)

        left_box = QWidget()
        left_lay = QVBoxLayout(left_box)
        flt_row = QHBoxLayout()
        self.grp_filters: dict[str, QCheckBox] = {}
        for g in ("good", "mua", "noise", "unsorted"):
            cb = QCheckBox(g)
            cb.setChecked(True)
            cb.toggled.connect(self._populate_unit_table)
            self.grp_filters[g] = cb
            flt_row.addWidget(cb)
        left_lay.addLayout(flt_row)

        self.unit_table = QTableWidget(0, 5)
        self.unit_table.setHorizontalHeaderLabels(["Cluster", "Group", "Shank", "Spikes", "FR (Hz)"])
        self.unit_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.unit_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.unit_table.setSortingEnabled(True)
        self.unit_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.unit_table.itemSelectionChanged.connect(self._on_unit_selected)
        left_lay.addWidget(self.unit_table, 1)
        splitter.addWidget(left_box)

        right_box = QWidget()
        right_lay = QVBoxLayout(right_box)
        acg_row = QHBoxLayout()
        acg_row.addWidget(QLabel("ACG 窗口:"))
        self.cb_acg_win = QComboBox()
        self.cb_acg_win.addItem("±50 ms (精细不应期)", 50.0)
        self.cb_acg_win.addItem("±250 ms (Theta/Burst)", 250.0)
        self.cb_acg_win.currentIndexChanged.connect(self._redraw_selected_unit)
        acg_row.addWidget(self.cb_acg_win)
        acg_row.addStretch(1)
        right_lay.addLayout(acg_row)

        self.unit_fig = self._Figure(figsize=(8.2, 5.2), dpi=100)
        self.unit_canvas = self._Canvas(self.unit_fig)
        self.unit_toolbar = self._Toolbar(self.unit_canvas, right_box)
        right_lay.addWidget(self.unit_toolbar)
        right_lay.addWidget(self.unit_canvas, 1)
        splitter.addWidget(right_box)
        splitter.setSizes([320, 680])
        unit_lay.addWidget(splitter, 1)
        self.sub_tabs.addTab(unit_tab, "单单元体检 (Waveform / ISI / ACG / 漂移)")

    def _browse_dir(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "选择 Phy 导出或分选结果目录", self.dir_edit.text().strip() or str(Path.cwd()))
        if d:
            self.load_folder(Path(d))

    def load_current_path(self) -> None:
        txt = self.dir_edit.text().strip()
        if not txt:
            QMessageBox.warning(self, "路径为空", "请先选择或输入 Phy 结果目录。")
            return
        self.load_folder(Path(txt))

    def load_folder(self, folder: Path) -> None:
        try:
            data = load_phy_qc_summary(folder)
        except Exception as exc:
            QMessageBox.critical(self, "加载失败", f"{type(exc).__name__}: {exc}")
            return

        self._data = data
        self.dir_edit.setText(str(data["phy_dir"]))
        self.btn_open_phy.setEnabled(True)
        self.btn_export.setEnabled(True)

        df = data["unit_df"]
        vc = df["group"].value_counts().to_dict()
        self.kpi_labels["total"].setText(str(len(df)))
        self.kpi_labels["good"].setText(str(int(vc.get("good", 0))))
        self.kpi_labels["mua"].setText(str(int(vc.get("mua", 0))))
        self.kpi_labels["noise"].setText(str(int(vc.get("noise", 0))))
        self.kpi_labels["spikes"].setText(f"{data['n_spikes']:,}")
        self.kpi_labels["dur"].setText(f"{data['duration_sec']:.1f} s")
        self.kpi_labels["sr"].setText(f"{data['sample_rate']:.0f} Hz")

        # Numeric columns for scatter plot
        num_cols = [c for c in df.columns if c != "cluster_id" and pd.api.types.is_numeric_dtype(df[c])]
        self.cb_x_metric.blockSignals(True)
        self.cb_y_metric.blockSignals(True)
        self.cb_x_metric.clear()
        self.cb_y_metric.clear()
        for c in num_cols:
            self.cb_x_metric.addItem(c, c)
            self.cb_y_metric.addItem(c, c)
        if "firing_rate_hz" in num_cols:
            self.cb_x_metric.setCurrentText("firing_rate_hz")
        if "snr" in num_cols:
            self.cb_y_metric.setCurrentText("snr")
        elif "n_spikes" in num_cols:
            self.cb_y_metric.setCurrentText("n_spikes")
        self.cb_x_metric.blockSignals(False)
        self.cb_y_metric.blockSignals(False)

        self._redraw_overview()
        self._populate_unit_table()

    def _redraw_overview(self) -> None:
        if self._data is None:
            return
        df = self._data["unit_df"]
        self.ov_fig.clear()
        ax1 = self.ov_fig.add_subplot(1, 2, 1)
        ax2 = self.ov_fig.add_subplot(1, 2, 2)

        # Left: Stacked bar chart by shank/tetrode
        colors = {"good": "#16a34a", "mua": "#2563eb", "noise": "#dc2626", "unsorted": "#94a3b8"}
        if not df.empty:
            ct = pd.crosstab(df["sh"].fillna(0).astype(int), df["group"])
            bottom = np.zeros(len(ct), dtype=np.float64)
            x = np.arange(len(ct))
            for grp in ("good", "mua", "noise", "unsorted"):
                if grp in ct.columns:
                    vals = ct[grp].to_numpy(dtype=np.float64)
                    ax1.bar(x, vals, bottom=bottom, label=grp, color=colors.get(grp, "#64748b"))
                    bottom += vals
            ax1.set_xticks(x)
            ax1.set_xticklabels([f"Sh {s}" for s in ct.index], rotation=30)
            ax1.legend(frameon=False, fontsize=8)
        ax1.set_title("各 Shank / Tetrode 单元产出分布")
        ax1.set_ylabel("Unit 数量")

        # Right: QC Metric Scatter
        x_col = self.cb_x_metric.currentData()
        y_col = self.cb_y_metric.currentData()
        if x_col and y_col and not df.empty:
            for grp, sub in df.groupby("group"):
                xv = pd.to_numeric(sub[x_col], errors="coerce")
                yv = pd.to_numeric(sub[y_col], errors="coerce")
                ax2.scatter(xv, yv, s=28, alpha=0.8, label=f"{grp} ({len(sub)})", color=colors.get(grp, "#64748b"))
            if self.cb_x_log.isChecked():
                ax2.set_xscale("log")
            if self.cb_y_log.isChecked():
                ax2.set_yscale("log")
            ax2.set_xlabel(x_col)
            ax2.set_ylabel(y_col)
            ax2.legend(frameon=False, fontsize=8)
        ax2.set_title("质控指标分布散点图")

        self.ov_fig.tight_layout()
        self.ov_canvas.draw_idle()

    def _populate_unit_table(self) -> None:
        if self._data is None:
            return
        df = self._data["unit_df"]
        allowed = {g for g, cb in self.grp_filters.items() if cb.isChecked()}
        sub = df[df["group"].isin(allowed)]

        self.unit_table.setSortingEnabled(False)
        self.unit_table.setRowCount(len(sub))
        for row_idx, (_, row) in enumerate(sub.iterrows()):
            items = [
                QTableWidgetItem(str(int(row["cluster_id"]))),
                QTableWidgetItem(str(row["group"])),
                QTableWidgetItem(str(int(row.get("sh", 0)))),
                QTableWidgetItem(str(int(row["n_spikes"]))),
                QTableWidgetItem(f"{float(row['firing_rate_hz']):.2f}"),
            ]
            # Store numeric sort keys properly
            items[0].setData(Qt.UserRole, int(row["cluster_id"]))
            for col_idx, it in enumerate(items):
                self.unit_table.setItem(row_idx, col_idx, it)
        self.unit_table.setSortingEnabled(True)
        if self.unit_table.rowCount() > 0:
            self.unit_table.selectRow(0)

    def _on_unit_selected(self) -> None:
        sel = self.unit_table.selectedItems()
        if not sel:
            return
        row = sel[0].row()
        cid_item = self.unit_table.item(row, 0)
        if cid_item is not None:
            self._current_unit_id = int(cid_item.text())
            self._redraw_selected_unit()

    def _redraw_selected_unit(self) -> None:
        if self._data is None or self._current_unit_id is None:
            return
        win_ms = float(self.cb_acg_win.currentData() or 50.0)
        diag = compute_unit_diagnostics(self._data, self._current_unit_id, acg_win_ms=win_ms)

        self.unit_fig.clear()
        ax_wf = self.unit_fig.add_subplot(2, 2, 1)
        ax_isi = self.unit_fig.add_subplot(2, 2, 2)
        ax_acg = self.unit_fig.add_subplot(2, 2, 3)
        ax_dr = self.unit_fig.add_subplot(2, 2, 4)

        # 1. Waveforms
        wf = diag["wf_matrix"]
        if wf is not None and wf.shape[0] > 0:
            t_ms = (np.arange(wf.shape[0], dtype=np.float64) / diag["sample_rate"]) * 1000.0
            for j in range(wf.shape[1]):
                ch_lbl = f"Ch {diag['wf_channels'][j]}" if j < len(diag["wf_channels"]) else f"Ch {j}"
                ax_wf.plot(t_ms, wf[:, j], linewidth=1.6, label=ch_lbl)
            ax_wf.legend(frameon=False, fontsize=7, ncol=2)
            ax_wf.set_xlabel("Time (ms)")
            ax_wf.set_ylabel("Template Amp")
        else:
            ax_wf.text(0.5, 0.5, "无 templates.npy", ha="center", va="center", transform=ax_wf.transAxes)
        ax_wf.set_title(f"Cluster {diag['unit_id']} 模板波形 ({diag['n_spikes']} spikes)")

        # 2. ISI
        ax_isi.bar(diag["isi_centers_ms"], diag["isi_counts"], width=0.9, color="#2563eb", alpha=0.85)
        ax_isi.axvline(1.5, color="#dc2626", linestyle="--", linewidth=1.2, label=f"1.5 ms ({diag['isi_viol_pct']:.2f}%)")
        ax_isi.legend(frameon=False, fontsize=8)
        ax_isi.set_title("ISI 直方图 (0–50 ms)")
        ax_isi.set_xlabel("ISI (ms)")
        ax_isi.set_ylabel("Count")

        # 3. ACG
        ax_acg.bar(diag["acg_centers_ms"], diag["acg_counts"], width=0.9, color="#0f766e", alpha=0.85)
        ax_acg.set_title(f"自相关 ACG (±{win_ms:.0f} ms)")
        ax_acg.set_xlabel("Lag (ms)")
        ax_acg.set_ylabel("Pairs")

        # 4. Firing Rate Drift
        ax_dr.plot(diag["rate_times_sec"], diag["rate_hz"], color="#7c3aed", linewidth=1.5)
        ax_dr.fill_between(diag["rate_times_sec"], diag["rate_hz"], color="#7c3aed", alpha=0.15)
        ax_dr.set_title("发放率时间稳定性 (Drift)")
        ax_dr.set_xlabel("Session Time (s)")
        ax_dr.set_ylabel("Firing Rate (Hz)")

        self.unit_fig.tight_layout()
        self.unit_canvas.draw_idle()

    def _emit_open_phy(self) -> None:
        if self._data is not None:
            self.open_in_phy_requested.emit(str(self._data["phy_dir"]))

    def _emit_export(self) -> None:
        if self._data is not None:
            self.export_results_requested.emit(str(self._data["phy_dir"]))

    def _save_active_figure(self) -> None:
        fig = self.ov_fig if self.sub_tabs.currentIndex() == 0 else self.unit_fig
        p, _ = QFileDialog.getSaveFileName(self, "保存 QC 图表", str(Path.cwd() / "qc_figure.png"), "PNG (*.png);;SVG (*.svg)")
        if p:
            fig.savefig(p, dpi=220, bbox_inches="tight")


class ProbeAndFilePreviewWidget(QWidget):
    """2D Probe Geometry Preview + Quick Plexon `.plx` Pre-Sort Diagnostic Inspector."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        _configure_mpl_cjk()
        from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
        from matplotlib.figure import Figure

        self._Figure = Figure
        self._Canvas = FigureCanvasQTAgg
        self._inspect_worker: _PlxInspectWorker | None = None

        root = QHBoxLayout(self)
        splitter = QSplitter(Qt.Horizontal)

        # --- Left: Probe Geometry Preview ---
        left = QGroupBox("2D 探针几何与通道分组预览 (Probe Geometry)")
        l_lay = QVBoxLayout(left)
        form = QFormLayout()

        self.cb_kind = QComboBox()
        self.cb_kind.addItems(["tetrode", "silicon"])
        self.cb_kind.currentIndexChanged.connect(self.redraw_probe)

        self.cb_type = QComboBox()
        self.cb_type.addItems(["linear", "staggered"])
        self.cb_type.currentIndexChanged.connect(self.redraw_probe)

        self.sp_nch = QSpinBox()
        self.sp_nch.setRange(4, 1024)
        self.sp_nch.setValue(64)
        self.sp_nch.valueChanged.connect(self.redraw_probe)

        self.sp_pitch = QSpinBox()
        self.sp_pitch.setRange(1, 500)
        self.sp_pitch.setValue(25)
        self.sp_pitch.valueChanged.connect(self.redraw_probe)

        self.sp_spacing = QSpinBox()
        self.sp_spacing.setRange(20, 2000)
        self.sp_spacing.setValue(300)
        self.sp_spacing.valueChanged.connect(self.redraw_probe)

        self.ed_probe_file = QLineEdit()
        self.ed_probe_file.setPlaceholderText("可选自定义 .json/.prb 文件")
        btn_pf = QPushButton("选择...")
        btn_pf.clicked.connect(self._pick_probe_file)
        pf_row = QHBoxLayout()
        pf_row.addWidget(self.ed_probe_file, 1)
        pf_row.addWidget(btn_pf)

        self.ed_channel_groups = QLineEdit()
        self.ed_channel_groups.setPlaceholderText("可选自定义分组 e.g. 1,2,4,5;0,3,6,7")
        self.ed_channel_groups.textChanged.connect(self.redraw_probe)

        form.addRow("探针类型:", self.cb_kind)
        form.addRow("硅探针排列:", self.cb_type)
        form.addRow("通道数:", self.sp_nch)
        form.addRow("电极间距 (um):", self.sp_pitch)
        form.addRow("Tetrode 间距 (um):", self.sp_spacing)
        form.addRow("自定义探针:", pf_row)
        form.addRow("自定义分组:", self.ed_channel_groups)
        l_lay.addLayout(form)

        self.probe_fig = self._Figure(figsize=(5.5, 4.0), dpi=100)
        self.probe_canvas = self._Canvas(self.probe_fig)
        l_lay.addWidget(self.probe_canvas, 1)
        splitter.addWidget(left)

        # --- Right: PLX Quick Diagnostic ---
        right = QGroupBox("Plexon .plx 录前快速体检 (Header & Channel Spike Counts)")
        r_lay = QVBoxLayout(right)
        plx_row = QHBoxLayout()
        self.ed_plx = QLineEdit()
        self.ed_plx.setPlaceholderText("选择 .plx 原始记录文件...")
        btn_plx = QPushButton("选择 .plx...")
        btn_plx.clicked.connect(self._pick_plx)
        self.btn_run_plx = QPushButton("开始体检")
        self.btn_run_plx.clicked.connect(self._run_plx_check)
        plx_row.addWidget(self.ed_plx, 1)
        plx_row.addWidget(btn_plx)
        plx_row.addWidget(self.btn_run_plx)
        r_lay.addLayout(plx_row)

        self.plx_report = QTextEdit()
        self.plx_report.setReadOnly(True)
        self.plx_report.setMaximumHeight(120)
        r_lay.addWidget(self.plx_report)

        self.plx_fig = self._Figure(figsize=(5.5, 3.6), dpi=100)
        self.plx_canvas = self._Canvas(self.plx_fig)
        r_lay.addWidget(self.plx_canvas, 1)
        splitter.addWidget(right)

        root.addWidget(splitter, 1)
        self.redraw_probe()

    def sync_from_form_values(self, script_id: str, values: dict[str, Any]) -> None:
        kind = "silicon" if "silicon" in script_id else "tetrode"
        self.cb_kind.setCurrentText(kind)
        if values.get("--probe-type") in ("linear", "staggered"):
            self.cb_type.setCurrentText(str(values["--probe-type"]))
        if values.get("--n-channels"):
            self.sp_nch.setValue(int(values["--n-channels"]))
        if values.get("--probe-pitch"):
            self.sp_pitch.setValue(int(float(values["--probe-pitch"])))
        if values.get("--inter-tetrode-spacing"):
            self.sp_spacing.setValue(int(float(values["--inter-tetrode-spacing"])))
        if values.get("--probe-file"):
            self.ed_probe_file.setText(str(values["--probe-file"]))
        else:
            self.ed_probe_file.clear()
        self.ed_channel_groups.setText(str(values.get("--channel-groups") or ""))
        self.redraw_probe()

    def _pick_probe_file(self) -> None:
        p, _ = QFileDialog.getOpenFileName(self, "选择探针文件", str(Path.cwd()), "Probe (*.json *.prb);;All (*)")
        if p:
            self.ed_probe_file.setText(p)
            self.redraw_probe()

    def redraw_probe(self) -> None:
        pf = Path(self.ed_probe_file.text().strip()) if self.ed_probe_file.text().strip() else None
        xy, grps, title = build_probe_preview_coords(
            self.cb_kind.currentText(),
            int(self.sp_nch.value()),
            probe_type=self.cb_type.currentText(),
            probe_pitch=float(self.sp_pitch.value()),
            inter_tetrode_spacing=float(self.sp_spacing.value()),
            probe_file=pf,
            channel_groups=self.ed_channel_groups.text().strip() or None,
        )
        self.probe_fig.clear()
        ax = self.probe_fig.add_subplot(1, 1, 1)
        sc = ax.scatter(xy[:, 0], xy[:, 1], c=grps, cmap="tab20", s=70, edgecolors="#1e293b", linewidths=0.7)
        if len(xy) <= 128:
            for idx, (x, y) in enumerate(xy):
                ax.text(x, y, str(idx), fontsize=6.5, ha="center", va="center", color="white", fontweight="bold")
        ax.set_title(title, fontsize=9.5)
        ax.set_xlabel("X (um)")
        ax.set_ylabel("Y (um)")
        ax.set_aspect("equal", adjustable="datalim")
        self.probe_fig.tight_layout()
        self.probe_canvas.draw_idle()
        _ = sc

    def _pick_plx(self) -> None:
        p, _ = QFileDialog.getOpenFileName(self, "选择 Plexon .plx 文件", str(Path.cwd()), "Plexon (*.plx);;All (*)")
        if p:
            self.ed_plx.setText(p)

    def _run_plx_check(self) -> None:
        txt = self.ed_plx.text().strip()
        if not txt:
            QMessageBox.warning(self, "路径为空", "请先选择 .plx 文件。")
            return
        self.btn_run_plx.setEnabled(False)
        self.plx_report.setPlainText("正在解析 .plx 硬件头与通道 Spike 索引，请稍候...")
        self._inspect_worker = _PlxInspectWorker(Path(txt), parent=self)
        self._inspect_worker.completed.connect(self._on_plx_done)
        self._inspect_worker.failed.connect(self._on_plx_fail)
        self._inspect_worker.start()

    def _on_plx_done(self, info: dict[str, Any]) -> None:
        self.btn_run_plx.setEnabled(True)
        lines = [
            f"文件: {info['file_path']}",
            f"大小: {info['file_size_gb']:.2f} GB | 采样率: {info['sample_rate_hz']:,.0f} Hz | 时长: {info['duration_sec']:.1f} s ({info['duration_sec']/3600:.2f} h)",
            f"总 Spike 数: {info['total_spikes']:,}",
        ]
        if info["continuous_streams"]:
            lines.append("连续流: " + "; ".join(info["continuous_streams"]))
        self.plx_report.setPlainText("\n".join(lines))

        self.plx_fig.clear()
        ax = self.plx_fig.add_subplot(1, 1, 1)
        ch_counts = info["channel_counts"]
        if ch_counts:
            cids = list(ch_counts.keys())
            cnts = list(ch_counts.values())
            ax.bar(cids, cnts, color="#2563eb", width=0.8)
            ax.set_xlabel("Channel ID")
            ax.set_ylabel("Spike Count")
            ax.set_title("各通道 Spike 数量分布 (快速排查坏道/断线)")
        self.plx_fig.tight_layout()
        self.plx_canvas.draw_idle()

    def _on_plx_fail(self, msg: str) -> None:
        self.btn_run_plx.setEnabled(True)
        self.plx_report.setPlainText(f"[体检失败] {msg}")
