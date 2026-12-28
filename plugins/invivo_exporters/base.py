"""Core dataclasses, BaseExporter ABC, dynamic plugin registry, and preset I/O."""

from __future__ import annotations

import importlib
import importlib.util
import json
import logging
import sys
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger("phy.plugins.invivo_export")

DEFAULT_PRESET_PATH = Path.home() / ".phy" / "invivo_export_presets.json"


@dataclass
class SessionMetadata:
    """Subject and session provenance used for NWB, CellExplorer, HDF5, and ALF exports."""

    subject_id: str = "unknown_subject"
    session_id: str = "unknown_session"
    lab_name: str = "QuanLab"
    institution: str = ""
    experimenter: str = "default_user"
    brain_region: str = "unknown"
    species: str = "Mus musculus"
    session_description: str = "In-vivo extracellular electrophysiology recording"
    session_start_time: str | None = None


@dataclass
class BehaviorAttachments:
    """Optional external behavioral tracking, trial events, and TTL tables."""

    dlc_csv: str | None = None
    dlc_fps: float = 30.0
    trial_events_csv: str | None = None
    ttl_events_csv: str | None = None


@dataclass
class ExportOptions:
    """User-configurable export parameters shared by Phy GUI, CLI, and presets."""

    formats: list[str] = field(default_factory=lambda: ["nwb", "pynapple", "tabular"])
    output_dir: str | None = None
    use_latest_dir: bool = False
    groups: tuple[str, ...] = ("good", "mua")
    selected_cluster_ids: list[int] | None = None

    # Tier 1 / 2 payloads
    include_waveforms_mean: bool = True
    include_acg_isi: bool = True
    acg_window_ms: float = 100.0
    acg_bin_ms: float = 1.0

    # Tier 3 heavy / optional payloads
    include_sampled_waveforms: bool = False
    max_spikes_per_unit: int = 500
    include_pc_features: bool = False
    bin_size_ms: float = 20.0
    smooth_sigma_ms: float = 0.0

    # Tetrode 4-ch Clusterless Marks
    include_clusterless_marks: bool = False
    clusterless_keep_all_events: bool = True
    clusterless_channels_per_group: int = 4

    # SpikeInterface SortingAnalyzer option
    export_si_analyzer: bool = False

    # Phy GUI & catalog hooks
    save_phy_before_export: bool = True
    auto_export_on_save: bool = False
    sync_catalog: bool = True
    curator: str = "manual"

    session_meta: SessionMetadata = field(default_factory=SessionMetadata)
    behavior: BehaviorAttachments = field(default_factory=BehaviorAttachments)

    def to_preset_dict(self) -> dict[str, Any]:
        """Serialize persistent preferences (excluding session-specific transient paths)."""
        data = asdict(self)
        data["groups"] = list(self.groups)
        data.pop("selected_cluster_ids", None)
        return data

    @classmethod
    def from_preset_dict(cls, data: dict[str, Any]) -> "ExportOptions":
        """Reconstruct ExportOptions from a saved JSON dictionary."""
        d = dict(data)
        meta_raw = d.pop("session_meta", {}) or {}
        beh_raw = d.pop("behavior", {}) or {}
        d["groups"] = tuple(d.get("groups", ("good", "mua")))
        valid_fields = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in d.items() if k in valid_fields}
        meta_fields = {f for f in SessionMetadata.__dataclass_fields__}
        beh_fields = {f for f in BehaviorAttachments.__dataclass_fields__}
        filtered["session_meta"] = SessionMetadata(**{k: v for k, v in meta_raw.items() if k in meta_fields})
        filtered["behavior"] = BehaviorAttachments(**{k: v for k, v in beh_raw.items() if k in beh_fields})
        return cls(**filtered)


@dataclass
class CuratedDataset:
    """Normalized in-memory snapshot of a curated Phy dataset ready for all exporters."""

    phy_dir: Path
    sample_rate: float
    duration_sec: float
    n_channels: int
    channel_map: np.ndarray
    channel_positions: np.ndarray
    channel_shanks: np.ndarray
    channel_groups: np.ndarray
    whitening_mat: np.ndarray | None
    unit_ids: list[int]
    unit_table: pd.DataFrame
    spike_times_sec: np.ndarray
    spike_samples: np.ndarray
    spike_clusters: np.ndarray
    spike_templates: np.ndarray
    amplitudes: np.ndarray
    unit_spike_indices: dict[int, np.ndarray] = field(default_factory=dict)
    waveform_mean: dict[int, np.ndarray] = field(default_factory=dict)
    waveform_sd: dict[int, np.ndarray] = field(default_factory=dict)
    waveform_channels: dict[int, np.ndarray] = field(default_factory=dict)
    acg: dict[int, np.ndarray] = field(default_factory=dict)
    acg_bins_ms: np.ndarray | None = None
    isi_hist: dict[int, np.ndarray] = field(default_factory=dict)
    isi_bins_ms: np.ndarray | None = None
    sampled_waveforms: dict[int, np.ndarray] = field(default_factory=dict)
    sampled_spike_times: dict[int, np.ndarray] = field(default_factory=dict)
    pc_features_sampled: dict[int, np.ndarray] = field(default_factory=dict)
    clusterless_marks: dict[int, dict[str, Any]] = field(default_factory=dict)
    behavior_data: dict[str, Any] = field(default_factory=dict)
    source_manifest: dict[str, Any] | None = None
    is_zero_whitened: bool = False
    model: Any | None = None


@dataclass
class ExportArtifact:
    """Result record returned by one exporter plugin."""

    exporter_id: str
    display_name: str
    paths: list[str] = field(default_factory=list)
    status: str = "ok"
    message: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


class BaseExporter(ABC):
    """Abstract base class for built-in and user-dropped custom exporters."""

    id: str = ""
    display_name: str = ""
    category: str = "General"
    official_library: str = ""
    description: str = ""
    required_modules: tuple[str, ...] = ()

    def is_available(self) -> tuple[bool, str]:
        """Check whether all required official Python packages are importable."""
        missing: list[str] = []
        for mod in self.required_modules:
            try:
                importlib.import_module(mod)
            except ImportError:
                missing.append(mod)
        if missing:
            return False, f"Missing package(s): {', '.join(missing)}"
        return True, "Ready"

    @abstractmethod
    def export(
        self,
        dataset: CuratedDataset,
        out_dir: Path,
        options: ExportOptions,
    ) -> ExportArtifact:
        """Write curated dataset to `out_dir` and return an `ExportArtifact`."""


class ExporterRegistry:
    """Registry holding built-in exporters and dynamically discovered custom plugins."""

    def __init__(self) -> None:
        self._exporters: dict[str, BaseExporter] = {}

    def register(self, exporter: BaseExporter) -> None:
        if not exporter.id:
            raise ValueError(f"Exporter {exporter.__class__.__name__} must define a non-empty `id`.")
        self._exporters[exporter.id] = exporter

    def get(self, exporter_id: str) -> BaseExporter:
        if exporter_id not in self._exporters:
            raise KeyError(f"Unknown exporter '{exporter_id}'. Available: {list(self._exporters)}")
        return self._exporters[exporter_id]

    def list_exporters(self) -> list[BaseExporter]:
        return list(self._exporters.values())

    def ids(self) -> list[str]:
        return list(self._exporters.keys())

    def discover_custom_dir(self, custom_dir: Path) -> list[str]:
        """Dynamically load user-dropped `BaseExporter` subclasses from `custom_dir/*.py`."""
        loaded: list[str] = []
        if not custom_dir.is_dir():
            return loaded
        for py_path in sorted(custom_dir.glob("*.py")):
            if py_path.name.startswith("_"):
                continue
            mod_name = f"invivo_custom_exporter_{py_path.stem}"
            try:
                spec = importlib.util.spec_from_file_location(mod_name, py_path)
                if spec is None or spec.loader is None:
                    continue
                mod = importlib.util.module_from_spec(spec)
                sys.modules[mod_name] = mod
                spec.loader.exec_module(mod)
                for attr_name in dir(mod):
                    obj = getattr(mod, attr_name)
                    if (
                        isinstance(obj, type)
                        and issubclass(obj, BaseExporter)
                        and obj is not BaseExporter
                        and getattr(obj, "id", "")
                    ):
                        inst = obj()
                        self.register(inst)
                        loaded.append(inst.id)
            except Exception as exc:
                logger.warning(f"Failed to load custom exporter '{py_path}': {exc}")
        return loaded


def load_preset(path: Path | None = None) -> ExportOptions:
    """Load saved export preset from JSON, returning defaults if absent or unreadable."""
    target = path or DEFAULT_PRESET_PATH
    if not target.is_file():
        return ExportOptions()
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
        return ExportOptions.from_preset_dict(raw)
    except Exception as exc:
        logger.warning(f"Could not load export preset from {target}: {exc}")
        return ExportOptions()


def save_preset(options: ExportOptions, path: Path | None = None) -> Path:
    """Persist export preferences atomically to JSON."""
    target = path or DEFAULT_PRESET_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(options.to_preset_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return target
