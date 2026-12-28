"""Pure-stdlib AST parameter introspection and CLI command builder for all 12 legacy scripts.

Works identically both inside `in_vivo_ephys_suite/scripts/` (`main` v2.x layout, resolving
thin wrapper engines under `src/neuroflow_ephys/engines/`) and at the flat root of `v1.x` /
`invivo_ephys_preprocessing.zip`. Zero PyQt5, zero matplotlib, zero `neuroflow_ephys` imports.
"""

from __future__ import annotations

import ast
import shlex
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ParamSpec:
    """Metadata describing one CLI argument of a script."""

    name: str
    dest: str
    is_positional: bool
    group: str
    value_type: str  # "str" | "int" | "float" | "bool" | "choice" | "list_str" | "list_int"
    default: Any = None
    required: bool = False
    choices: list[Any] | None = None
    action: str = "store"  # "store" | "store_true" | "store_false" | "boolean_optional"
    nargs: str | int | None = None
    help_text: str = ""
    path_kind: str | None = None  # None | "file" | "dir" | "file_or_dir" | "save_dir"
    file_filter: str = "All Files (*)"
    flags: tuple[str, ...] = ()


@dataclass
class ScriptSpec:
    """Metadata describing one launchable script tool in the workbench."""

    id: str
    category: str
    display_name: str
    subtitle: str
    script_filename: str
    script_path: Path
    source_for_ast: Path
    params: list[ParamSpec] = field(default_factory=list)
    supports_batch: bool = False
    batch_input_param: str | None = None
    batch_output_param: str | None = None
    interactive_gui: bool = False


_SCRIPT_CATALOG: tuple[dict[str, Any], ...] = (
    {
        "id": "sort_silicon_probe",
        "category": "连续原始数据分选 (Continuous Sorting)",
        "display_name": "硅探针连续分选 (Silicon Probe)",
        "subtitle": "Kilosort 4 / MountainSort 5 / Tridesclous 2 / SpyKING CIRCUS 2 / Lupin (SpikeGLX, OpenEphys, Intan, Plexon, Binary)",
        "script_filename": "sort_silicon_probe.py",
        "supports_batch": True,
        "batch_input_param": "--data-path",
        "batch_output_param": "--output-dir",
    },
    {
        "id": "sort_continuous_tetrode",
        "category": "连续原始数据分选 (Continuous Sorting)",
        "display_name": "四极丝连续分选 (Continuous Tetrode)",
        "subtitle": "4-ch 硬分组探针 + Kilosort 4 / MountainSort 5 / Tridesclous 2 / SpyKING CIRCUS 2 / Lupin",
        "script_filename": "sort_continuous_tetrode.py",
        "supports_batch": True,
        "batch_input_param": "--data-path",
        "batch_output_param": "--output-dir",
    },
    {
        "id": "sort_tetrode_snippets_ms5_aligned",
        "category": "Plexon 片段分选 (Plexon Snippet Sorting)",
        "display_name": "PLX 片段 MS5 漂移对齐分选 (推荐)",
        "subtitle": "4大零MATLAB聚类(Isosplit6/KlustaKwik/HDBSCAN/Wave_clus3) + 核心窗PCA + 伪影隔离 + 官方自动合并与Bombcell QC",
        "script_filename": "sort_tetrode_snippets_ms5_aligned.py",
        "supports_batch": True,
        "batch_input_param": "--data-path",
        "batch_output_param": "--output-dir",
    },
    {
        "id": "sort_tetrode_snippets_ms5_scheme1",
        "category": "Plexon 片段分选 (Plexon Snippet Sorting)",
        "display_name": "PLX 片段 MS5 Scheme 1 分选",
        "subtitle": "全量无降采样 Isosplit6 聚类 + Plan A 四线并集保留",
        "script_filename": "sort_tetrode_snippets_ms5_scheme1.py",
        "supports_batch": True,
        "batch_input_param": "--data-path",
        "batch_output_param": "--output-dir",
    },
    {
        "id": "sort_tetrode_snippets_waveclus3",
        "category": "Plexon 片段分选 (Plexon Snippet Sorting)",
        "display_name": "PLX 片段 Wave_clus 3.0 SPC 分选",
        "subtitle": "Haar 小波 + Lilliefors KS + 官方超顺磁聚类 (cluster_64 / MATLAB 并行)",
        "script_filename": "sort_tetrode_snippets_waveclus3.py",
        "supports_batch": True,
        "batch_input_param": "--data-path",
        "batch_output_param": "--output-dir",
    },
    {
        "id": "sort_tetrode_snippets",
        "category": "Plexon 片段分选 (Plexon Snippet Sorting)",
        "display_name": "PLX 片段基础分选 (Intersection Legacy)",
        "subtitle": "原始四线交集基础分选脚本 (经典向后兼容版本)",
        "script_filename": "sort_tetrode_snippets.py",
        "supports_batch": True,
        "batch_input_param": "--data-path",
        "batch_output_param": "--output-dir",
    },
    {
        "id": "convert_mclust_to_phy",
        "category": "MClust 迁移与 Phy 精修 (MClust & Phy)",
        "display_name": "MClust 4.4 转 Phy 格式",
        "subtitle": "将 .ntt / FD/*.clu / .t64/.t 精修簇无损迁移到 Phy 2.1.0",
        "script_filename": "convert_mclust_to_phy.py",
        "supports_batch": True,
        "batch_input_param": "--input-dir",
        "batch_output_param": "--output-dir",
    },
    {
        "id": "launch_phy",
        "category": "MClust 迁移与 Phy 精修 (MClust & Phy)",
        "display_name": "启动 Phy 2.1.0 人工精修界面",
        "subtitle": "绕过 WDAC/Device Guard，加载 9 大重聚类 + 9 大去噪/官方QC + 导出扩展 + 现场热修复",
        "script_filename": "launch_phy.py",
        "supports_batch": False,
        "interactive_gui": True,
    },
    {
        "id": "cache_phy_waveforms",
        "category": "MClust 迁移与 Phy 精修 (MClust & Phy)",
        "display_name": "补缓存 Phy 波形点云",
        "subtitle": "为已有 sorting_analyzer + phy_export 目录生成 _phy_spikes_subset.*",
        "script_filename": "cache_phy_waveforms.py",
        "supports_batch": True,
        "batch_input_param": "--result-dir",
        "batch_output_param": None,
    },
    {
        "id": "install_phy_plugins",
        "category": "MClust 迁移与 Phy 精修 (MClust & Phy)",
        "display_name": "一键安装/更新 Phy 插件与二进制",
        "subtitle": "同步 invivo_tetrode_plugins、invivo_curation_plugins、invivo_export_plugins、klustakwik 与 cluster_64 到 ~/.phy/",
        "script_filename": "install_phy_plugins.py",
        "supports_batch": False,
    },
    {
        "id": "export_phy_results",
        "category": "多格式导出与数据体检 (Export & Diagnostics)",
        "display_name": "Phy 结果多格式批量导出",
        "subtitle": "NWB / Pynapple / IBL ALF / MATLAB / CellExplorer / HDF5 / Parquet / NetCDF / Clusterless",
        "script_filename": "export_phy_results.py",
        "supports_batch": True,
        "batch_input_param": "phy_dir",
        "batch_output_param": "--output-dir",
    },
    {
        "id": "check_plx_duration",
        "category": "多格式导出与数据体检 (Export & Diagnostics)",
        "display_name": "Plexon .plx 时长与通道体检",
        "subtitle": "快速解析 .plx 硬件头信息、时钟采样率、Spike 总数与 LFP 连续流时长",
        "script_filename": "check_plx_duration.py",
        "supports_batch": True,
        "batch_input_param": "plx_path",
        "batch_output_param": None,
    },
)


def resolve_scripts_root(base_dir: Path | None = None) -> Path:
    """Locate the directory containing the legacy scripts (`v1.x` root or `scripts/`)."""
    candidates: list[Path] = []
    if base_dir is not None:
        candidates.append(Path(base_dir).resolve())
    here = Path(__file__).resolve().parent
    candidates.extend([here.parent, Path.cwd(), Path.cwd() / "scripts", Path.cwd() / "in_vivo_ephys_suite" / "scripts"])
    for cand in candidates:
        if (cand / "sort_silicon_probe.py").is_file() or (cand / "sort_tetrode_snippets.py").is_file():
            return cand
    return here.parent


def _resolve_ast_source(script_path: Path) -> Path:
    """If `script_path` is a thin wrapper in `scripts/`, resolve its engine implementation for AST."""
    src = script_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(script_path))
    has_add_arg = any(
        isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "add_argument"
        for n in ast.walk(tree)
    )
    if has_add_arg:
        return script_path
    engine_cand = script_path.parent.parent / "src" / "neuroflow_ephys" / "engines" / script_path.name
    if engine_cand.is_file():
        return engine_cand
    return script_path


def _eval_ast_literal(node: ast.AST | None) -> Any:
    """Safely evaluate constant, list, tuple, or signed numeric AST nodes."""
    if node is None:
        return None
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        v = _eval_ast_literal(node.operand)
        return -v if isinstance(v, (int, float)) else None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        return _eval_ast_literal(node.operand)
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_eval_ast_literal(elt) for elt in node.elts]
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_eval_ast_literal(node.value)}.{node.attr}"
    return None


def _infer_path_metadata(name: str) -> tuple[str | None, str]:
    """Infer `(path_kind, file_filter)` from parameter flag/positional name."""
    low = name.lower()
    if low == "--data-path":
        return "file_or_dir", "Ephys Recordings (*.plx *.rhd *.rhs *.bin *.dat *.continuous);;All Files (*)"
    if low in ("--output-dir",):
        return "save_dir", "All Files (*)"
    if low in ("--input-dir", "--result-dir", "phy_dir", "--waveclus-path"):
        return "dir", "All Files (*)"
    if low in ("--probe-file",):
        return "file", "Probe Geometry (*.json *.prb);;All Files (*)"
    if low in ("--plx-path", "plx_path"):
        return "file", "Plexon Recording (*.plx);;All Files (*)"
    if low in ("--matlab-exe",):
        return "file", "MATLAB Executable (*.exe);;All Files (*)"
    if low in ("--dlc-csv", "--events-csv", "--ttl-csv"):
        return "file", "Table Files (*.csv *.tsv);;All Files (*)"
    if low in ("--preset",):
        return "file", "JSON Preset (*.json);;All Files (*)"
    if "dir" in low and "out" in low:
        return "save_dir", "All Files (*)"
    if "dir" in low:
        return "dir", "All Files (*)"
    if "path" in low or "file" in low:
        return "file", "All Files (*)"
    return None, "All Files (*)"


def _auto_assign_group(name: str) -> str:
    """Assign a clear bilingual group for scripts that do not use `add_argument_group`."""
    low = name.lower()
    if any(
        k in low
        for k in (
            "data-path",
            "input-dir",
            "output-dir",
            "result-dir",
            "phy_dir",
            "plx",
            "format",
            "n-channels",
            "sampling",
            "duration",
            "uv-per-bit",
            "tetrodes",
            "ntt-stems",
            "probe-pitch",
            "probe-file",
            "probe-type",
            "channel-groups",
            "channel-index-base",
            "stream-id",
            "binary-dtype",
            "gain-to-uv",
            "start-sec",
            "end-sec",
        )
    ):
        return "1. 输入输出与探针设置 / I/O & Probe"
    if any(
        k in low
        for k in (
            "freq",
            "notch",
            "phase",
            "bad-channel",
            "max-bad-channel",
            "allow-high-bad",
            "remove-channel",
            "car",
            "motion-preset",
            "artifact-removal",
            "cache-preprocessed",
            "subtract-baseline",
            "align",
            "edge-pad",
            "skip-alignment",
            "skip-stage1",
            "tolerance-samples",
            "normalize-wires",
            "t-match",
            "feature-window",
            "artifact-",
            "sync-",
        )
    ):
        return "2. 预处理与波形对齐 / Preprocessing & Alignment"
    if any(
        k in low
        for k in (
            "sorter",
            "ks4",
            "ms5",
            "tdc2",
            "nblocks",
            "detect-",
            "min-amplitude",
            "npca",
            "block-duration",
            "classifier",
            "scheme3",
            "large-cluster",
            "max-cluster-samples",
            "waveclus",
            "matlab",
            "features",
            "scales",
            "min-inputs",
            "max-inputs",
            "temp",
            "sw-cycles",
            "k-near",
            "min-clus",
            "c-ov",
            "elbow",
            "max-spk",
            "template-",
            "force-",
            "mode",
            "overlap-policy",
            "curated-only",
            "group-by-shank",
            "cluster-engine",
            "cluster-engine",
            "kk-",
            "hdbscan-",
            "wc-",
        )
    ):
        return "3. 分选与聚类算法 / Sorting & Clustering"
    if any(
        k in low
        for k in (
            "waveform",
            "qc-",
            "curation-",
            "unitrefine-",
            "auto-merge",
            "duplicated-spikes",
            "duplicate-censored",
            "redundant-threshold",
            "remove-redundant-units",
            "similarity-method",
            "apply-auto-groups",
            "copy-binary",
            "duplicated",
            "duplicate",
            "formats",
            "groups",
            "clusters",
            "bin-ms",
            "smooth-ms",
            "clusterless",
            "si-analyzer",
            "dlc",
            "events-csv",
            "ttl-csv",
            "subject-id",
            "session-id",
            "brain-region",
            "preset",
            "sync-catalog",
            "latest",
            "list-formats",
            "all",
            "save-full",
            "make-waveclus-plots",
            "save-waveclus-outputs",
        )
    ):
        return "4. 质控、波形与导出 / QC, Waveforms & Export"
    return "5. 并发性能与全局选项 / Runtime & Seeds"


def introspect_script_params(script_path: Path) -> list[ParamSpec]:
    """Parse all `add_argument(...)` calls from a script (or its v2 engine) via AST."""
    ast_path = _resolve_ast_source(script_path)
    src = ast_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(ast_path))

    group_vars: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            val = node.value
            if isinstance(val, ast.Call) and isinstance(val.func, ast.Attribute) and val.func.attr == "add_argument_group":
                if val.args:
                    title = _eval_ast_literal(val.args[0])
                    if isinstance(title, str):
                        group_vars[node.targets[0].id] = title

    params: list[ParamSpec] = []
    seen_names: set[str] = set()

    # Walk statements in source order by line number so form order matches argparse order
    calls: list[ast.Call] = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "add_argument"
    ]
    calls.sort(key=lambda c: getattr(c, "lineno", 0))

    for call in calls:
        flags = tuple(
            str(v)
            for a in call.args
            for v in [_eval_ast_literal(a)]
            if isinstance(v, str)
        )
        if not flags:
            continue

        # Canonical name: longest `--...` flag if optional, else positional name
        opt_flags = [f for f in flags if f.startswith("-")]
        if opt_flags:
            is_positional = False
            name = max(opt_flags, key=len)
            dest = name.lstrip("-").replace("-", "_")
        else:
            is_positional = True
            name = flags[0]
            dest = name

        if name in seen_names:
            continue
        seen_names.add(name)

        kw: dict[str, Any] = {}
        for k in call.keywords:
            if k.arg is not None:
                kw[k.arg] = _eval_ast_literal(k.value)

        if "dest" in kw and isinstance(kw["dest"], str):
            dest = kw["dest"]

        raw_action = kw.get("action", "store")
        if raw_action in ("argparse.BooleanOptionalAction", "BooleanOptionalAction"):
            action = "boolean_optional"
        elif raw_action in ("store_true", "store_false"):
            action = str(raw_action)
        else:
            action = "store"

        default = kw.get("default")
        if action == "store_true" and default is None:
            default = False
        elif action == "store_false" and default is None:
            default = True

        choices = kw.get("choices")
        if not isinstance(choices, list):
            choices = None

        nargs = kw.get("nargs")
        raw_type = kw.get("type")

        if action in ("store_true", "store_false", "boolean_optional"):
            value_type = "bool"
        elif choices is not None:
            value_type = "choice"
        elif nargs in ("+", "*"):
            value_type = "list_int" if raw_type == "int" else "list_str"
        elif raw_type == "int" or (raw_type is None and isinstance(default, int) and not isinstance(default, bool)):
            value_type = "int"
        elif raw_type == "float" or (raw_type is None and isinstance(default, float)):
            value_type = "float"
        else:
            value_type = "str"

        required = bool(kw.get("required", False))
        if is_positional and nargs not in ("?", "*"):
            required = True

        help_text = str(kw.get("help") or "")
        # Resolve group title if attached to an argument_group variable
        group_name = None
        if isinstance(call.func.value, ast.Name) and call.func.value.id in group_vars:
            group_name = group_vars[call.func.value.id]
        if not group_name:
            group_name = _auto_assign_group(name)

        path_kind, file_filter = _infer_path_metadata(name)

        params.append(
            ParamSpec(
                name=name,
                dest=dest,
                is_positional=is_positional,
                group=group_name,
                value_type=value_type,
                default=default,
                required=required,
                choices=choices,
                action=action,
                nargs=nargs,
                help_text=help_text,
                path_kind=path_kind,
                file_filter=file_filter,
                flags=flags,
            )
        )
    return params


def _launch_phy_params() -> list[ParamSpec]:
    return [
        ParamSpec(
            name="params_or_phy_dir",
            dest="params_or_phy_dir",
            is_positional=True,
            group="1. 目标 Phy 目录或 params.py / Target Phy Directory",
            value_type="str",
            default="",
            required=True,
            help_text="Path to Phy export folder (containing params.py) or directly to params.py.",
            path_kind="file_or_dir",
            file_filter="Phy params.py (params.py);;All Files (*)",
            flags=("params_or_phy_dir",),
        ),
        ParamSpec(
            name="--n-spikes-waveforms",
            dest="n_spikes_waveforms",
            is_positional=False,
            group="2. 显示配置 / Display Settings",
            value_type="int",
            default=5000,
            required=False,
            help_text="Number of raw spike waveforms per cluster displayed in Phy WaveformView.",
            flags=("--n-spikes-waveforms",),
        ),
    ]


def discover_all_script_specs(scripts_root: Path | None = None) -> list[ScriptSpec]:
    """Discover all available legacy & workbench scripts and their complete parameter specs."""
    root = resolve_scripts_root(scripts_root)
    specs: list[ScriptSpec] = []
    for entry in _SCRIPT_CATALOG:
        sp = root / entry["script_filename"]
        if not sp.is_file():
            continue
        if entry["id"] == "launch_phy":
            params = _launch_phy_params()
            ast_src = sp
        elif entry["id"] == "install_phy_plugins":
            params = []
            ast_src = sp
        else:
            ast_src = _resolve_ast_source(sp)
            params = introspect_script_params(sp)

        specs.append(
            ScriptSpec(
                id=entry["id"],
                category=entry["category"],
                display_name=entry["display_name"],
                subtitle=entry["subtitle"],
                script_filename=entry["script_filename"],
                script_path=sp,
                source_for_ast=ast_src,
                params=params,
                supports_batch=bool(entry.get("supports_batch", False)),
                batch_input_param=entry.get("batch_input_param"),
                batch_output_param=entry.get("batch_output_param"),
                interactive_gui=bool(entry.get("interactive_gui", False)),
            )
        )
    return specs


def _values_equal(a: Any, b: Any) -> bool:
    if a is None and b is None:
        return True
    if type(a) is bool or type(b) is bool:
        return bool(a) is bool(b) if (isinstance(a, bool) and isinstance(b, bool)) else False
    return a == b


def build_cli_args(spec: ScriptSpec, values: dict[str, Any], extra_args: str = "") -> list[str]:
    """Construct exact CLI `argv` list (excluding `python` and script path) from form values."""
    positionals: list[str] = []
    options: list[str] = []

    if spec.id == "launch_phy":
        raw_target = str(values.get("params_or_phy_dir") or "").strip()
        if not raw_target:
            raise ValueError("Missing required parameter: params_or_phy_dir")
        p = Path(raw_target)
        if p.is_dir() and (p / "params.py").is_file():
            raw_target = str(p / "params.py")
        positionals.append(raw_target)
        n_wf = values.get("--n-spikes-waveforms", 5000)
        if n_wf is not None and int(n_wf) != 5000:
            options.extend(["--n-spikes-waveforms", str(int(n_wf))])
        if extra_args.strip():
            options.extend(shlex.split(extra_args.strip(), posix=False))
        return positionals + options

    for p in spec.params:
        val = values.get(p.name, p.default)

        if p.is_positional:
            if val is None or (isinstance(val, str) and not val.strip()):
                if p.required:
                    raise ValueError(f"Missing required argument: {p.name}")
                continue
            positionals.append(str(val).strip())
            continue

        if p.action == "boolean_optional":
            bval = bool(p.default) if val is None else bool(val)
            bdef = bool(p.default)
            if bval != bdef:
                if bval:
                    options.append(p.name)
                else:
                    neg_flag = "--no-" + p.name.lstrip("-")
                    options.append(neg_flag)
            continue

        if p.action == "store_true":
            if bool(val):
                options.append(p.name)
            continue

        if p.action == "store_false":
            if not bool(val):
                options.append(p.name)
            continue

        # Standard store argument
        if p.nargs in ("+", "*"):
            if isinstance(val, str):
                items = [tok for tok in shlex.split(val, posix=False) if tok]
            elif isinstance(val, (list, tuple)):
                items = [str(x).strip() for x in val if str(x).strip()]
            else:
                items = []
            if not items:
                continue
            if p.default is not None and isinstance(p.default, (list, tuple)) and items == [str(x) for x in p.default]:
                continue
            options.append(p.name)
            options.extend(items)
            continue

        if val is None or (isinstance(val, str) and not val.strip()):
            if p.required:
                raise ValueError(f"Missing required parameter: {p.name}")
            continue

        # Skip unchanged optional default to keep generated CLI clean & readable
        if not p.required and _values_equal(val, p.default):
            continue

        options.extend([p.name, str(val).strip() if isinstance(val, str) else str(val)])

    if extra_args.strip():
        options.extend(shlex.split(extra_args.strip(), posix=False))

    return positionals + options


def build_full_command(
    spec: ScriptSpec,
    values: dict[str, Any],
    *,
    python_exe: str | None = None,
    extra_args: str = "",
) -> list[str]:
    """Return `[python_exe, script_path, *cli_args]`."""
    exe = python_exe or sys.executable
    return [exe, str(spec.script_path), *build_cli_args(spec, values, extra_args=extra_args)]


def build_batch_jobs(
    spec: ScriptSpec,
    input_paths: list[str],
    output_root: str | None,
    base_values: dict[str, Any],
    extra_args: str = "",
) -> list[tuple[str, dict[str, Any], list[str]]]:
    """Build per-input `(job_title, job_values, argv)` tuples for batch concurrent submission."""
    if not spec.supports_batch or not spec.batch_input_param:
        raise ValueError(f"Script {spec.id} does not support batch mode.")
    cleaned_inputs = [str(p).strip() for p in input_paths if str(p).strip()]
    if not cleaned_inputs:
        raise ValueError("Batch input list is empty.")

    out_root_path = Path(output_root).expanduser() if output_root and output_root.strip() else None
    used_stems: dict[str, int] = {}
    jobs: list[tuple[str, dict[str, Any], list[str]]] = []

    for raw_in in cleaned_inputs:
        in_path = Path(raw_in)
        stem = in_path.stem or in_path.name or "item"
        idx = used_stems.get(stem, 0) + 1
        used_stems[stem] = idx
        unique_stem = stem if idx == 1 else f"{stem}_{idx}"

        job_vals = dict(base_values)
        job_vals[spec.batch_input_param] = raw_in

        if spec.batch_output_param:
            if out_root_path is not None:
                job_vals[spec.batch_output_param] = str(out_root_path / f"{unique_stem}_{spec.id}")
            else:
                # Derive sibling output dir next to input so parallel jobs never collide
                base_parent = in_path.parent if in_path.is_file() or in_path.suffix else in_path.parent
                job_vals[spec.batch_output_param] = str(base_parent / f"{unique_stem}_{spec.id}")

        argv = build_cli_args(spec, job_vals, extra_args=extra_args)
        title = f"{spec.id} | {in_path.name}"
        jobs.append((title, job_vals, argv))

    return jobs
