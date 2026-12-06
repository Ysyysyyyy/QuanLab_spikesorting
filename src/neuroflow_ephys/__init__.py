"""NeuroFlow Ephys: Modular extracellular electrophysiology sorting, curation, and catalog suite."""

from .config.io import export_json_schema, load_config
from .config.models import PipelineConfig
from .core.manifest import RunManifest, SortingResult
from .core.paths import PathResolver
from .version import __version__

__all__ = [
    "PathResolver",
    "PipelineConfig",
    "RunManifest",
    "SortingResult",
    "__version__",
    "export_json_schema",
    "load_config",
    "run_recipe",
]


def __getattr__(name: str):
    if name == "run_recipe":
        from .pipeline.runner import run_recipe

        return run_recipe
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
