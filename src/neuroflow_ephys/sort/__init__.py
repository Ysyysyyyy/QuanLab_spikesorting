"""Continuous official spike sorters and protected legacy snippet/MClust adapters."""

from .adapters import run_mclust_adapter, run_snippet_adapter

__all__ = ["run_continuous_sorter", "run_mclust_adapter", "run_snippet_adapter"]


def __getattr__(name: str):
    if name == "run_continuous_sorter":
        from .continuous import run_continuous_sorter

        return run_continuous_sorter
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
