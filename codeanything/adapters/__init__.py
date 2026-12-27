from __future__ import annotations

from codeanything.adapters.base import (
    AdapterRegistry,
    GenericAdapter,
    RepresentationAdapter,
    collect_image_views,
)
from codeanything.adapters.chart import ChartAdapter
from codeanything.adapters.image_qa import ImageQAAdapter
from codeanything.adapters.math_opt import MathOptAdapter
from codeanything.adapters.mesh3d import Mesh3DAdapter
from codeanything.adapters.scientific_pipeline import ScientificPipelineAdapter
from codeanything.adapters.stateful_script import StatefulScriptAdapter
from codeanything.adapters.tabular import TabularAdapter
from codeanything.adapters.tikz import TikZAdapter

_DEFAULT_REGISTRY: AdapterRegistry | None = None


def build_default_registry() -> AdapterRegistry:
    """Register the benchmark adapters and the generic fallback."""
    reg = AdapterRegistry()
    for adapter in (
        ImageQAAdapter(),
        Mesh3DAdapter(),
        StatefulScriptAdapter(),
        TikZAdapter(),
        ChartAdapter(),
        TabularAdapter(),
        MathOptAdapter(),
        ScientificPipelineAdapter(),
        GenericAdapter(),
    ):
        reg.register(adapter)
    return reg


def get_default_registry() -> AdapterRegistry:
    global _DEFAULT_REGISTRY
    if _DEFAULT_REGISTRY is None:
        _DEFAULT_REGISTRY = build_default_registry()
    return _DEFAULT_REGISTRY


def register_adapter(adapter: RepresentationAdapter) -> RepresentationAdapter:
    """Register a custom user RepresentationAdapter into the global default registry."""
    return get_default_registry().register(adapter)


__all__ = [
    "AdapterRegistry",
    "RepresentationAdapter",
    "GenericAdapter",
    "collect_image_views",
    "build_default_registry",
    "get_default_registry",
    "register_adapter",
    "ImageQAAdapter",
    "TabularAdapter",
    "MathOptAdapter",
    "ScientificPipelineAdapter",
    "ChartAdapter",
    "Mesh3DAdapter",
    "StatefulScriptAdapter",
    "TikZAdapter",
]
