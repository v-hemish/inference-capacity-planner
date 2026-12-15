"""Lightweight, CPU-only LLM inference memory and GPU capacity planner."""

from inference_capacity_planner.models import AttentionType, ModelSpec
from inference_capacity_planner.units import (
    BYTES_PER_GB,
    BYTES_PER_GIB,
    BYTES_PER_MB,
    BYTES_PER_MIB,
    MemorySize,
    gb_to_bytes,
    gib_to_bytes,
)
from inference_capacity_planner.weights import (
    WEIGHT_PRECISIONS,
    WeightMemoryEstimate,
    WeightPrecisionSpec,
    estimate_weight_memory,
    resolve_weight_precision,
)

__version__ = "0.1.0"

__all__ = [
    "BYTES_PER_GB",
    "BYTES_PER_GIB",
    "BYTES_PER_MB",
    "BYTES_PER_MIB",
    "WEIGHT_PRECISIONS",
    "AttentionType",
    "MemorySize",
    "ModelSpec",
    "WeightMemoryEstimate",
    "WeightPrecisionSpec",
    "__version__",
    "estimate_weight_memory",
    "gb_to_bytes",
    "gib_to_bytes",
    "resolve_weight_precision",
]
