"""Lightweight, CPU-only LLM inference memory and GPU capacity planner."""

from inference_capacity_planner.capacity import (
    CapacityEstimate,
    RuntimeOverheadBreakdown,
    RuntimeOverheadConfig,
    compute_runtime_overhead,
    estimate_capacity,
)
from inference_capacity_planner.hardware import GPUSpec
from inference_capacity_planner.kv_cache import (
    KV_CACHE_DTYPES,
    KVCacheEstimate,
    estimate_kv_cache_memory,
    resolve_kv_cache_bytes_per_element,
)
from inference_capacity_planner.models import AttentionType, ModelSpec
from inference_capacity_planner.parallelism import (
    TensorParallelCapacityEstimate,
    TensorParallelConfig,
    estimate_tensor_parallel_capacity,
    estimate_tp_max_concurrency,
    resolve_kv_sharding,
)
from inference_capacity_planner.solvers import (
    MaxConcurrencyResult,
    MaxContextResult,
    estimate_max_concurrency,
    estimate_max_context_length,
)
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
    "KV_CACHE_DTYPES",
    "WEIGHT_PRECISIONS",
    "AttentionType",
    "CapacityEstimate",
    "GPUSpec",
    "KVCacheEstimate",
    "MaxConcurrencyResult",
    "MaxContextResult",
    "MemorySize",
    "ModelSpec",
    "RuntimeOverheadBreakdown",
    "RuntimeOverheadConfig",
    "TensorParallelCapacityEstimate",
    "TensorParallelConfig",
    "WeightMemoryEstimate",
    "WeightPrecisionSpec",
    "__version__",
    "compute_runtime_overhead",
    "estimate_capacity",
    "estimate_kv_cache_memory",
    "estimate_max_concurrency",
    "estimate_max_context_length",
    "estimate_tensor_parallel_capacity",
    "estimate_tp_max_concurrency",
    "estimate_weight_memory",
    "gb_to_bytes",
    "gib_to_bytes",
    "resolve_kv_cache_bytes_per_element",
    "resolve_kv_sharding",
    "resolve_weight_precision",
]
