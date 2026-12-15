"""Lightweight, CPU-only LLM inference memory and GPU capacity planner."""

from inference_capacity_planner.capacity import (
    CapacityEstimate,
    RuntimeOverheadBreakdown,
    RuntimeOverheadConfig,
    compute_runtime_overhead,
    estimate_capacity,
)
from inference_capacity_planner.catalog import (
    GPU_ALIASES,
    GPU_CATALOG,
    MODEL_CATALOG,
    get_gpu,
    get_model,
    list_gpus,
    list_models,
)
from inference_capacity_planner.formatting import (
    capacity_to_dict,
    dumps_json,
    format_capacity_human,
    format_gpus_human,
    format_max_concurrency_human,
    format_max_context_human,
    format_models_human,
    gpus_to_dict,
    max_concurrency_to_dict,
    max_context_to_dict,
    models_to_dict,
)
from inference_capacity_planner.hardware import GPUSpec
from inference_capacity_planner.hf_config import (
    UnsupportedArchitectureError,
    load_model_spec_from_hf_config,
    load_model_spec_from_hf_dict,
)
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
from inference_capacity_planner.scenarios import (
    ScenarioComparisonRow,
    compare_scenarios,
    comparison_to_dict,
    format_comparison_human,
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
    "GPU_ALIASES",
    "GPU_CATALOG",
    "KV_CACHE_DTYPES",
    "MODEL_CATALOG",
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
    "ScenarioComparisonRow",
    "TensorParallelCapacityEstimate",
    "TensorParallelConfig",
    "UnsupportedArchitectureError",
    "WeightMemoryEstimate",
    "WeightPrecisionSpec",
    "__version__",
    "capacity_to_dict",
    "compare_scenarios",
    "comparison_to_dict",
    "compute_runtime_overhead",
    "dumps_json",
    "estimate_capacity",
    "estimate_kv_cache_memory",
    "estimate_max_concurrency",
    "estimate_max_context_length",
    "estimate_tensor_parallel_capacity",
    "estimate_tp_max_concurrency",
    "estimate_weight_memory",
    "format_capacity_human",
    "format_comparison_human",
    "format_gpus_human",
    "format_max_concurrency_human",
    "format_max_context_human",
    "format_models_human",
    "gb_to_bytes",
    "get_gpu",
    "get_model",
    "gib_to_bytes",
    "gpus_to_dict",
    "list_gpus",
    "list_models",
    "load_model_spec_from_hf_config",
    "load_model_spec_from_hf_dict",
    "max_concurrency_to_dict",
    "max_context_to_dict",
    "models_to_dict",
    "resolve_kv_cache_bytes_per_element",
    "resolve_kv_sharding",
    "resolve_weight_precision",
]
