"""Runtime memory overhead modeling and single-GPU capacity estimation."""

from __future__ import annotations

import math
from dataclasses import dataclass

from inference_capacity_planner.hardware import GPUSpec
from inference_capacity_planner.kv_cache import KVCacheEstimate, estimate_kv_cache_memory
from inference_capacity_planner.models import ModelSpec
from inference_capacity_planner.units import MemorySize
from inference_capacity_planner.weights import WeightMemoryEstimate, estimate_weight_memory


@dataclass(frozen=True, slots=True)
class RuntimeOverheadConfig:
    """Configurable non-weight, non-KV runtime memory assumptions per GPU.

    These components are *approximations* rather than measured values; exact
    runtime overhead depends on the inference engine (vLLM, SGLang, TensorRT-LLM),
    CUDA version, batch shape, and CUDA graph capture settings.
    """

    cuda_context_gib: float = 0.75
    activation_workspace_gib: float = 0.50
    cuda_graphs_gib: float = 0.25
    allocator_fragmentation_ratio: float = 0.05
    gpu_memory_utilization: float = 0.90

    def __post_init__(self) -> None:
        if self.cuda_context_gib < 0:
            raise ValueError(f"cuda_context_gib must be >= 0, got {self.cuda_context_gib}")
        if self.activation_workspace_gib < 0:
            raise ValueError(
                f"activation_workspace_gib must be >= 0, got {self.activation_workspace_gib}"
            )
        if self.cuda_graphs_gib < 0:
            raise ValueError(f"cuda_graphs_gib must be >= 0, got {self.cuda_graphs_gib}")
        if self.allocator_fragmentation_ratio < 0 or self.allocator_fragmentation_ratio >= 1.0:
            raise ValueError(
                "allocator_fragmentation_ratio must be in [0, 1), "
                f"got {self.allocator_fragmentation_ratio}"
            )
        if self.gpu_memory_utilization <= 0 or self.gpu_memory_utilization > 1.0:
            raise ValueError(
                f"gpu_memory_utilization must be in (0, 1], got {self.gpu_memory_utilization}"
            )

    @property
    def fixed_overhead(self) -> MemorySize:
        return (
            MemorySize.from_gib(self.cuda_context_gib)
            + MemorySize.from_gib(self.activation_workspace_gib)
            + MemorySize.from_gib(self.cuda_graphs_gib)
        )


@dataclass(frozen=True, slots=True)
class RuntimeOverheadBreakdown:
    """Itemized estimated runtime overhead for one GPU."""

    cuda_context: MemorySize
    activation_workspace: MemorySize
    cuda_graphs: MemorySize
    allocator_fragmentation: MemorySize
    total: MemorySize


@dataclass(frozen=True, slots=True)
class CapacityEstimate:
    """Complete single-GPU inference memory breakdown and fit verdict."""

    model: ModelSpec
    gpu: GPUSpec
    weights: WeightMemoryEstimate
    kv_cache: KVCacheEstimate
    runtime_overhead: RuntimeOverheadBreakdown
    overhead_config: RuntimeOverheadConfig
    total_required: MemorySize
    gpu_total_vram: MemorySize
    gpu_usable_vram: MemorySize
    headroom_bytes: int
    fits: bool
    vram_utilization_ratio: float
    usable_utilization_ratio: float
    notes: tuple[str, ...]


def compute_runtime_overhead(
    weights_bytes: int,
    kv_cache_bytes: int,
    config: RuntimeOverheadConfig,
) -> RuntimeOverheadBreakdown:
    """Compute itemized fixed + fragmentation runtime overhead."""
    cuda_ctx = MemorySize.from_gib(config.cuda_context_gib)
    activations = MemorySize.from_gib(config.activation_workspace_gib)
    cuda_graphs = MemorySize.from_gib(config.cuda_graphs_gib)
    frag_bytes = math.ceil((weights_bytes + kv_cache_bytes) * config.allocator_fragmentation_ratio)
    frag = MemorySize(frag_bytes)
    total = cuda_ctx + activations + cuda_graphs + frag
    return RuntimeOverheadBreakdown(
        cuda_context=cuda_ctx,
        activation_workspace=activations,
        cuda_graphs=cuda_graphs,
        allocator_fragmentation=frag,
        total=total,
    )


def estimate_capacity(
    model: ModelSpec,
    gpu: GPUSpec,
    *,
    sequence_length: int = 4096,
    batch_size: int = 1,
    weight_precision: str = "bf16",
    kv_cache_dtype: str = "bf16",
    bits_per_parameter: float | None = None,
    metadata_overhead_ratio: float | None = None,
    include_quant_metadata: bool = True,
    apply_sliding_window: bool = False,
    kv_block_size: int | None = None,
    overhead_config: RuntimeOverheadConfig | None = None,
) -> CapacityEstimate:
    """Estimate single-GPU inference memory usage and whether the workload fits."""
    cfg = overhead_config if overhead_config is not None else RuntimeOverheadConfig()

    weights = estimate_weight_memory(
        model,
        precision=weight_precision,
        bits_per_parameter=bits_per_parameter,
        metadata_overhead_ratio=metadata_overhead_ratio,
        include_metadata=include_quant_metadata,
    )
    kv_cache = estimate_kv_cache_memory(
        model,
        sequence_length=sequence_length,
        batch_size=batch_size,
        dtype=kv_cache_dtype,
        apply_sliding_window=apply_sliding_window,
        block_size=kv_block_size,
    )
    runtime_overhead = compute_runtime_overhead(
        weights.total.num_bytes,
        kv_cache.total.num_bytes,
        cfg,
    )

    total_required = weights.total + kv_cache.total + runtime_overhead.total
    usable_vram = MemorySize(math.floor(gpu.vram.num_bytes * cfg.gpu_memory_utilization))
    headroom_bytes = usable_vram.num_bytes - total_required.num_bytes
    fits = headroom_bytes >= 0

    notes = [
        *weights.notes,
        *kv_cache.notes,
        (
            f"Usable VRAM budget is {cfg.gpu_memory_utilization * 100:.0f}% of total GPU VRAM "
            f"({usable_vram.format_both()})."
        ),
        "All figures are analytical estimates, not hardware-measured telemetry.",
    ]

    return CapacityEstimate(
        model=model,
        gpu=gpu,
        weights=weights,
        kv_cache=kv_cache,
        runtime_overhead=runtime_overhead,
        overhead_config=cfg,
        total_required=total_required,
        gpu_total_vram=gpu.vram,
        gpu_usable_vram=usable_vram,
        headroom_bytes=headroom_bytes,
        fits=fits,
        vram_utilization_ratio=total_required.num_bytes / gpu.vram.num_bytes,
        usable_utilization_ratio=total_required.num_bytes / usable_vram.num_bytes,
        notes=tuple(notes),
    )
