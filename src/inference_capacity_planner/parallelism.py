"""Tensor-parallel memory estimation with KV head sharding and replication."""

from __future__ import annotations

import math
from dataclasses import dataclass

from inference_capacity_planner.capacity import (
    RuntimeOverheadBreakdown,
    RuntimeOverheadConfig,
    compute_runtime_overhead,
)
from inference_capacity_planner.hardware import GPUSpec
from inference_capacity_planner.kv_cache import KVCacheEstimate, estimate_kv_cache_memory
from inference_capacity_planner.models import ModelSpec
from inference_capacity_planner.units import MemorySize
from inference_capacity_planner.weights import WeightMemoryEstimate, estimate_weight_memory


@dataclass(frozen=True, slots=True)
class TensorParallelConfig:
    """Tensor-parallel sharding and communication buffer assumptions.

    Attributes:
        tp_size: Number of GPUs participating in tensor parallelism (>= 1).
        nccl_workspace_gib: Per-GPU NCCL / collective communication workspace buffer
            added when ``tp_size > 1`` (0.0 when ``tp_size == 1``).
        replicated_weight_ratio: Fraction of model weights assumed replicated across
            all TP ranks (e.g. LayerNorm/RMSNorm parameters, rotary tables, small biases)
            rather than sharded evenly when ``tp_size > 1``.
    """

    tp_size: int = 1
    nccl_workspace_gib: float = 0.25
    replicated_weight_ratio: float = 0.02

    def __post_init__(self) -> None:
        if self.tp_size <= 0:
            raise ValueError(f"tp_size must be positive, got {self.tp_size}")
        if self.nccl_workspace_gib < 0:
            raise ValueError(f"nccl_workspace_gib must be >= 0, got {self.nccl_workspace_gib}")
        if self.replicated_weight_ratio < 0 or self.replicated_weight_ratio > 1.0:
            raise ValueError(
                f"replicated_weight_ratio must be in [0, 1], got {self.replicated_weight_ratio}"
            )


@dataclass(frozen=True, slots=True)
class TensorParallelCapacityEstimate:
    """Per-GPU and aggregate memory estimate for tensor-parallel serving."""

    model: ModelSpec
    gpu: GPUSpec
    tp_config: TensorParallelConfig
    overhead_config: RuntimeOverheadConfig
    total_weights: WeightMemoryEstimate
    weights_per_gpu: MemorySize
    kv_cache_per_gpu: KVCacheEstimate
    kv_cache_cluster_total: MemorySize
    kv_heads_per_rank: int
    kv_replication_factor: int
    runtime_overhead_per_gpu: RuntimeOverheadBreakdown
    nccl_workspace_per_gpu: MemorySize
    total_required_per_gpu: MemorySize
    gpu_total_vram: MemorySize
    gpu_usable_vram: MemorySize
    headroom_bytes_per_gpu: int
    fits: bool
    vram_utilization_ratio: float
    usable_utilization_ratio: float
    notes: tuple[str, ...]


def resolve_kv_sharding(model: ModelSpec, tp_size: int) -> tuple[int, int]:
    """Determine (kv_heads_per_rank, kv_replication_factor) for tensor parallelism.

    Standard Megatron/vLLM tensor-parallel head partitioning rules:
    - Query heads must be divisible by ``tp_size``.
    - If ``tp_size <= num_key_value_heads``, ``num_key_value_heads`` must be
      divisible by ``tp_size``, yielding ``num_key_value_heads // tp_size`` KV
      heads per rank and ``kv_replication_factor = 1``.
    - If ``tp_size > num_key_value_heads``, ``tp_size`` must be divisible by
      ``num_key_value_heads``; each rank holds 1 KV head and each KV head is
      replicated across ``tp_size // num_key_value_heads`` ranks.
    """
    if tp_size <= 0:
        raise ValueError(f"tp_size must be positive, got {tp_size}")
    if tp_size == 1:
        return model.num_key_value_heads, 1

    if model.num_attention_heads % tp_size != 0:
        raise ValueError(
            f"tp_size ({tp_size}) must evenly divide num_attention_heads "
            f"({model.num_attention_heads}) for model {model.name!r}"
        )

    if tp_size <= model.num_key_value_heads:
        if model.num_key_value_heads % tp_size != 0:
            raise ValueError(
                f"tp_size ({tp_size}) must evenly divide num_key_value_heads "
                f"({model.num_key_value_heads}) for model {model.name!r}"
            )
        return model.num_key_value_heads // tp_size, 1

    if tp_size % model.num_key_value_heads != 0:
        raise ValueError(
            f"When tp_size ({tp_size}) exceeds num_key_value_heads "
            f"({model.num_key_value_heads}), tp_size must be a multiple of "
            f"num_key_value_heads for KV head replication."
        )
    return 1, tp_size // model.num_key_value_heads


def estimate_tensor_parallel_capacity(
    model: ModelSpec,
    gpu: GPUSpec,
    *,
    tp_size: int = 1,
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
    tp_config: TensorParallelConfig | None = None,
) -> TensorParallelCapacityEstimate:
    """Estimate per-GPU memory capacity under tensor parallelism (TP)."""
    tp_cfg = tp_config if tp_config is not None else TensorParallelConfig(tp_size=tp_size)
    cfg = overhead_config if overhead_config is not None else RuntimeOverheadConfig()

    kv_heads_per_rank, kv_replication_factor = resolve_kv_sharding(model, tp_cfg.tp_size)

    total_weights = estimate_weight_memory(
        model,
        precision=weight_precision,
        bits_per_parameter=bits_per_parameter,
        metadata_overhead_ratio=metadata_overhead_ratio,
        include_metadata=include_quant_metadata,
    )

    if tp_cfg.tp_size == 1:
        weights_per_gpu = total_weights.total
        nccl_workspace = MemorySize(0)
    else:
        replicated = total_weights.total.num_bytes * tp_cfg.replicated_weight_ratio
        sharded = total_weights.total.num_bytes * (1.0 - tp_cfg.replicated_weight_ratio)
        weights_per_gpu = MemorySize(math.ceil(replicated + sharded / tp_cfg.tp_size))
        nccl_workspace = MemorySize.from_gib(tp_cfg.nccl_workspace_gib)

    kv_per_gpu = estimate_kv_cache_memory(
        model,
        sequence_length=sequence_length,
        batch_size=batch_size,
        dtype=kv_cache_dtype,
        num_kv_heads_override=kv_heads_per_rank,
        apply_sliding_window=apply_sliding_window,
        block_size=kv_block_size,
    )
    kv_cluster_total = MemorySize(kv_per_gpu.total.num_bytes * tp_cfg.tp_size)

    runtime_overhead = compute_runtime_overhead(
        weights_per_gpu.num_bytes,
        kv_per_gpu.total.num_bytes,
        cfg,
    )
    total_required_per_gpu = (
        weights_per_gpu + kv_per_gpu.total + runtime_overhead.total + nccl_workspace
    )
    usable_vram = MemorySize(math.floor(gpu.vram.num_bytes * cfg.gpu_memory_utilization))
    headroom_bytes = usable_vram.num_bytes - total_required_per_gpu.num_bytes

    notes: list[str] = [*total_weights.notes, *kv_per_gpu.notes]
    if tp_cfg.tp_size > 1:
        notes.append(
            f"TP={tp_cfg.tp_size}: {kv_heads_per_rank} KV head(s)/GPU "
            f"(KV replication factor = {kv_replication_factor}x)."
        )
        if kv_replication_factor > 1:
            notes.append(
                f"Because tp_size ({tp_cfg.tp_size}) > num_key_value_heads "
                f"({model.num_key_value_heads}), KV heads are replicated across ranks, "
                "increasing aggregate cluster KV memory."
            )
        notes.append(
            "TP model assumes homogeneous GPUs and does not estimate NVLink/PCIe all-reduce "
            "latency or throughput scaling."
        )
    notes.append("All figures are analytical estimates, not hardware-measured telemetry.")

    return TensorParallelCapacityEstimate(
        model=model,
        gpu=gpu,
        tp_config=tp_cfg,
        overhead_config=cfg,
        total_weights=total_weights,
        weights_per_gpu=weights_per_gpu,
        kv_cache_per_gpu=kv_per_gpu,
        kv_cache_cluster_total=kv_cluster_total,
        kv_heads_per_rank=kv_heads_per_rank,
        kv_replication_factor=kv_replication_factor,
        runtime_overhead_per_gpu=runtime_overhead,
        nccl_workspace_per_gpu=nccl_workspace,
        total_required_per_gpu=total_required_per_gpu,
        gpu_total_vram=gpu.vram,
        gpu_usable_vram=usable_vram,
        headroom_bytes_per_gpu=headroom_bytes,
        fits=headroom_bytes >= 0,
        vram_utilization_ratio=total_required_per_gpu.num_bytes / gpu.vram.num_bytes,
        usable_utilization_ratio=total_required_per_gpu.num_bytes / usable_vram.num_bytes,
        notes=tuple(notes),
    )


def estimate_tp_max_concurrency(
    model: ModelSpec,
    gpu: GPUSpec,
    *,
    tp_size: int = 1,
    sequence_length: int = 4096,
    weight_precision: str = "bf16",
    kv_cache_dtype: str = "bf16",
    bits_per_parameter: float | None = None,
    metadata_overhead_ratio: float | None = None,
    include_quant_metadata: bool = True,
    apply_sliding_window: bool = False,
    kv_block_size: int | None = None,
    overhead_config: RuntimeOverheadConfig | None = None,
    tp_config: TensorParallelConfig | None = None,
) -> tuple[int, TensorParallelCapacityEstimate | None]:
    """Return (max_concurrency, estimate_at_max) for tensor-parallel deployment."""
    tp_cfg = tp_config if tp_config is not None else TensorParallelConfig(tp_size=tp_size)
    cfg = overhead_config if overhead_config is not None else RuntimeOverheadConfig()

    def _eval(batch: int) -> TensorParallelCapacityEstimate:
        return estimate_tensor_parallel_capacity(
            model,
            gpu,
            sequence_length=sequence_length,
            batch_size=batch,
            weight_precision=weight_precision,
            kv_cache_dtype=kv_cache_dtype,
            bits_per_parameter=bits_per_parameter,
            metadata_overhead_ratio=metadata_overhead_ratio,
            include_quant_metadata=include_quant_metadata,
            apply_sliding_window=apply_sliding_window,
            kv_block_size=kv_block_size,
            overhead_config=cfg,
            tp_config=tp_cfg,
        )

    first = _eval(1)
    if not first.fits:
        return 0, None

    low = 1
    high = 2
    while _eval(high).fits:
        low = high
        high *= 2

    while low < high:
        mid = (low + high + 1) // 2
        if _eval(mid).fits:
            low = mid
        else:
            high = mid - 1

    return low, _eval(low)
