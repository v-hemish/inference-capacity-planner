"""Analytical solvers for maximum concurrency and maximum context length."""

from __future__ import annotations

import math
from dataclasses import dataclass

from inference_capacity_planner.capacity import (
    CapacityEstimate,
    RuntimeOverheadConfig,
    estimate_capacity,
)
from inference_capacity_planner.hardware import GPUSpec
from inference_capacity_planner.kv_cache import estimate_kv_cache_memory
from inference_capacity_planner.models import ModelSpec
from inference_capacity_planner.units import MemorySize
from inference_capacity_planner.weights import estimate_weight_memory


@dataclass(frozen=True, slots=True)
class MaxConcurrencyResult:
    """Maximum concurrent sequences estimated to fit at a given sequence length."""

    max_concurrency: int
    sequence_length: int
    kv_budget: MemorySize
    kv_per_sequence: MemorySize
    capacity_at_max: CapacityEstimate | None
    notes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class MaxContextResult:
    """Maximum context length (tokens per sequence) estimated to fit at a target batch size."""

    max_context_tokens: int
    uncapped_memory_context_tokens: int
    capped_by_model_limit: bool
    batch_size: int
    kv_budget: MemorySize
    kv_per_token_across_batch: MemorySize
    capacity_at_max: CapacityEstimate | None
    notes: tuple[str, ...]


def _available_kv_budget_bytes(
    usable_vram_bytes: int,
    weights_bytes: int,
    cfg: RuntimeOverheadConfig,
) -> int:
    """Return conservative byte budget available for KV cache after weights and overhead."""
    fixed_bytes = cfg.fixed_overhead.num_bytes
    remaining_for_scaled = usable_vram_bytes - fixed_bytes
    if remaining_for_scaled <= 0:
        return 0
    # weights + kv + ceil((weights + kv) * frag) <= remaining_for_scaled
    max_weights_plus_kv = math.floor(
        remaining_for_scaled / (1.0 + cfg.allocator_fragmentation_ratio)
    )
    return max(0, max_weights_plus_kv - weights_bytes)


def estimate_max_concurrency(
    model: ModelSpec,
    gpu: GPUSpec,
    *,
    sequence_length: int = 4096,
    weight_precision: str = "bf16",
    kv_cache_dtype: str = "bf16",
    bits_per_parameter: float | None = None,
    metadata_overhead_ratio: float | None = None,
    include_quant_metadata: bool = True,
    apply_sliding_window: bool = False,
    kv_block_size: int | None = None,
    overhead_config: RuntimeOverheadConfig | None = None,
) -> MaxConcurrencyResult:
    """Solve for the maximum batch size / concurrent sequences that fit in usable VRAM.

    The solver guarantees exact consistency with ``estimate_capacity``: when
    ``max_concurrency > 0``, ``estimate_capacity(..., batch_size=max_concurrency).fits``
    is ``True`` and ``batch_size=max_concurrency + 1`` does not fit.
    """
    if sequence_length <= 0:
        raise ValueError(f"sequence_length must be positive, got {sequence_length}")

    cfg = overhead_config if overhead_config is not None else RuntimeOverheadConfig()
    weights = estimate_weight_memory(
        model,
        precision=weight_precision,
        bits_per_parameter=bits_per_parameter,
        metadata_overhead_ratio=metadata_overhead_ratio,
        include_metadata=include_quant_metadata,
    )
    single_seq_kv = estimate_kv_cache_memory(
        model,
        sequence_length=sequence_length,
        batch_size=1,
        dtype=kv_cache_dtype,
        apply_sliding_window=apply_sliding_window,
        block_size=kv_block_size,
    )

    usable_vram_bytes = math.floor(gpu.vram.num_bytes * cfg.gpu_memory_utilization)
    kv_budget_bytes = _available_kv_budget_bytes(usable_vram_bytes, weights.total.num_bytes, cfg)

    if kv_budget_bytes == 0 or single_seq_kv.per_sequence.num_bytes == 0:
        return MaxConcurrencyResult(
            max_concurrency=0,
            sequence_length=sequence_length,
            kv_budget=MemorySize(0),
            kv_per_sequence=single_seq_kv.per_sequence,
            capacity_at_max=None,
            notes=(
                "Model weights plus fixed runtime overhead exceed usable GPU VRAM; "
                "zero concurrent sequences fit on this single GPU.",
            ),
        )

    approx_batch = kv_budget_bytes // single_seq_kv.per_sequence.num_bytes

    def _fits(batch: int) -> CapacityEstimate:
        return estimate_capacity(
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
        )

    # Adjust by +-1 for ceiling rounding in fragmentation/KV math
    best_batch = max(0, approx_batch)
    best_est: CapacityEstimate | None = None

    while best_batch > 0:
        est = _fits(best_batch)
        if est.fits:
            best_est = est
            break
        best_batch -= 1

    if best_batch > 0 or approx_batch == 0:
        while True:
            nxt = _fits(best_batch + 1)
            if nxt.fits:
                best_batch += 1
                best_est = nxt
            else:
                break

    notes: list[str] = [
        "Assumes all concurrent requests simultaneously hold full KV cache for "
        f"{sequence_length} tokens (worst-case uniform sequence length, no prefix sharing).",
    ]
    if best_batch == 0:
        notes.append(
            "Insufficient usable VRAM remaining for even 1 sequence at the requested context."
        )

    return MaxConcurrencyResult(
        max_concurrency=best_batch,
        sequence_length=sequence_length,
        kv_budget=MemorySize(kv_budget_bytes),
        kv_per_sequence=single_seq_kv.per_sequence,
        capacity_at_max=best_est,
        notes=tuple(notes),
    )


def estimate_max_context_length(
    model: ModelSpec,
    gpu: GPUSpec,
    *,
    batch_size: int = 1,
    weight_precision: str = "bf16",
    kv_cache_dtype: str = "bf16",
    bits_per_parameter: float | None = None,
    metadata_overhead_ratio: float | None = None,
    include_quant_metadata: bool = True,
    kv_block_size: int | None = None,
    respect_model_max_position: bool = True,
    overhead_config: RuntimeOverheadConfig | None = None,
) -> MaxContextResult:
    """Solve for the maximum context length (tokens/sequence) that fits at ``batch_size``."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    cfg = overhead_config if overhead_config is not None else RuntimeOverheadConfig()
    weights = estimate_weight_memory(
        model,
        precision=weight_precision,
        bits_per_parameter=bits_per_parameter,
        metadata_overhead_ratio=metadata_overhead_ratio,
        include_metadata=include_quant_metadata,
    )
    one_token_kv = estimate_kv_cache_memory(
        model,
        sequence_length=1,
        batch_size=batch_size,
        dtype=kv_cache_dtype,
    )
    bytes_per_token_batch = one_token_kv.total.num_bytes

    usable_vram_bytes = math.floor(gpu.vram.num_bytes * cfg.gpu_memory_utilization)
    kv_budget_bytes = _available_kv_budget_bytes(usable_vram_bytes, weights.total.num_bytes, cfg)

    if kv_budget_bytes == 0 or bytes_per_token_batch == 0:
        return MaxContextResult(
            max_context_tokens=0,
            uncapped_memory_context_tokens=0,
            capped_by_model_limit=False,
            batch_size=batch_size,
            kv_budget=MemorySize(0),
            kv_per_token_across_batch=MemorySize(bytes_per_token_batch),
            capacity_at_max=None,
            notes=(
                "Model weights plus fixed runtime overhead exceed usable GPU VRAM; "
                "no KV cache budget remains.",
            ),
        )

    def _fits_seq(seq_len: int) -> CapacityEstimate:
        return estimate_capacity(
            model,
            gpu,
            sequence_length=seq_len,
            batch_size=batch_size,
            weight_precision=weight_precision,
            kv_cache_dtype=kv_cache_dtype,
            bits_per_parameter=bits_per_parameter,
            metadata_overhead_ratio=metadata_overhead_ratio,
            include_quant_metadata=include_quant_metadata,
            apply_sliding_window=False,
            kv_block_size=kv_block_size,
            overhead_config=cfg,
        )

    # Binary search for exact maximum memory-fitting sequence length
    low = 0
    high = max(1, (kv_budget_bytes // bytes_per_token_batch) + (kv_block_size or 1) * 2)
    while _fits_seq(high).fits:
        low = high
        high *= 2

    while low < high:
        mid = (low + high + 1) // 2
        if _fits_seq(mid).fits:
            low = mid
        else:
            high = mid - 1

    uncapped_tokens = low
    capped = respect_model_max_position and uncapped_tokens > model.max_position_embeddings
    final_tokens = (
        min(uncapped_tokens, model.max_position_embeddings) if capped else uncapped_tokens
    )
    capacity_at_max = _fits_seq(final_tokens) if final_tokens > 0 else None

    notes: list[str] = [
        "Memory-bounded dense KV cache estimate (no sliding-window eviction or prefix sharing).",
    ]
    if capped:
        notes.append(
            f"Memory permits up to {uncapped_tokens:,} tokens/sequence, capped to model "
            f"max_position_embeddings ({model.max_position_embeddings:,})."
        )
    elif final_tokens == 0:
        notes.append("Remaining KV budget is too small to fit even 1 token at this batch size.")

    return MaxContextResult(
        max_context_tokens=final_tokens,
        uncapped_memory_context_tokens=uncapped_tokens,
        capped_by_model_limit=capped,
        batch_size=batch_size,
        kv_budget=MemorySize(kv_budget_bytes),
        kv_per_token_across_batch=MemorySize(bytes_per_token_batch),
        capacity_at_max=capacity_at_max,
        notes=tuple(notes),
    )
