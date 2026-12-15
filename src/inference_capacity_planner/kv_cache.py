"""KV cache memory estimation for MHA, GQA, and MQA transformer architectures."""

from __future__ import annotations

import math
from dataclasses import dataclass

from inference_capacity_planner.models import AttentionType, ModelSpec
from inference_capacity_planner.units import MemorySize

KV_CACHE_DTYPES: dict[str, float] = {
    "fp32": 4.0,
    "bf16": 2.0,
    "fp16": 2.0,
    "fp8": 1.0,
    "int8": 1.0,
    "int4": 0.5,
}


@dataclass(frozen=True, slots=True)
class KVCacheEstimate:
    """Analytical KV cache footprint for standard transformer attention."""

    dtype: str
    bytes_per_element: float
    attention_type: AttentionType
    num_kv_heads_effective: int
    sequence_length: int
    effective_sequence_length: int
    batch_size: int
    per_token: MemorySize
    per_sequence: MemorySize
    total: MemorySize
    notes: tuple[str, ...]


def resolve_kv_cache_bytes_per_element(dtype: str) -> tuple[str, float]:
    """Return canonical KV cache dtype name and bytes per scalar element."""
    key = dtype.strip().lower()
    if key not in KV_CACHE_DTYPES:
        valid = ", ".join(sorted(KV_CACHE_DTYPES))
        raise ValueError(f"Unsupported KV cache dtype {dtype!r}. Choose from: {valid}")
    return key, KV_CACHE_DTYPES[key]


def estimate_kv_cache_memory(
    model: ModelSpec,
    sequence_length: int,
    batch_size: int = 1,
    *,
    dtype: str = "bf16",
    num_kv_heads_override: int | None = None,
    apply_sliding_window: bool = False,
    block_size: int | None = None,
) -> KVCacheEstimate:
    """Estimate KV cache memory for conventional decoder-only transformer attention.

    Formula:
        bytes_per_token = 2 * num_hidden_layers * num_kv_heads * head_dim * bytes_per_element
        total_bytes = ceil(bytes_per_token * effective_sequence_length * batch_size)

    The leading factor of 2 accounts for both Key (K) and Value (V) tensors.
    Uses ``model.num_key_value_heads`` (not ``num_attention_heads``) so GQA and
    MQA architectures are modeled accurately.
    """
    if sequence_length <= 0:
        raise ValueError(f"sequence_length must be positive, got {sequence_length}")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if block_size is not None and block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")

    canonical_dtype, bytes_per_element = resolve_kv_cache_bytes_per_element(dtype)

    kv_heads = model.num_key_value_heads if num_kv_heads_override is None else num_kv_heads_override
    if kv_heads <= 0:
        raise ValueError(f"num_kv_heads_override must be positive, got {kv_heads}")

    notes: list[str] = []
    effective_seq_len = sequence_length

    if sequence_length > model.max_position_embeddings:
        notes.append(
            f"Requested sequence_length ({sequence_length}) exceeds model "
            f"max_position_embeddings ({model.max_position_embeddings})."
        )

    if model.sliding_window is not None:
        if apply_sliding_window:
            effective_seq_len = min(sequence_length, model.sliding_window)
            notes.append(
                f"Sliding-window cap applied: KV cache bounded to {effective_seq_len} tokens "
                f"(window={model.sliding_window})."
            )
        else:
            notes.append(
                f"Model defines sliding_window={model.sliding_window}, but full dense KV cache "
                "was estimated (pass apply_sliding_window=True to cap)."
            )

    if block_size is not None:
        padded_seq_len = math.ceil(effective_seq_len / block_size) * block_size
        if padded_seq_len != effective_seq_len:
            notes.append(
                f"PagedAttention block padding (block_size={block_size}) rounds "
                f"{effective_seq_len} -> {padded_seq_len} token slots per sequence."
            )
        effective_seq_len = padded_seq_len

    # 2 tensors (Key + Value) * layers * kv_heads * head_dim * bytes_per_element
    per_token_exact = (
        2.0 * model.num_hidden_layers * kv_heads * model.effective_head_dim * bytes_per_element
    )
    per_token_bytes = math.ceil(per_token_exact)
    per_sequence_bytes = math.ceil(per_token_exact * effective_seq_len)
    total_bytes = math.ceil(per_token_exact * effective_seq_len * batch_size)

    return KVCacheEstimate(
        dtype=canonical_dtype,
        bytes_per_element=bytes_per_element,
        attention_type=model.attention_type,
        num_kv_heads_effective=kv_heads,
        sequence_length=sequence_length,
        effective_sequence_length=effective_seq_len,
        batch_size=batch_size,
        per_token=MemorySize(per_token_bytes),
        per_sequence=MemorySize(per_sequence_bytes),
        total=MemorySize(total_bytes),
        notes=tuple(notes),
    )
