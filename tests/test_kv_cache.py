"""Tests for MHA, GQA, and MQA KV cache estimation."""

from __future__ import annotations

import pytest

from inference_capacity_planner.kv_cache import estimate_kv_cache_memory
from inference_capacity_planner.models import AttentionType, ModelSpec


def _llama_8b() -> ModelSpec:
    return ModelSpec(
        name="llama-3.1-8b",
        num_parameters=8_030_000_000,
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=8,
        hidden_size=4096,
        max_position_embeddings=131_072,
    )


def test_gqa_kv_cache_exact_formula() -> None:
    # Llama-3.1-8B: 2 * 32 layers * 8 kv_heads * 128 head_dim * 2 bytes (bf16) = 131,072 B/token
    est = estimate_kv_cache_memory(_llama_8b(), sequence_length=4096, batch_size=8, dtype="bf16")
    assert est.attention_type is AttentionType.GQA
    assert est.per_token.num_bytes == 131_072  # exactly 128 KiB/token
    assert est.per_sequence.num_bytes == 131_072 * 4096  # exactly 512 MiB/sequence
    assert est.total.gib == pytest.approx(4.0)


def test_gqa_vs_mha_and_mqa_scaling() -> None:
    mha = ModelSpec(
        name="mha-8b",
        num_parameters=8_000_000_000,
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=32,
        hidden_size=4096,
    )
    gqa = _llama_8b()  # 8 KV heads -> 4x smaller than MHA
    mqa = ModelSpec(
        name="mqa-8b",
        num_parameters=8_000_000_000,
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=1,
        hidden_size=4096,
    )

    mha_est = estimate_kv_cache_memory(mha, sequence_length=2048, dtype="bf16")
    gqa_est = estimate_kv_cache_memory(gqa, sequence_length=2048, dtype="bf16")
    mqa_est = estimate_kv_cache_memory(mqa, sequence_length=2048, dtype="bf16")

    assert mha_est.total.num_bytes == 4 * gqa_est.total.num_bytes
    assert gqa_est.total.num_bytes == 8 * mqa_est.total.num_bytes


def test_fp8_and_int4_kv_cache_dtypes() -> None:
    model = _llama_8b()
    bf16 = estimate_kv_cache_memory(model, sequence_length=1024, dtype="bf16")
    fp8 = estimate_kv_cache_memory(model, sequence_length=1024, dtype="fp8")
    int4 = estimate_kv_cache_memory(model, sequence_length=1024, dtype="int4")

    assert fp8.total.num_bytes * 2 == bf16.total.num_bytes
    assert int4.total.num_bytes * 4 == bf16.total.num_bytes


def test_sliding_window_and_paged_attention_block_padding() -> None:
    mistral = ModelSpec(
        name="mistral-sw",
        num_parameters=7_250_000_000,
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=8,
        hidden_size=4096,
        max_position_embeddings=32_768,
        sliding_window=4096,
    )
    dense = estimate_kv_cache_memory(mistral, sequence_length=8192, apply_sliding_window=False)
    capped = estimate_kv_cache_memory(mistral, sequence_length=8192, apply_sliding_window=True)
    assert dense.effective_sequence_length == 8192
    assert capped.effective_sequence_length == 4096
    assert dense.total.num_bytes == 2 * capped.total.num_bytes

    paged = estimate_kv_cache_memory(mistral, sequence_length=100, block_size=16)
    assert paged.effective_sequence_length == 112


def test_invalid_inputs_rejected() -> None:
    model = _llama_8b()
    with pytest.raises(ValueError, match="sequence_length"):
        estimate_kv_cache_memory(model, sequence_length=0)
    with pytest.raises(ValueError, match="batch_size"):
        estimate_kv_cache_memory(model, sequence_length=128, batch_size=0)
    with pytest.raises(ValueError, match="Unsupported KV cache dtype"):
        estimate_kv_cache_memory(model, sequence_length=128, dtype="bf8")
