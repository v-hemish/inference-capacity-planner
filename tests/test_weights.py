"""Tests for ModelSpec validation and model weight memory estimation."""

from __future__ import annotations

import pytest

from inference_capacity_planner.models import AttentionType, ModelSpec
from inference_capacity_planner.weights import estimate_weight_memory, resolve_weight_precision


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


def test_model_spec_attention_classification() -> None:
    gqa = _llama_8b()
    assert gqa.attention_type is AttentionType.GQA
    assert gqa.effective_head_dim == 128
    assert gqa.gqa_group_size == 4

    mqa = ModelSpec(
        name="falcon-7b",
        num_parameters=6_920_000_000,
        num_hidden_layers=32,
        num_attention_heads=71,
        num_key_value_heads=1,
        hidden_size=4544,
    )
    assert mqa.attention_type is AttentionType.MQA
    assert mqa.effective_head_dim == 64

    mha = ModelSpec(
        name="gpt-style-mha",
        num_parameters=7_000_000_000,
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=32,
        hidden_size=4096,
    )
    assert mha.attention_type is AttentionType.MHA


def test_model_spec_validation_errors() -> None:
    with pytest.raises(ValueError, match="cannot exceed"):
        ModelSpec(
            name="bad",
            num_parameters=1_000_000,
            num_hidden_layers=2,
            num_attention_heads=8,
            num_key_value_heads=16,
            hidden_size=512,
        )
    with pytest.raises(ValueError, match="divisible"):
        ModelSpec(
            name="bad",
            num_parameters=1_000_000,
            num_hidden_layers=2,
            num_attention_heads=10,
            num_key_value_heads=4,
            hidden_size=640,
        )


def test_bf16_weight_memory_exact() -> None:
    est = estimate_weight_memory(_llama_8b(), "bf16")
    assert est.raw_weights.num_bytes == 16_060_000_000
    assert est.metadata_overhead.num_bytes == 0
    assert est.total.num_bytes == 16_060_000_000
    assert est.total.gb == pytest.approx(16.06)
    assert est.total.gib == pytest.approx(16_060_000_000 / (1024**3))


def test_int4_quantization_metadata_toggle() -> None:
    model = _llama_8b()
    with_meta = estimate_weight_memory(model, "awq")
    without_meta = estimate_weight_memory(model, "awq", include_metadata=False)

    assert without_meta.raw_weights.num_bytes == 4_015_000_000
    assert without_meta.metadata_overhead.num_bytes == 0
    assert with_meta.metadata_overhead.num_bytes == 401_500_000
    assert with_meta.total.num_bytes == 4_416_500_000
    assert any("excluded" in note for note in without_meta.notes)


def test_custom_bits_and_unknown_precision() -> None:
    est = estimate_weight_memory(
        _llama_8b(), "int4", bits_per_parameter=4.5, include_metadata=False
    )
    assert est.total.num_bytes == 4_516_875_000

    with pytest.raises(ValueError, match="Unsupported weight precision"):
        resolve_weight_precision("fp3")
