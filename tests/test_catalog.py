"""Tests for the verified built-in model and GPU catalogs."""

from __future__ import annotations

import pytest

from inference_capacity_planner.catalog import (
    GPU_CATALOG,
    MODEL_CATALOG,
    get_gpu,
    get_model,
    list_gpus,
    list_models,
)
from inference_capacity_planner.models import AttentionType


def test_builtin_models_have_verified_attention_layouts() -> None:
    llama8 = get_model("llama-3.1-8b")
    assert llama8.attention_type is AttentionType.GQA
    assert (llama8.num_hidden_layers, llama8.num_attention_heads, llama8.num_key_value_heads) == (
        32,
        32,
        8,
    )
    assert llama8.effective_head_dim == 128

    qwen32 = get_model("qwen2.5-32b")
    assert (qwen32.num_hidden_layers, qwen32.num_attention_heads, qwen32.num_key_value_heads) == (
        64,
        40,
        8,
    )
    assert qwen32.effective_head_dim == 128

    falcon = get_model("falcon-7b")
    assert falcon.attention_type is AttentionType.MQA
    assert falcon.num_key_value_heads == 1
    assert falcon.effective_head_dim == 64

    assert len(list_models()) == len(MODEL_CATALOG)


def test_builtin_gpus_and_aliases() -> None:
    assert get_gpu("rtx-5070-ti").vram.gib == pytest.approx(16.0)
    assert get_gpu("rtx-5070-ti").memory_bandwidth_gb_s == pytest.approx(896.0)
    assert get_gpu("rtx-4090").vram.gib == pytest.approx(24.0)
    assert get_gpu("a100-80gb").name == "a100-80gb-sxm"
    assert get_gpu("h100-80gb").name == "h100-80gb-sxm"
    assert get_gpu("h100-80gb-sxm").memory_bandwidth_gb_s == pytest.approx(3350.0)
    assert len(list_gpus()) == len(GPU_CATALOG)


def test_unknown_catalog_entries_raise_key_error() -> None:
    with pytest.raises(KeyError, match="Unknown model"):
        get_model("nonexistent-model")
    with pytest.raises(KeyError, match="Unknown GPU"):
        get_gpu("rtx-9999")
