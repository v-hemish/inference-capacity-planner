"""Tests for tensor-parallel weight sharding, KV head sharding, and KV replication."""

from __future__ import annotations

import pytest

from inference_capacity_planner.hardware import GPUSpec
from inference_capacity_planner.models import ModelSpec
from inference_capacity_planner.parallelism import (
    estimate_tensor_parallel_capacity,
    estimate_tp_max_concurrency,
    resolve_kv_sharding,
)


def _llama_70b() -> ModelSpec:
    return ModelSpec(
        name="llama-3.1-70b",
        num_parameters=70_600_000_000,
        num_hidden_layers=80,
        num_attention_heads=64,
        num_key_value_heads=8,
        hidden_size=8192,
        max_position_embeddings=131_072,
    )


def _qwen_7b() -> ModelSpec:
    return ModelSpec(
        name="qwen2.5-7b",
        num_parameters=7_610_000_000,
        num_hidden_layers=28,
        num_attention_heads=28,
        num_key_value_heads=4,
        hidden_size=3584,
        max_position_embeddings=131_072,
    )


def test_kv_sharding_and_replication_rules() -> None:
    llama_70b = _llama_70b()  # 64 Q heads, 8 KV heads
    assert resolve_kv_sharding(llama_70b, 1) == (8, 1)
    assert resolve_kv_sharding(llama_70b, 2) == (4, 1)
    assert resolve_kv_sharding(llama_70b, 4) == (2, 1)
    assert resolve_kv_sharding(llama_70b, 8) == (1, 1)
    assert resolve_kv_sharding(llama_70b, 16) == (1, 2)

    qwen_7b = _qwen_7b()  # 28 Q heads, 4 KV heads
    assert resolve_kv_sharding(qwen_7b, 4) == (1, 1)
    with pytest.raises(ValueError, match="evenly divide num_attention_heads"):
        resolve_kv_sharding(qwen_7b, 8)


def test_llama_70b_bf16_on_h100_tp1_vs_tp2_vs_tp4() -> None:
    model = _llama_70b()
    h100 = GPUSpec.from_vram("h100-80gb", 80.0, unit="gib")

    tp1 = estimate_tensor_parallel_capacity(model, h100, tp_size=1, sequence_length=4096)
    tp2 = estimate_tensor_parallel_capacity(model, h100, tp_size=2, sequence_length=4096)
    tp4 = estimate_tensor_parallel_capacity(model, h100, tp_size=4, sequence_length=4096)

    assert tp1.fits is False
    # 70.6B BF16 is ~131.5 GiB total; TP=2 is ~67.1 GiB weights/GPU (tight on 72 GiB usable)
    assert tp2.weights_per_gpu.gib < tp1.weights_per_gpu.gib
    assert tp4.fits is True
    assert tp4.kv_heads_per_rank == 2
    assert tp4.kv_replication_factor == 1
    # Cluster KV total equals single-GPU full KV cache when replication factor == 1
    assert tp4.kv_cache_cluster_total.num_bytes == tp1.kv_cache_per_gpu.total.num_bytes


def test_kv_replication_increases_cluster_kv_total() -> None:
    model = _llama_70b()
    h100 = GPUSpec.from_vram("h100-80gb", 80.0, unit="gib")

    tp8 = estimate_tensor_parallel_capacity(model, h100, tp_size=8, sequence_length=2048)
    tp16 = estimate_tensor_parallel_capacity(model, h100, tp_size=16, sequence_length=2048)

    assert tp8.kv_heads_per_rank == 1
    assert tp16.kv_heads_per_rank == 1
    assert tp16.kv_replication_factor == 2
    assert tp16.kv_cache_per_gpu.total.num_bytes == tp8.kv_cache_per_gpu.total.num_bytes
    assert tp16.kv_cache_cluster_total.num_bytes == 2 * tp8.kv_cache_cluster_total.num_bytes


def test_tp_max_concurrency_boundary() -> None:
    model = _llama_70b()
    h100 = GPUSpec.from_vram("h100-80gb", 80.0, unit="gib")
    max_conc, est = estimate_tp_max_concurrency(model, h100, tp_size=4, sequence_length=4096)
    assert max_conc > 0
    assert est is not None and est.fits is True

    over = estimate_tensor_parallel_capacity(
        model, h100, tp_size=4, sequence_length=4096, batch_size=max_conc + 1
    )
    assert over.fits is False
