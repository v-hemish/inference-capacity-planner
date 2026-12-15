"""Tests for GPU hardware specs, runtime overhead, and single-GPU capacity estimates."""

from __future__ import annotations

import pytest

from inference_capacity_planner.capacity import RuntimeOverheadConfig, estimate_capacity
from inference_capacity_planner.hardware import GPUSpec
from inference_capacity_planner.models import ModelSpec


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


def test_llama_8b_bf16_does_not_fit_rtx_5070_ti_16gib_but_awq_fits() -> None:
    gpu = GPUSpec.from_vram("rtx-5070-ti", 16.0, unit="gib", memory_bandwidth_gb_s=896.0)
    bf16_est = estimate_capacity(
        _llama_8b(),
        gpu,
        sequence_length=4096,
        batch_size=1,
        weight_precision="bf16",
        kv_cache_dtype="bf16",
    )
    # 8.03B BF16 weights alone are ~14.96 GiB; with 90% budget (14.4 GiB) + overhead it won't fit
    assert bf16_est.fits is False
    assert bf16_est.headroom_bytes < 0

    awq_est = estimate_capacity(
        _llama_8b(),
        gpu,
        sequence_length=4096,
        batch_size=4,
        weight_precision="awq",
        kv_cache_dtype="bf16",
    )
    assert awq_est.fits is True
    assert awq_est.headroom_bytes > 0


def test_gpu_spec_gib_vs_gb_factory() -> None:
    gpu_gib = GPUSpec.from_vram("rtx-4090", 24.0, unit="gib")
    gpu_gb = GPUSpec.from_vram("rtx-4090-dec", 24.0, unit="gb")
    assert gpu_gib.vram.gib == pytest.approx(24.0)
    assert gpu_gb.vram.gb == pytest.approx(24.0)
    assert gpu_gib.vram.num_bytes > gpu_gb.vram.num_bytes


def test_runtime_overhead_validation() -> None:
    with pytest.raises(ValueError, match="gpu_memory_utilization"):
        RuntimeOverheadConfig(gpu_memory_utilization=1.5)
    with pytest.raises(ValueError, match="allocator_fragmentation_ratio"):
        RuntimeOverheadConfig(allocator_fragmentation_ratio=1.0)
    with pytest.raises(ValueError, match="cuda_context_gib"):
        RuntimeOverheadConfig(cuda_context_gib=-0.1)
