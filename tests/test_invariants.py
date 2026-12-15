"""Parameterized regression tests and mathematical scaling invariants."""

from __future__ import annotations

import pytest

from inference_capacity_planner import (
    MODEL_CATALOG,
    estimate_capacity,
    estimate_kv_cache_memory,
    estimate_max_concurrency,
    estimate_max_context_length,
    estimate_tensor_parallel_capacity,
    estimate_weight_memory,
    get_gpu,
    get_model,
)

# Hand-computed exact BF16 KV cache bytes per token:
# 2 * num_hidden_layers * num_key_value_heads * head_dim * 2 bytes
GOLDEN_BF16_KV_BYTES_PER_TOKEN: dict[str, int] = {
    "llama-3.1-8b": 2 * 32 * 8 * 128 * 2,  # 131,072 B (128 KiB)
    "llama-3.1-70b": 2 * 80 * 8 * 128 * 2,  # 327,680 B (320 KiB)
    "qwen2.5-7b": 2 * 28 * 4 * 128 * 2,  # 57,344 B (56 KiB)
    "qwen2.5-32b": 2 * 64 * 8 * 128 * 2,  # 262,144 B (256 KiB)
    "qwen2.5-72b": 2 * 80 * 8 * 128 * 2,  # 327,680 B (320 KiB)
    "mistral-7b-v0.3": 2 * 32 * 8 * 128 * 2,  # 131,072 B (128 KiB)
    "falcon-7b": 2 * 32 * 1 * 64 * 2,  # 8,192 B (8 KiB, MQA)
}


@pytest.mark.parametrize("model_name", sorted(MODEL_CATALOG))
def test_golden_kv_bytes_per_token_and_linearity(model_name: str) -> None:
    model = get_model(model_name)
    expected = GOLDEN_BF16_KV_BYTES_PER_TOKEN[model_name]

    base = estimate_kv_cache_memory(model, sequence_length=1024, batch_size=1, dtype="bf16")
    doubled_seq = estimate_kv_cache_memory(model, sequence_length=2048, batch_size=1, dtype="bf16")
    quad_batch = estimate_kv_cache_memory(model, sequence_length=1024, batch_size=4, dtype="bf16")
    fp8 = estimate_kv_cache_memory(model, sequence_length=1024, batch_size=1, dtype="fp8")
    fp32 = estimate_kv_cache_memory(model, sequence_length=1024, batch_size=1, dtype="fp32")

    assert base.per_token.num_bytes == expected
    assert doubled_seq.total.num_bytes == 2 * base.total.num_bytes
    assert quad_batch.total.num_bytes == 4 * base.total.num_bytes
    assert fp8.total.num_bytes * 2 == base.total.num_bytes
    assert fp32.total.num_bytes == 2 * base.total.num_bytes


@pytest.mark.parametrize("model_name", sorted(MODEL_CATALOG))
def test_weight_memory_precision_monotonicity(model_name: str) -> None:
    model = get_model(model_name)
    fp32 = estimate_weight_memory(model, "fp32").total.num_bytes
    bf16 = estimate_weight_memory(model, "bf16").total.num_bytes
    fp16 = estimate_weight_memory(model, "fp16").total.num_bytes
    fp8 = estimate_weight_memory(model, "fp8").total.num_bytes
    int4 = estimate_weight_memory(model, "int4").total.num_bytes

    assert fp32 == 2 * bf16
    assert bf16 == fp16
    assert bf16 > fp8 > int4 > 0


@pytest.mark.parametrize(
    ("model_name", "gpu_name", "precision"),
    [
        ("llama-3.1-8b", "rtx-5070-ti", "awq"),
        ("llama-3.1-8b", "rtx-4090", "bf16"),
        ("qwen2.5-7b", "rtx-5070-ti", "fp8"),
        ("qwen2.5-32b", "a100-80gb-sxm", "bf16"),
        ("mistral-7b-v0.3", "h100-80gb-sxm", "bf16"),
    ],
)
def test_single_gpu_and_tp1_byte_for_byte_parity(
    model_name: str, gpu_name: str, precision: str
) -> None:
    model = get_model(model_name)
    gpu = get_gpu(gpu_name)

    single = estimate_capacity(
        model, gpu, sequence_length=4096, batch_size=2, weight_precision=precision
    )
    tp1 = estimate_tensor_parallel_capacity(
        model, gpu, tp_size=1, sequence_length=4096, batch_size=2, weight_precision=precision
    )

    assert tp1.weights_per_gpu.num_bytes == single.weights.total.num_bytes
    assert tp1.kv_cache_per_gpu.total.num_bytes == single.kv_cache.total.num_bytes
    assert tp1.runtime_overhead_per_gpu.total.num_bytes == single.runtime_overhead.total.num_bytes
    assert tp1.nccl_workspace_per_gpu.num_bytes == 0
    assert tp1.total_required_per_gpu.num_bytes == single.total_required.num_bytes
    assert tp1.headroom_bytes_per_gpu == single.headroom_bytes
    assert tp1.fits == single.fits


@pytest.mark.parametrize("tp_size", [1, 2, 4, 8, 16])
def test_tp_kv_conservation_law(tp_size: int) -> None:
    model = get_model("llama-3.1-70b")
    gpu = get_gpu("h100-80gb-sxm")
    single_kv = estimate_kv_cache_memory(model, sequence_length=4096, batch_size=4, dtype="bf16")
    tp_est = estimate_tensor_parallel_capacity(
        model, gpu, tp_size=tp_size, sequence_length=4096, batch_size=4, kv_cache_dtype="bf16"
    )
    assert (
        tp_est.kv_cache_cluster_total.num_bytes
        == tp_est.kv_replication_factor * single_kv.total.num_bytes
    )


@pytest.mark.parametrize(
    ("model_name", "gpu_name", "precision"),
    [
        ("llama-3.1-8b", "rtx-5070-ti", "awq"),
        ("llama-3.1-8b", "rtx-4090", "bf16"),
        ("qwen2.5-32b", "h100-80gb-sxm", "bf16"),
    ],
)
def test_concurrency_and_context_monotonicity(
    model_name: str, gpu_name: str, precision: str
) -> None:
    model = get_model(model_name)
    gpu = get_gpu(gpu_name)

    c_2k = estimate_max_concurrency(
        model, gpu, sequence_length=2048, weight_precision=precision
    ).max_concurrency
    c_4k = estimate_max_concurrency(
        model, gpu, sequence_length=4096, weight_precision=precision
    ).max_concurrency
    c_8k = estimate_max_concurrency(
        model, gpu, sequence_length=8192, weight_precision=precision
    ).max_concurrency
    assert c_2k >= c_4k >= c_8k

    ctx_b1 = estimate_max_context_length(
        model, gpu, batch_size=1, weight_precision=precision, respect_model_max_position=False
    ).uncapped_memory_context_tokens
    ctx_b2 = estimate_max_context_length(
        model, gpu, batch_size=2, weight_precision=precision, respect_model_max_position=False
    ).uncapped_memory_context_tokens
    ctx_b4 = estimate_max_context_length(
        model, gpu, batch_size=4, weight_precision=precision, respect_model_max_position=False
    ).uncapped_memory_context_tokens
    assert ctx_b1 >= ctx_b2 >= ctx_b4 > 0
