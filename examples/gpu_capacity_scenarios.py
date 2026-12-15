"""Reproducible CPU-only consumer and datacenter GPU capacity scenarios.

Run with:
    python examples/gpu_capacity_scenarios.py
"""

from __future__ import annotations

from inference_capacity_planner import (
    compare_scenarios,
    format_comparison_human,
    get_gpu,
    get_model,
)


def main() -> None:
    consumer_and_dc_gpus = [
        get_gpu("rtx-5070-ti"),
        get_gpu("rtx-4090"),
        get_gpu("a100-80gb-sxm"),
        get_gpu("h100-80gb-sxm"),
    ]

    print("=== Scenario 1: Llama-3.1-8B across Consumer & Datacenter GPUs (seq=4096) ===")
    rows_8b = compare_scenarios(
        get_model("llama-3.1-8b"),
        consumer_and_dc_gpus,
        ["bf16", "fp8", "awq"],
        sequence_length=4096,
        batch_size=1,
        kv_cache_dtype="bf16",
    )
    print(format_comparison_human(rows_8b))
    print()

    print("=== Scenario 2: Llama-3.1-70B on 4x Datacenter GPUs (TP=4, seq=8192, batch=8) ===")
    rows_70b = compare_scenarios(
        get_model("llama-3.1-70b"),
        [get_gpu("a100-80gb-sxm"), get_gpu("h100-80gb-sxm")],
        ["bf16", "fp8", "awq"],
        sequence_length=8192,
        batch_size=8,
        kv_cache_dtype="fp8",
        tp_size=4,
    )
    print(format_comparison_human(rows_70b))


if __name__ == "__main__":
    main()
