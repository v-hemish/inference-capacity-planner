"""Side-by-side GPU and precision scenario comparison matrix."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from inference_capacity_planner.capacity import RuntimeOverheadConfig
from inference_capacity_planner.hardware import GPUSpec
from inference_capacity_planner.models import ModelSpec
from inference_capacity_planner.parallelism import (
    TensorParallelConfig,
    estimate_tensor_parallel_capacity,
    estimate_tp_max_concurrency,
)


@dataclass(frozen=True, slots=True)
class ScenarioComparisonRow:
    """Single row in a GPU x precision capacity matrix."""

    model_name: str
    gpu_name: str
    tp_size: int
    weight_precision: str
    kv_cache_dtype: str
    sequence_length: int
    batch_size: int
    weights_per_gpu_gib: float
    kv_per_gpu_gib: float
    total_required_per_gpu_gib: float
    usable_vram_gib: float
    fits: bool
    max_concurrency_at_seq_len: int


def compare_scenarios(
    model: ModelSpec,
    gpus: list[GPUSpec],
    precisions: list[str],
    *,
    sequence_length: int = 4096,
    batch_size: int = 1,
    kv_cache_dtype: str = "bf16",
    tp_size: int = 1,
    overhead_config: RuntimeOverheadConfig | None = None,
    tp_config: TensorParallelConfig | None = None,
) -> list[ScenarioComparisonRow]:
    """Evaluate a model across every (GPU, weight_precision) combination."""
    if not gpus:
        raise ValueError("At least one GPU is required for comparison.")
    if not precisions:
        raise ValueError("At least one weight precision is required for comparison.")

    tp_cfg = tp_config if tp_config is not None else TensorParallelConfig(tp_size=tp_size)
    cfg = overhead_config if overhead_config is not None else RuntimeOverheadConfig()

    rows: list[ScenarioComparisonRow] = []
    for gpu in gpus:
        for precision in precisions:
            est = estimate_tensor_parallel_capacity(
                model,
                gpu,
                sequence_length=sequence_length,
                batch_size=batch_size,
                weight_precision=precision,
                kv_cache_dtype=kv_cache_dtype,
                overhead_config=cfg,
                tp_config=tp_cfg,
            )
            max_conc, _ = estimate_tp_max_concurrency(
                model,
                gpu,
                sequence_length=sequence_length,
                weight_precision=precision,
                kv_cache_dtype=kv_cache_dtype,
                overhead_config=cfg,
                tp_config=tp_cfg,
            )
            rows.append(
                ScenarioComparisonRow(
                    model_name=model.name,
                    gpu_name=gpu.name,
                    tp_size=tp_cfg.tp_size,
                    weight_precision=est.total_weights.precision_name,
                    kv_cache_dtype=est.kv_cache_per_gpu.dtype,
                    sequence_length=sequence_length,
                    batch_size=batch_size,
                    weights_per_gpu_gib=est.weights_per_gpu.gib,
                    kv_per_gpu_gib=est.kv_cache_per_gpu.total.gib,
                    total_required_per_gpu_gib=est.total_required_per_gpu.gib,
                    usable_vram_gib=est.gpu_usable_vram.gib,
                    fits=est.fits,
                    max_concurrency_at_seq_len=max_conc,
                )
            )
    return rows


def comparison_to_dict(rows: list[ScenarioComparisonRow]) -> dict[str, Any]:
    """Serialize comparison matrix rows into a JSON-ready dictionary."""
    return {
        "kind": "scenario_comparison",
        "estimated_not_measured": True,
        "scenarios": [
            {
                "model": r.model_name,
                "gpu": r.gpu_name,
                "tp_size": r.tp_size,
                "weight_precision": r.weight_precision,
                "kv_cache_dtype": r.kv_cache_dtype,
                "sequence_length": r.sequence_length,
                "batch_size": r.batch_size,
                "weights_per_gpu_gib": round(r.weights_per_gpu_gib, 3),
                "kv_per_gpu_gib": round(r.kv_per_gpu_gib, 3),
                "total_required_per_gpu_gib": round(r.total_required_per_gpu_gib, 3),
                "usable_vram_gib": round(r.usable_vram_gib, 3),
                "fits": r.fits,
                "max_concurrency_at_seq_len": r.max_concurrency_at_seq_len,
            }
            for r in rows
        ],
    }


def format_comparison_human(rows: list[ScenarioComparisonRow]) -> str:
    """Render a side-by-side comparison table in binary GiB."""
    if not rows:
        return "No scenarios evaluated."
    first = rows[0]
    title = (
        f"Scenario Comparison: {first.model_name} "
        f"(TP={first.tp_size}, kv={first.kv_cache_dtype}, "
        f"seq_len={first.sequence_length:,}, batch={first.batch_size})"
    )
    header = (
        f"{'GPU':<16} {'Weights':<7} {'W/GPU GiB':>10} {'KV/GPU GiB':>10} "
        f"{'Req/GPU GiB':>11} {'Usable GiB':>10} {'Fits':>5} {'MaxConc':>8}"
    )
    lines = [title, "=" * len(header), header, "-" * len(header)]
    for r in rows:
        fit_label = "YES" if r.fits else "NO"
        lines.append(
            f"{r.gpu_name:<16} {r.weight_precision:<7} {r.weights_per_gpu_gib:>10.2f} "
            f"{r.kv_per_gpu_gib:>10.2f} {r.total_required_per_gpu_gib:>11.2f} "
            f"{r.usable_vram_gib:>10.2f} {fit_label:>5} {r.max_concurrency_at_seq_len:>8}"
        )
    lines.append("-" * len(header))
    lines.append(
        "Note: All figures are analytical estimates in binary GiB, not measured telemetry."
    )
    return "\n".join(lines)
