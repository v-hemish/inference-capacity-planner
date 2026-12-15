"""Human-readable and machine-readable JSON output formatters."""

from __future__ import annotations

import json
from typing import Any

from inference_capacity_planner.hardware import GPUSpec
from inference_capacity_planner.models import ModelSpec
from inference_capacity_planner.parallelism import TensorParallelCapacityEstimate
from inference_capacity_planner.solvers import MaxConcurrencyResult, MaxContextResult
from inference_capacity_planner.units import BYTES_PER_GB, BYTES_PER_GIB, MemorySize


def _mem_dict(mem: MemorySize) -> dict[str, Any]:
    return {
        "bytes": mem.num_bytes,
        "gib": round(mem.gib, 4),
        "gb": round(mem.gb, 4),
    }


def _signed_mem_dict(num_bytes: int) -> dict[str, Any]:
    return {
        "bytes": num_bytes,
        "gib": round(num_bytes / BYTES_PER_GIB, 4),
        "gb": round(num_bytes / BYTES_PER_GB, 4),
    }


def _fmt_signed_mem(num_bytes: int) -> str:
    sign = "+" if num_bytes >= 0 else "-"
    abs_mem = MemorySize(abs(num_bytes))
    return f"{sign}{abs_mem.gib:.2f} GiB ({sign}{abs_mem.gb:.2f} GB)"


def capacity_to_dict(est: TensorParallelCapacityEstimate) -> dict[str, Any]:
    """Serialize a TensorParallelCapacityEstimate into a deterministic JSON-ready dict."""
    return {
        "kind": "capacity_estimate",
        "estimated_not_measured": True,
        "fits": est.fits,
        "model": {
            "name": est.model.name,
            "num_parameters": est.model.num_parameters,
            "num_hidden_layers": est.model.num_hidden_layers,
            "num_attention_heads": est.model.num_attention_heads,
            "num_key_value_heads": est.model.num_key_value_heads,
            "head_dim": est.model.effective_head_dim,
            "attention_type": est.model.attention_type.value,
            "max_position_embeddings": est.model.max_position_embeddings,
        },
        "hardware": {
            "gpu_name": est.gpu.name,
            "tp_size": est.tp_config.tp_size,
            "gpu_total_vram": _mem_dict(est.gpu_total_vram),
            "gpu_usable_vram": _mem_dict(est.gpu_usable_vram),
            "gpu_memory_utilization_cap": est.overhead_config.gpu_memory_utilization,
            "memory_bandwidth_gb_s": est.gpu.memory_bandwidth_gb_s,
        },
        "workload": {
            "sequence_length": est.kv_cache_per_gpu.sequence_length,
            "effective_sequence_length": est.kv_cache_per_gpu.effective_sequence_length,
            "batch_size": est.kv_cache_per_gpu.batch_size,
            "weight_precision": est.total_weights.precision_name,
            "bits_per_parameter": est.total_weights.bits_per_parameter,
            "kv_cache_dtype": est.kv_cache_per_gpu.dtype,
            "kv_heads_per_rank": est.kv_heads_per_rank,
            "kv_replication_factor": est.kv_replication_factor,
        },
        "memory_per_gpu": {
            "weights": _mem_dict(est.weights_per_gpu),
            "kv_cache": _mem_dict(est.kv_cache_per_gpu.total),
            "kv_cache_per_token": _mem_dict(est.kv_cache_per_gpu.per_token),
            "runtime_overhead": {
                "cuda_context": _mem_dict(est.runtime_overhead_per_gpu.cuda_context),
                "activation_workspace": _mem_dict(
                    est.runtime_overhead_per_gpu.activation_workspace
                ),
                "cuda_graphs": _mem_dict(est.runtime_overhead_per_gpu.cuda_graphs),
                "allocator_fragmentation": _mem_dict(
                    est.runtime_overhead_per_gpu.allocator_fragmentation
                ),
                "total": _mem_dict(est.runtime_overhead_per_gpu.total),
            },
            "nccl_workspace": _mem_dict(est.nccl_workspace_per_gpu),
            "total_required": _mem_dict(est.total_required_per_gpu),
            "headroom": _signed_mem_dict(est.headroom_bytes_per_gpu),
            "vram_utilization_ratio": round(est.vram_utilization_ratio, 4),
            "usable_utilization_ratio": round(est.usable_utilization_ratio, 4),
        },
        "memory_cluster_total": {
            "weights": _mem_dict(est.total_weights.total),
            "kv_cache": _mem_dict(est.kv_cache_cluster_total),
        },
        "notes": list(est.notes),
    }


def format_capacity_human(est: TensorParallelCapacityEstimate) -> str:
    """Render a clear, human-readable per-GPU memory breakdown."""
    status = "FITS" if est.fits else "EXCEEDS USABLE VRAM"
    tp = est.tp_config.tp_size
    lines = [
        f"Inference Capacity Estimate [{status}]",
        "=" * 68,
        f"Model          : {est.model.name} ({est.model.num_parameters / 1e9:.2f}B params, "
        f"{est.model.attention_type.value.upper()} {est.model.num_attention_heads}Q/"
        f"{est.model.num_key_value_heads}KV, head_dim={est.model.effective_head_dim})",
        f"Hardware       : {tp}x {est.gpu.name} "
        f"({est.gpu_total_vram.format_both()} VRAM/GPU, "
        f"usable cap {est.overhead_config.gpu_memory_utilization * 100:.0f}% = "
        f"{est.gpu_usable_vram.format_both()})",
        f"Workload       : weights={est.total_weights.precision_name} "
        f"({est.total_weights.bits_per_parameter:g} bpp), "
        f"kv_cache={est.kv_cache_per_gpu.dtype}, "
        f"seq_len={est.kv_cache_per_gpu.sequence_length:,}, "
        f"batch={est.kv_cache_per_gpu.batch_size}",
        "-" * 68,
        "Estimated Memory Breakdown (Per GPU):",
        f"  Weights                  : {est.weights_per_gpu.format_both()}",
        f"  KV Cache                 : {est.kv_cache_per_gpu.total.format_both()}  "
        f"[{est.kv_cache_per_gpu.per_token.mib * 1024:.1f} KiB/tok/GPU]",
        f"  Runtime Overhead         : {est.runtime_overhead_per_gpu.total.format_both()}",
        f"    - CUDA Context         : {est.runtime_overhead_per_gpu.cuda_context.format_both()}",
        f"    - Activation Workspace : "
        f"{est.runtime_overhead_per_gpu.activation_workspace.format_both()}",
        f"    - CUDA Graphs          : {est.runtime_overhead_per_gpu.cuda_graphs.format_both()}",
        f"    - Allocator Frag.      : "
        f"{est.runtime_overhead_per_gpu.allocator_fragmentation.format_both()}",
    ]
    if tp > 1:
        lines.append(f"  NCCL Workspace (TP={tp})    : {est.nccl_workspace_per_gpu.format_both()}")
    lines.extend(
        [
            "-" * 68,
            f"  Total Required / GPU     : {est.total_required_per_gpu.format_both()} "
            f"({est.vram_utilization_ratio * 100:.1f}% of total VRAM)",
            f"  Usable Budget / GPU      : {est.gpu_usable_vram.format_both()}",
            f"  Headroom vs Usable Cap   : {_fmt_signed_mem(est.headroom_bytes_per_gpu)}",
        ]
    )
    if tp > 1:
        lines.append(
            f"  Cluster KV Cache Total   : {est.kv_cache_cluster_total.format_both()} "
            f"(KV heads/GPU={est.kv_heads_per_rank}, replication={est.kv_replication_factor}x)"
        )
    if est.notes:
        lines.append("-" * 68)
        lines.append("Assumptions & Notes:")
        for note in est.notes:
            lines.append(f"  * {note}")
    return "\n".join(lines)


def max_concurrency_to_dict(
    model: ModelSpec,
    gpu: GPUSpec,
    res: MaxConcurrencyResult,
    *,
    weight_precision: str,
    kv_cache_dtype: str,
    tp_size: int = 1,
) -> dict[str, Any]:
    return {
        "kind": "max_concurrency",
        "estimated_not_measured": True,
        "model": model.name,
        "gpu": gpu.name,
        "tp_size": tp_size,
        "weight_precision": weight_precision,
        "kv_cache_dtype": kv_cache_dtype,
        "sequence_length": res.sequence_length,
        "max_concurrency": res.max_concurrency,
        "kv_budget": _mem_dict(res.kv_budget),
        "kv_per_sequence": _mem_dict(res.kv_per_sequence),
        "notes": list(res.notes),
    }


def format_max_concurrency_human(
    model: ModelSpec,
    gpu: GPUSpec,
    res: MaxConcurrencyResult,
    *,
    weight_precision: str,
    kv_cache_dtype: str,
    tp_size: int = 1,
) -> str:
    lines = [
        "Maximum Concurrency Estimate (Analytical)",
        "=" * 68,
        f"Model            : {model.name} (weights={weight_precision}, kv={kv_cache_dtype})",
        f"Hardware         : {tp_size}x {gpu.name} ({gpu.vram.format_both()} VRAM/GPU)",
        f"Target Context   : {res.sequence_length:,} tokens/sequence",
        "-" * 68,
        f"Max Concurrency  : {res.max_concurrency} concurrent sequence(s)",
        f"KV Budget / GPU  : {res.kv_budget.format_both()}",
        f"KV / Sequence    : {res.kv_per_sequence.format_both()}",
    ]
    if res.notes:
        lines.append("-" * 68)
        lines.append("Assumptions & Notes:")
        for note in res.notes:
            lines.append(f"  * {note}")
    return "\n".join(lines)


def max_context_to_dict(
    model: ModelSpec,
    gpu: GPUSpec,
    res: MaxContextResult,
    *,
    weight_precision: str,
    kv_cache_dtype: str,
) -> dict[str, Any]:
    return {
        "kind": "max_context",
        "estimated_not_measured": True,
        "model": model.name,
        "gpu": gpu.name,
        "weight_precision": weight_precision,
        "kv_cache_dtype": kv_cache_dtype,
        "batch_size": res.batch_size,
        "max_context_tokens": res.max_context_tokens,
        "uncapped_memory_context_tokens": res.uncapped_memory_context_tokens,
        "model_max_position_embeddings": model.max_position_embeddings,
        "capped_by_model_limit": res.capped_by_model_limit,
        "kv_budget": _mem_dict(res.kv_budget),
        "kv_per_token_across_batch": _mem_dict(res.kv_per_token_across_batch),
        "notes": list(res.notes),
    }


def format_max_context_human(
    model: ModelSpec,
    gpu: GPUSpec,
    res: MaxContextResult,
    *,
    weight_precision: str,
    kv_cache_dtype: str,
) -> str:
    lines = [
        "Maximum Context Length Estimate (Analytical)",
        "=" * 68,
        f"Model            : {model.name} (weights={weight_precision}, kv={kv_cache_dtype})",
        f"Hardware         : 1x {gpu.name} ({gpu.vram.format_both()} VRAM)",
        f"Batch Size       : {res.batch_size}",
        "-" * 68,
        f"Max Context      : {res.max_context_tokens:,} tokens/sequence",
        f"Memory Ceiling   : {res.uncapped_memory_context_tokens:,} tokens/sequence",
        f"Model Limit      : {model.max_position_embeddings:,} tokens",
        f"KV Budget        : {res.kv_budget.format_both()}",
    ]
    if res.notes:
        lines.append("-" * 68)
        lines.append("Assumptions & Notes:")
        for note in res.notes:
            lines.append(f"  * {note}")
    return "\n".join(lines)


def models_to_dict(models: list[ModelSpec]) -> list[dict[str, Any]]:
    return [
        {
            "name": m.name,
            "num_parameters": m.num_parameters,
            "num_hidden_layers": m.num_hidden_layers,
            "num_attention_heads": m.num_attention_heads,
            "num_key_value_heads": m.num_key_value_heads,
            "head_dim": m.effective_head_dim,
            "attention_type": m.attention_type.value,
            "max_position_embeddings": m.max_position_embeddings,
            "source": m.source,
        }
        for m in models
    ]


def format_models_human(models: list[ModelSpec]) -> str:
    header = (
        f"{'Model':<18} {'Params':>8} {'Layers':>6} {'Q/KV Heads':>11} "
        f"{'HeadDim':>7} {'Attn':>5} {'MaxCtx':>9}"
    )
    lines = [header, "-" * len(header)]
    for m in models:
        heads = f"{m.num_attention_heads}/{m.num_key_value_heads}"
        lines.append(
            f"{m.name:<18} {m.num_parameters / 1e9:>7.2f}B {m.num_hidden_layers:>6} "
            f"{heads:>11} {m.effective_head_dim:>7} {m.attention_type.value.upper():>5} "
            f"{m.max_position_embeddings:>9,}"
        )
    return "\n".join(lines)


def gpus_to_dict(gpus: list[GPUSpec]) -> list[dict[str, Any]]:
    return [
        {
            "name": g.name,
            "vram": _mem_dict(g.vram),
            "memory_bandwidth_gb_s": g.memory_bandwidth_gb_s,
            "memory_type": g.memory_type,
            "source": g.source,
        }
        for g in gpus
    ]


def format_gpus_human(gpus: list[GPUSpec]) -> str:
    header = f"{'GPU':<18} {'VRAM (GiB)':>11} {'VRAM (GB)':>10} {'Memory':>8} {'BW (GB/s)':>10}"
    lines = [header, "-" * len(header)]
    for g in gpus:
        bw = f"{g.memory_bandwidth_gb_s:,.0f}" if g.memory_bandwidth_gb_s is not None else "n/a"
        lines.append(
            f"{g.name:<18} {g.vram.gib:>11.2f} {g.vram.gb:>10.2f} "
            f"{g.memory_type or 'n/a':>8} {bw:>10}"
        )
    return "\n".join(lines)


def dumps_json(payload: Any) -> str:
    """Serialize payload as deterministic, indented JSON."""
    return json.dumps(payload, indent=2, sort_keys=False)
