"""Command-line interface for inference-capacity-planner."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from inference_capacity_planner import __version__
from inference_capacity_planner.capacity import RuntimeOverheadConfig
from inference_capacity_planner.catalog import get_gpu, get_model, list_gpus, list_models
from inference_capacity_planner.formatting import (
    capacity_to_dict,
    dumps_json,
    format_capacity_human,
    format_gpus_human,
    format_max_concurrency_human,
    format_max_context_human,
    format_models_human,
    gpus_to_dict,
    max_concurrency_to_dict,
    max_context_to_dict,
    models_to_dict,
)
from inference_capacity_planner.hardware import GPUSpec
from inference_capacity_planner.hf_config import load_model_spec_from_hf_config
from inference_capacity_planner.kv_cache import KV_CACHE_DTYPES
from inference_capacity_planner.models import ModelSpec
from inference_capacity_planner.parallelism import (
    TensorParallelConfig,
    estimate_tensor_parallel_capacity,
    estimate_tp_max_concurrency,
)
from inference_capacity_planner.scenarios import (
    compare_scenarios,
    comparison_to_dict,
    format_comparison_human,
)
from inference_capacity_planner.solvers import (
    MaxConcurrencyResult,
    estimate_max_concurrency,
    estimate_max_context_length,
)
from inference_capacity_planner.units import MemorySize
from inference_capacity_planner.weights import WEIGHT_PRECISIONS


def _add_model_gpu_and_precision_args(parser: argparse.ArgumentParser) -> None:
    model_group = parser.add_argument_group("Model Selection")
    model_group.add_argument(
        "--model",
        type=str,
        default=None,
        help="Built-in model name (see `list-models`).",
    )
    model_group.add_argument(
        "--model-config",
        type=str,
        default=None,
        help="Path to a local Hugging Face config.json file (offline, no downloads).",
    )
    model_group.add_argument(
        "--params-b",
        type=float,
        default=None,
        help="Custom model parameter count in billions (e.g. 8.03).",
    )
    model_group.add_argument("--layers", type=int, default=None, help="Custom num_hidden_layers.")
    model_group.add_argument(
        "--attention-heads", type=int, default=None, help="Custom num_attention_heads."
    )
    model_group.add_argument(
        "--kv-heads", type=int, default=None, help="Custom num_key_value_heads (GQA/MQA)."
    )
    model_group.add_argument("--hidden-size", type=int, default=None, help="Custom hidden_size.")
    model_group.add_argument(
        "--head-dim",
        type=int,
        default=None,
        help="Optional explicit head_dim (defaults to hidden_size // attention_heads).",
    )
    model_group.add_argument(
        "--max-position-embeddings",
        type=int,
        default=4096,
        help="Custom model max_position_embeddings (default: 4096).",
    )

    hw_group = parser.add_argument_group("Hardware Selection")
    hw_group.add_argument(
        "--gpu",
        type=str,
        default=None,
        help="Built-in GPU name or alias (see `list-gpus`).",
    )
    hw_group.add_argument(
        "--vram-gib",
        type=float,
        default=None,
        help="Custom GPU VRAM capacity in binary GiB (2^30 bytes).",
    )
    hw_group.add_argument(
        "--vram-gb",
        type=float,
        default=None,
        help="Custom GPU VRAM capacity in decimal GB (10^9 bytes).",
    )

    prec_group = parser.add_argument_group("Precision & KV Cache")
    prec_group.add_argument(
        "--weight-precision",
        type=str,
        default="bf16",
        choices=sorted(WEIGHT_PRECISIONS),
        help="Model weight precision/quantization preset (default: bf16).",
    )
    prec_group.add_argument(
        "--bits-per-param",
        type=float,
        default=None,
        help="Override effective bits per parameter for weights.",
    )
    prec_group.add_argument(
        "--metadata-overhead-ratio",
        type=float,
        default=None,
        help="Override quantization metadata overhead ratio (e.g. 0.10 for 10%%).",
    )
    prec_group.add_argument(
        "--no-quant-metadata",
        action="store_true",
        help="Exclude quantization scale/zero-point metadata allowance.",
    )
    prec_group.add_argument(
        "--kv-cache-dtype",
        type=str,
        default="bf16",
        choices=sorted(KV_CACHE_DTYPES),
        help="KV cache tensor precision (default: bf16).",
    )
    prec_group.add_argument(
        "--kv-block-size",
        type=int,
        default=None,
        help="Optional PagedAttention block size in tokens (e.g. 16).",
    )

    overhead_group = parser.add_argument_group("Runtime Overhead Assumptions")
    overhead_group.add_argument(
        "--cuda-context-gib",
        type=float,
        default=0.75,
        help="CUDA runtime context overhead in GiB/GPU (default: 0.75).",
    )
    overhead_group.add_argument(
        "--activation-workspace-gib",
        type=float,
        default=0.50,
        help="Activation/scratchpad workspace overhead in GiB/GPU (default: 0.50).",
    )
    overhead_group.add_argument(
        "--cuda-graphs-gib",
        type=float,
        default=0.25,
        help="CUDA graph capture memory overhead in GiB/GPU (default: 0.25).",
    )
    overhead_group.add_argument(
        "--fragmentation-ratio",
        type=float,
        default=0.05,
        help="Allocator fragmentation allowance ratio (default: 0.05).",
    )
    overhead_group.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.90,
        help="Usable VRAM fraction cap (default: 0.90).",
    )

    parser.add_argument(
        "--format",
        dest="output_format",
        choices=["human", "json"],
        default="human",
        help="Output format (default: human).",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="inference-capacity-planner",
        description="CPU-only LLM inference memory and approximate GPU capacity planner.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # estimate
    est = subparsers.add_parser(
        "estimate",
        help="Estimate per-GPU weight, KV cache, and runtime overhead memory for a workload.",
    )
    _add_model_gpu_and_precision_args(est)
    est.add_argument(
        "--seq-len",
        type=int,
        default=4096,
        help="Sequence length (prompt + generation tokens) per request (default: 4096).",
    )
    est.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Number of concurrent sequences (default: 1).",
    )
    est.add_argument(
        "--tp-size",
        type=int,
        default=1,
        help="Tensor parallelism degree across homogeneous GPUs (default: 1).",
    )
    est.add_argument(
        "--nccl-workspace-gib",
        type=float,
        default=0.25,
        help="Per-GPU NCCL workspace overhead in GiB when tp-size > 1 (default: 0.25).",
    )
    est.add_argument(
        "--apply-sliding-window",
        action="store_true",
        help="Cap KV cache length at model sliding_window when defined.",
    )

    # max-concurrency
    conc = subparsers.add_parser(
        "max-concurrency",
        help="Estimate maximum concurrent sequences at a fixed context length.",
    )
    _add_model_gpu_and_precision_args(conc)
    conc.add_argument(
        "--seq-len",
        type=int,
        default=4096,
        help="Target context length per concurrent sequence (default: 4096).",
    )
    conc.add_argument(
        "--tp-size",
        type=int,
        default=1,
        help="Tensor parallelism degree across homogeneous GPUs (default: 1).",
    )
    conc.add_argument(
        "--nccl-workspace-gib",
        type=float,
        default=0.25,
        help="Per-GPU NCCL workspace overhead in GiB when tp-size > 1 (default: 0.25).",
    )
    conc.add_argument(
        "--apply-sliding-window",
        action="store_true",
        help="Cap KV cache length at model sliding_window when defined.",
    )

    # max-context
    ctx = subparsers.add_parser(
        "max-context",
        help="Estimate maximum context length (tokens/sequence) at a target batch size.",
    )
    _add_model_gpu_and_precision_args(ctx)
    ctx.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Target concurrent batch size (default: 1).",
    )
    ctx.add_argument(
        "--ignore-model-max-position",
        action="store_true",
        help="Do not cap result to model max_position_embeddings.",
    )

    # compare
    cmp = subparsers.add_parser(
        "compare",
        help="Compare a model across multiple GPUs and weight precisions side-by-side.",
    )
    cmp.add_argument("--model", type=str, required=True, help="Built-in model name.")
    cmp.add_argument(
        "--gpus",
        type=str,
        default="rtx-5070-ti,rtx-4090,a100-80gb-sxm,h100-80gb-sxm",
        help="Comma-separated GPU names/aliases.",
    )
    cmp.add_argument(
        "--precisions",
        type=str,
        default="bf16,fp8,awq",
        help="Comma-separated weight precision presets.",
    )
    cmp.add_argument("--seq-len", type=int, default=4096, help="Sequence length (default: 4096).")
    cmp.add_argument("--batch-size", type=int, default=1, help="Batch size (default: 1).")
    cmp.add_argument(
        "--kv-cache-dtype",
        type=str,
        default="bf16",
        choices=sorted(KV_CACHE_DTYPES),
        help="KV cache dtype (default: bf16).",
    )
    cmp.add_argument("--tp-size", type=int, default=1, help="Tensor parallelism degree.")
    cmp.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.90,
        help="Usable VRAM fraction cap (default: 0.90).",
    )
    cmp.add_argument("--format", dest="output_format", choices=["human", "json"], default="human")

    # list-models
    lm = subparsers.add_parser("list-models", help="List built-in verified LLM specifications.")
    lm.add_argument("--format", dest="output_format", choices=["human", "json"], default="human")

    # list-gpus
    lg = subparsers.add_parser("list-gpus", help="List built-in verified GPU specifications.")
    lg.add_argument("--format", dest="output_format", choices=["human", "json"], default="human")

    return parser


def _resolve_model(args: argparse.Namespace) -> ModelSpec:
    if args.model is not None and args.model_config is not None:
        raise ValueError("Specify either --model or --model-config, not both.")
    custom_arch_flags = {
        "--params-b": args.params_b,
        "--layers": args.layers,
        "--attention-heads": args.attention_heads,
        "--kv-heads": args.kv_heads,
        "--hidden-size": args.hidden_size,
        "--head-dim": args.head_dim,
    }
    if args.model is not None:
        supplied = [flag for flag, val in custom_arch_flags.items() if val is not None]
        if supplied:
            raise ValueError(
                "Cannot combine --model with custom architecture override flag(s): "
                + ", ".join(supplied)
            )
        return get_model(args.model)
    if args.model_config is not None:
        explicit_params = (
            round(args.params_b * 1_000_000_000) if args.params_b is not None else None
        )
        return load_model_spec_from_hf_config(args.model_config, num_parameters=explicit_params)

    required = {
        "--params-b": args.params_b,
        "--layers": args.layers,
        "--attention-heads": args.attention_heads,
        "--kv-heads": args.kv_heads,
        "--hidden-size": args.hidden_size,
    }
    missing = [flag for flag, val in required.items() if val is None]
    if missing:
        raise ValueError(
            "Provide --model <name> or all custom model parameters: " + ", ".join(missing)
        )
    return ModelSpec(
        name="custom-model",
        num_parameters=round(args.params_b * 1_000_000_000),
        num_hidden_layers=args.layers,
        num_attention_heads=args.attention_heads,
        num_key_value_heads=args.kv_heads,
        hidden_size=args.hidden_size,
        head_dim=args.head_dim,
        max_position_embeddings=args.max_position_embeddings,
    )


def _resolve_gpu(args: argparse.Namespace) -> GPUSpec:
    chosen = [
        flag
        for flag, val in (
            ("--gpu", args.gpu),
            ("--vram-gib", args.vram_gib),
            ("--vram-gb", args.vram_gb),
        )
        if val is not None
    ]
    if len(chosen) > 1:
        raise ValueError(f"Specify only one GPU VRAM source, not both: {', '.join(chosen)}.")
    if args.gpu is not None:
        return get_gpu(args.gpu)
    if args.vram_gib is not None:
        return GPUSpec.from_vram(
            name=f"custom-{args.vram_gib:g}gib",
            vram_amount=args.vram_gib,
            unit="gib",
        )
    if args.vram_gb is not None:
        return GPUSpec.from_vram(
            name=f"custom-{args.vram_gb:g}gb",
            vram_amount=args.vram_gb,
            unit="gb",
        )
    raise ValueError("Provide one of --gpu <name>, --vram-gib <GiB>, or --vram-gb <GB>.")


def _resolve_overhead(args: argparse.Namespace) -> RuntimeOverheadConfig:
    return RuntimeOverheadConfig(
        cuda_context_gib=args.cuda_context_gib,
        activation_workspace_gib=args.activation_workspace_gib,
        cuda_graphs_gib=args.cuda_graphs_gib,
        allocator_fragmentation_ratio=args.fragmentation_ratio,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning POSIX exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "list-models":
            models = list_models()
            if args.output_format == "json":
                print(dumps_json(models_to_dict(models)))
            else:
                print(format_models_human(models))
            return 0

        if args.command == "list-gpus":
            gpus = list_gpus()
            if args.output_format == "json":
                print(dumps_json(gpus_to_dict(gpus)))
            else:
                print(format_gpus_human(gpus))
            return 0

        if args.command == "compare":
            model = get_model(args.model)
            gpu_specs = [get_gpu(name) for name in args.gpus.split(",") if name.strip()]
            prec_list = [p.strip() for p in args.precisions.split(",") if p.strip()]
            overhead = RuntimeOverheadConfig(gpu_memory_utilization=args.gpu_memory_utilization)
            rows = compare_scenarios(
                model,
                gpu_specs,
                prec_list,
                sequence_length=args.seq_len,
                batch_size=args.batch_size,
                kv_cache_dtype=args.kv_cache_dtype,
                tp_size=args.tp_size,
                overhead_config=overhead,
            )
            if args.output_format == "json":
                print(dumps_json(comparison_to_dict(rows)))
            else:
                print(format_comparison_human(rows))
            return 0

        model = _resolve_model(args)
        gpu = _resolve_gpu(args)
        overhead = _resolve_overhead(args)

        if args.command == "estimate":
            tp_cfg = TensorParallelConfig(
                tp_size=args.tp_size,
                nccl_workspace_gib=args.nccl_workspace_gib,
            )
            est = estimate_tensor_parallel_capacity(
                model,
                gpu,
                sequence_length=args.seq_len,
                batch_size=args.batch_size,
                weight_precision=args.weight_precision,
                kv_cache_dtype=args.kv_cache_dtype,
                bits_per_parameter=args.bits_per_param,
                metadata_overhead_ratio=args.metadata_overhead_ratio,
                include_quant_metadata=not args.no_quant_metadata,
                apply_sliding_window=args.apply_sliding_window,
                kv_block_size=args.kv_block_size,
                overhead_config=overhead,
                tp_config=tp_cfg,
            )
            if args.output_format == "json":
                print(dumps_json(capacity_to_dict(est)))
            else:
                print(format_capacity_human(est))
            return 0

        if args.command == "max-concurrency":
            if args.tp_size == 1:
                res = estimate_max_concurrency(
                    model,
                    gpu,
                    sequence_length=args.seq_len,
                    weight_precision=args.weight_precision,
                    kv_cache_dtype=args.kv_cache_dtype,
                    bits_per_parameter=args.bits_per_param,
                    metadata_overhead_ratio=args.metadata_overhead_ratio,
                    include_quant_metadata=not args.no_quant_metadata,
                    apply_sliding_window=args.apply_sliding_window,
                    kv_block_size=args.kv_block_size,
                    overhead_config=overhead,
                )
            else:
                tp_cfg = TensorParallelConfig(
                    tp_size=args.tp_size,
                    nccl_workspace_gib=args.nccl_workspace_gib,
                )
                max_conc, tp_est = estimate_tp_max_concurrency(
                    model,
                    gpu,
                    sequence_length=args.seq_len,
                    weight_precision=args.weight_precision,
                    kv_cache_dtype=args.kv_cache_dtype,
                    bits_per_parameter=args.bits_per_param,
                    metadata_overhead_ratio=args.metadata_overhead_ratio,
                    include_quant_metadata=not args.no_quant_metadata,
                    apply_sliding_window=args.apply_sliding_window,
                    kv_block_size=args.kv_block_size,
                    overhead_config=overhead,
                    tp_config=tp_cfg,
                )
                probe = estimate_tensor_parallel_capacity(
                    model,
                    gpu,
                    sequence_length=args.seq_len,
                    batch_size=1,
                    weight_precision=args.weight_precision,
                    kv_cache_dtype=args.kv_cache_dtype,
                    bits_per_parameter=args.bits_per_param,
                    metadata_overhead_ratio=args.metadata_overhead_ratio,
                    include_quant_metadata=not args.no_quant_metadata,
                    apply_sliding_window=args.apply_sliding_window,
                    kv_block_size=args.kv_block_size,
                    overhead_config=overhead,
                    tp_config=tp_cfg,
                )
                kv_budget_bytes = (
                    tp_est.kv_cache_per_gpu.total.num_bytes + max(0, tp_est.headroom_bytes_per_gpu)
                    if tp_est is not None
                    else 0
                )
                res = MaxConcurrencyResult(
                    max_concurrency=max_conc,
                    sequence_length=args.seq_len,
                    kv_budget=MemorySize(kv_budget_bytes),
                    kv_per_sequence=probe.kv_cache_per_gpu.per_sequence,
                    capacity_at_max=None,
                    notes=probe.notes,
                )

            if args.output_format == "json":
                print(
                    dumps_json(
                        max_concurrency_to_dict(
                            model,
                            gpu,
                            res,
                            weight_precision=args.weight_precision,
                            kv_cache_dtype=args.kv_cache_dtype,
                            tp_size=args.tp_size,
                        )
                    )
                )
            else:
                print(
                    format_max_concurrency_human(
                        model,
                        gpu,
                        res,
                        weight_precision=args.weight_precision,
                        kv_cache_dtype=args.kv_cache_dtype,
                        tp_size=args.tp_size,
                    )
                )
            return 0

        if args.command == "max-context":
            ctx_res = estimate_max_context_length(
                model,
                gpu,
                batch_size=args.batch_size,
                weight_precision=args.weight_precision,
                kv_cache_dtype=args.kv_cache_dtype,
                bits_per_parameter=args.bits_per_param,
                metadata_overhead_ratio=args.metadata_overhead_ratio,
                include_quant_metadata=not args.no_quant_metadata,
                kv_block_size=args.kv_block_size,
                respect_model_max_position=not args.ignore_model_max_position,
                overhead_config=overhead,
            )
            if args.output_format == "json":
                print(
                    dumps_json(
                        max_context_to_dict(
                            model,
                            gpu,
                            ctx_res,
                            weight_precision=args.weight_precision,
                            kv_cache_dtype=args.kv_cache_dtype,
                        )
                    )
                )
            else:
                print(
                    format_max_context_human(
                        model,
                        gpu,
                        ctx_res,
                        weight_precision=args.weight_precision,
                        kv_cache_dtype=args.kv_cache_dtype,
                    )
                )
            return 0

    except (ValueError, KeyError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    return 2
