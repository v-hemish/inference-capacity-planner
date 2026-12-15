"""Model weight memory estimation across floating-point and quantized formats."""

from __future__ import annotations

import math
from dataclasses import dataclass

from inference_capacity_planner.models import ModelSpec
from inference_capacity_planner.units import MemorySize


@dataclass(frozen=True, slots=True)
class WeightPrecisionSpec:
    """Precision and quantization assumptions for stored model weights.

    Attributes:
        name: Canonical precision identifier (e.g. ``bf16``, ``fp8``, ``awq-int4``).
        bits_per_parameter: Effective payload bits per parameter before metadata.
        default_metadata_overhead_ratio: Fractional overhead applied to payload bytes
            to approximate quantization scales, zero-points, and unquantized layers
            (embeddings, norms, lm_head). Set to 0.0 for uniform unquantized dtypes.
        description: Human-readable explanation of the format assumption.
    """

    name: str
    bits_per_parameter: float
    default_metadata_overhead_ratio: float
    description: str


WEIGHT_PRECISIONS: dict[str, WeightPrecisionSpec] = {
    "fp32": WeightPrecisionSpec(
        name="fp32",
        bits_per_parameter=32.0,
        default_metadata_overhead_ratio=0.0,
        description="32-bit IEEE 754 floating point (4 bytes/param)",
    ),
    "bf16": WeightPrecisionSpec(
        name="bf16",
        bits_per_parameter=16.0,
        default_metadata_overhead_ratio=0.0,
        description="16-bit bfloat16 (2 bytes/param)",
    ),
    "fp16": WeightPrecisionSpec(
        name="fp16",
        bits_per_parameter=16.0,
        default_metadata_overhead_ratio=0.0,
        description="16-bit IEEE 754 half precision (2 bytes/param)",
    ),
    "fp8": WeightPrecisionSpec(
        name="fp8",
        bits_per_parameter=8.0,
        default_metadata_overhead_ratio=0.02,
        description="8-bit FP8 weights with ~2% scale/unquantized layer overhead",
    ),
    "int8": WeightPrecisionSpec(
        name="int8",
        bits_per_parameter=8.0,
        default_metadata_overhead_ratio=0.03,
        description="8-bit integer weights with ~3% scale and unquantized layer overhead",
    ),
    "int4": WeightPrecisionSpec(
        name="int4",
        bits_per_parameter=4.0,
        default_metadata_overhead_ratio=0.10,
        description=(
            "4-bit group-quantized weights (e.g. group size 128) with ~10% overhead for "
            "FP16 scales, zero-points, and FP16 embeddings/norms/lm_head"
        ),
    ),
    "awq": WeightPrecisionSpec(
        name="awq",
        bits_per_parameter=4.0,
        default_metadata_overhead_ratio=0.10,
        description="AWQ 4-bit group-128 quantization (~10% scales/zeros + FP16 head overhead)",
    ),
    "gptq": WeightPrecisionSpec(
        name="gptq",
        bits_per_parameter=4.0,
        default_metadata_overhead_ratio=0.10,
        description="GPTQ 4-bit group-128 quantization (~10% scales/zeros + FP16 head overhead)",
    ),
    "nf4": WeightPrecisionSpec(
        name="nf4",
        bits_per_parameter=4.0,
        default_metadata_overhead_ratio=0.12,
        description="BitsAndBytes NF4 4-bit quantization (~12% quant state + FP16 head overhead)",
    ),
}


@dataclass(frozen=True, slots=True)
class WeightMemoryEstimate:
    """Breakdown of estimated static weight memory on GPU(s)."""

    precision_name: str
    bits_per_parameter: float
    metadata_overhead_ratio: float
    raw_weights: MemorySize
    metadata_overhead: MemorySize
    total: MemorySize
    notes: tuple[str, ...]


def resolve_weight_precision(precision: str) -> WeightPrecisionSpec:
    """Look up a named weight precision specification (case-insensitive)."""
    key = precision.strip().lower()
    if key not in WEIGHT_PRECISIONS:
        valid = ", ".join(sorted(WEIGHT_PRECISIONS))
        raise ValueError(f"Unsupported weight precision {precision!r}. Choose from: {valid}")
    return WEIGHT_PRECISIONS[key]


def estimate_weight_memory(
    model: ModelSpec,
    precision: str = "bf16",
    *,
    bits_per_parameter: float | None = None,
    metadata_overhead_ratio: float | None = None,
    include_metadata: bool = True,
) -> WeightMemoryEstimate:
    """Estimate total memory required to hold model weights.

    Formula:
        raw_bytes = ceil(num_parameters * bits_per_parameter / 8)
        metadata_bytes = ceil(raw_bytes * metadata_overhead_ratio)  (if include_metadata)
        total_bytes = raw_bytes + metadata_bytes
    """
    spec = resolve_weight_precision(precision)
    effective_bits = (
        spec.bits_per_parameter if bits_per_parameter is None else float(bits_per_parameter)
    )
    if effective_bits <= 0 or effective_bits > 64:
        raise ValueError(f"bits_per_parameter must be in (0, 64], got {effective_bits}")

    if not include_metadata:
        effective_ratio = 0.0
    elif metadata_overhead_ratio is not None:
        effective_ratio = float(metadata_overhead_ratio)
    else:
        effective_ratio = spec.default_metadata_overhead_ratio

    if effective_ratio < 0:
        raise ValueError(f"metadata_overhead_ratio must be non-negative, got {effective_ratio}")

    raw_bytes = math.ceil(model.num_parameters * (effective_bits / 8.0))
    metadata_bytes = math.ceil(raw_bytes * effective_ratio)
    raw_mem = MemorySize(raw_bytes)
    meta_mem = MemorySize(metadata_bytes)

    notes: list[str] = []
    if include_metadata and effective_ratio > 0:
        notes.append(
            f"Includes {effective_ratio * 100:.1f}% quantization metadata & unquantized-layer "
            f"allowance ({spec.name})."
        )
    elif not include_metadata and spec.default_metadata_overhead_ratio > 0:
        notes.append(
            "Quantization metadata and unquantized layers (embeddings/norms/lm_head) are "
            "excluded because include_metadata=False."
        )

    return WeightMemoryEstimate(
        precision_name=spec.name,
        bits_per_parameter=effective_bits,
        metadata_overhead_ratio=effective_ratio,
        raw_weights=raw_mem,
        metadata_overhead=meta_mem,
        total=raw_mem + meta_mem,
        notes=tuple(notes),
    )
