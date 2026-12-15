"""Built-in catalog of verified public LLM architectures and GPU hardware specs."""

from __future__ import annotations

from inference_capacity_planner.hardware import GPUSpec
from inference_capacity_planner.models import ModelSpec

MODEL_CATALOG: dict[str, ModelSpec] = {
    "llama-3.1-8b": ModelSpec(
        name="llama-3.1-8b",
        num_parameters=8_030_000_000,
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=8,
        hidden_size=4096,
        max_position_embeddings=131_072,
        source="https://huggingface.co/meta-llama/Llama-3.1-8B/blob/main/config.json",
    ),
    "llama-3.1-70b": ModelSpec(
        name="llama-3.1-70b",
        num_parameters=70_600_000_000,
        num_hidden_layers=80,
        num_attention_heads=64,
        num_key_value_heads=8,
        hidden_size=8192,
        max_position_embeddings=131_072,
        source="https://huggingface.co/meta-llama/Llama-3.1-70B/blob/main/config.json",
    ),
    "qwen2.5-7b": ModelSpec(
        name="qwen2.5-7b",
        num_parameters=7_610_000_000,
        num_hidden_layers=28,
        num_attention_heads=28,
        num_key_value_heads=4,
        hidden_size=3584,
        max_position_embeddings=131_072,
        source="https://huggingface.co/Qwen/Qwen2.5-7B/blob/main/config.json",
    ),
    "qwen2.5-32b": ModelSpec(
        name="qwen2.5-32b",
        num_parameters=32_500_000_000,
        num_hidden_layers=64,
        num_attention_heads=40,
        num_key_value_heads=8,
        hidden_size=5120,
        max_position_embeddings=131_072,
        source="https://huggingface.co/Qwen/Qwen2.5-32B/blob/main/config.json",
    ),
    "qwen2.5-72b": ModelSpec(
        name="qwen2.5-72b",
        num_parameters=72_700_000_000,
        num_hidden_layers=80,
        num_attention_heads=64,
        num_key_value_heads=8,
        hidden_size=8192,
        max_position_embeddings=131_072,
        source="https://huggingface.co/Qwen/Qwen2.5-72B/blob/main/config.json",
    ),
    "mistral-7b-v0.3": ModelSpec(
        name="mistral-7b-v0.3",
        num_parameters=7_250_000_000,
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=8,
        hidden_size=4096,
        max_position_embeddings=32_768,
        source="https://huggingface.co/mistralai/Mistral-7B-v0.3/blob/main/config.json",
    ),
    "falcon-7b": ModelSpec(
        name="falcon-7b",
        num_parameters=6_920_000_000,
        num_hidden_layers=32,
        num_attention_heads=71,
        num_key_value_heads=1,
        hidden_size=4544,
        max_position_embeddings=2_048,
        source="https://huggingface.co/tiiuae/falcon-7b/blob/main/config.json",
    ),
}


GPU_CATALOG: dict[str, GPUSpec] = {
    "rtx-5070-ti": GPUSpec.from_vram(
        name="rtx-5070-ti",
        vram_amount=16.0,
        unit="gib",
        memory_bandwidth_gb_s=896.0,
        memory_type="GDDR7",
        source="NVIDIA GeForce RTX 5070 Ti specs (16 GB GDDR7, 896 GB/s)",
    ),
    "rtx-4090": GPUSpec.from_vram(
        name="rtx-4090",
        vram_amount=24.0,
        unit="gib",
        memory_bandwidth_gb_s=1008.0,
        memory_type="GDDR6X",
        source="NVIDIA GeForce RTX 4090 specs (24 GB GDDR6X, 1,008 GB/s)",
    ),
    "a100-80gb-pcie": GPUSpec.from_vram(
        name="a100-80gb-pcie",
        vram_amount=80.0,
        unit="gib",
        memory_bandwidth_gb_s=1935.0,
        memory_type="HBM2e",
        source="NVIDIA A100 80GB PCIe datasheet (80 GB HBM2e, 1,935 GB/s)",
    ),
    "a100-80gb-sxm": GPUSpec.from_vram(
        name="a100-80gb-sxm",
        vram_amount=80.0,
        unit="gib",
        memory_bandwidth_gb_s=2039.0,
        memory_type="HBM2e",
        source="NVIDIA A100 80GB SXM4 datasheet (80 GB HBM2e, 2,039 GB/s)",
    ),
    "h100-80gb-pcie": GPUSpec.from_vram(
        name="h100-80gb-pcie",
        vram_amount=80.0,
        unit="gib",
        memory_bandwidth_gb_s=2000.0,
        memory_type="HBM3",
        source="NVIDIA H100 80GB PCIe datasheet (80 GB HBM3, 2.0 TB/s)",
    ),
    "h100-80gb-sxm": GPUSpec.from_vram(
        name="h100-80gb-sxm",
        vram_amount=80.0,
        unit="gib",
        memory_bandwidth_gb_s=3350.0,
        memory_type="HBM3",
        source="NVIDIA H100 80GB SXM5 datasheet (80 GB HBM3, 3.35 TB/s)",
    ),
}

GPU_ALIASES: dict[str, str] = {
    "a100-80gb": "a100-80gb-sxm",
    "a100": "a100-80gb-sxm",
    "h100-80gb": "h100-80gb-sxm",
    "h100": "h100-80gb-sxm",
    "5070-ti": "rtx-5070-ti",
    "4090": "rtx-4090",
}


def get_model(name: str) -> ModelSpec:
    """Look up a built-in model specification by name (case-insensitive)."""
    key = name.strip().lower()
    if key not in MODEL_CATALOG:
        valid = ", ".join(sorted(MODEL_CATALOG))
        raise KeyError(f"Unknown model {name!r}. Available built-in models: {valid}")
    return MODEL_CATALOG[key]


def list_models() -> list[ModelSpec]:
    """Return all built-in model specifications sorted by name."""
    return [MODEL_CATALOG[k] for k in sorted(MODEL_CATALOG)]


def get_gpu(name: str) -> GPUSpec:
    """Look up a built-in GPU specification by canonical name or alias."""
    key = name.strip().lower()
    resolved = GPU_ALIASES.get(key, key)
    if resolved not in GPU_CATALOG:
        valid = ", ".join(sorted(GPU_CATALOG))
        raise KeyError(f"Unknown GPU {name!r}. Available built-in GPUs: {valid}")
    return GPU_CATALOG[resolved]


def list_gpus() -> list[GPUSpec]:
    """Return all built-in GPU specifications sorted by name."""
    return [GPU_CATALOG[k] for k in sorted(GPU_CATALOG)]
