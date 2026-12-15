"""Offline Hugging Face config.json loader with architecture guardrails."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from inference_capacity_planner.models import ModelSpec

UNSUPPORTED_NON_TRANSFORMER_MODEL_TYPES: frozenset[str] = frozenset(
    {
        "mamba",
        "mamba2",
        "jamba",
        "rwkv",
        "rwkv6",
        "retnet",
        "recurrent_gemma",
        "hybrid_mamba",
    }
)


class UnsupportedArchitectureError(ValueError):
    """Raised when a config.json uses an attention/memory layout not modeled by standard KV math."""


def _first_present(cfg: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in cfg and cfg[key] is not None:
            return cfg[key]
    return None


def _estimate_dense_transformer_parameters(
    *,
    num_hidden_layers: int,
    hidden_size: int,
    num_attention_heads: int,
    num_key_value_heads: int,
    head_dim: int,
    intermediate_size: int,
    vocab_size: int,
    tie_word_embeddings: bool,
    gated_mlp: bool = True,
) -> int:
    """Approximate total parameters for a dense decoder-only transformer."""
    q_proj = hidden_size * (num_attention_heads * head_dim)
    k_proj = hidden_size * (num_key_value_heads * head_dim)
    v_proj = hidden_size * (num_key_value_heads * head_dim)
    o_proj = (num_attention_heads * head_dim) * hidden_size
    attn_per_layer = q_proj + k_proj + v_proj + o_proj

    # SwiGLU / GeGLU uses 3 projections (gate, up, down); classic FFN uses 2.
    mlp_matrices = 3 if gated_mlp else 2
    mlp_per_layer = mlp_matrices * hidden_size * intermediate_size
    norms_per_layer = 2 * hidden_size

    embed_params = vocab_size * hidden_size
    lm_head_params = 0 if tie_word_embeddings else vocab_size * hidden_size
    final_norm = hidden_size

    return (
        embed_params
        + lm_head_params
        + final_norm
        + num_hidden_layers * (attn_per_layer + mlp_per_layer + norms_per_layer)
    )


def load_model_spec_from_hf_dict(
    cfg: dict[str, Any],
    *,
    name: str | None = None,
    num_parameters: int | None = None,
    source: str = "",
) -> ModelSpec:
    """Construct a ModelSpec from a parsed Hugging Face ``config.json`` dictionary.

    Raises ``UnsupportedArchitectureError`` for architectures whose KV/state
    memory does not follow conventional MHA/GQA/MQA transformer formulas (such
    as DeepSeek MLA or Mamba/SSM models) so callers do not get silently wrong
    memory estimates.
    """
    model_type = str(cfg.get("model_type", "")).strip().lower()
    if model_type in UNSUPPORTED_NON_TRANSFORMER_MODEL_TYPES:
        raise UnsupportedArchitectureError(
            f"Model type {model_type!r} uses recurrent/SSM or hybrid state caching rather than "
            "conventional transformer KV cache and is not supported by this estimator."
        )

    if cfg.get("kv_lora_rank") is not None:
        raise UnsupportedArchitectureError(
            "Model defines kv_lora_rank (Multi-head Latent Attention / MLA, e.g. DeepSeek-V2/V3). "
            "MLA compresses KV cache into latent vectors and is not accurately modeled by "
            "standard MHA/GQA/MQA KV cache formulas."
        )

    is_moe = any(
        cfg.get(k) is not None and int(cfg[k]) > 1
        for k in ("num_local_experts", "n_routed_experts", "num_experts")
    )
    if is_moe and num_parameters is None:
        raise UnsupportedArchitectureError(
            "Mixture-of-Experts (MoE) config detected without explicit num_parameters; pass "
            "--params-b with the total parameter count so weight memory is not underestimated."
        )

    layers = _first_present(cfg, ("num_hidden_layers", "n_layer", "num_layers"))
    attn_heads = _first_present(cfg, ("num_attention_heads", "n_head", "num_heads"))
    hidden_size = _first_present(cfg, ("hidden_size", "n_embd", "d_model"))

    if layers is None or attn_heads is None or hidden_size is None:
        raise ValueError(
            "config.json is missing required transformer keys "
            "(num_hidden_layers, num_attention_heads, hidden_size)."
        )

    kv_heads = _first_present(cfg, ("num_key_value_heads", "num_kv_heads"))
    if kv_heads is None:
        kv_heads = 1 if cfg.get("multi_query") is True else int(attn_heads)

    head_dim_raw = cfg.get("head_dim")
    head_dim = int(head_dim_raw) if head_dim_raw is not None else None
    effective_head_dim = head_dim if head_dim is not None else int(hidden_size) // int(attn_heads)

    max_pos = _first_present(cfg, ("max_position_embeddings", "n_positions", "seq_length")) or 4096
    sliding_window_raw = cfg.get("sliding_window")
    sliding_window = int(sliding_window_raw) if isinstance(sliding_window_raw, int) else None

    if num_parameters is None:
        vocab_size = _first_present(cfg, ("vocab_size",))
        intermediate_size = _first_present(cfg, ("intermediate_size", "n_inner", "ffn_hidden_size"))
        if vocab_size is None or intermediate_size is None:
            raise ValueError(
                "Cannot derive parameter count from config.json without vocab_size and "
                "intermediate_size; supply --params-b explicitly."
            )
        tie_embeddings = bool(cfg.get("tie_word_embeddings", False))
        gated_mlp = model_type not in {"gpt2", "gpt_neox", "opt", "falcon", "bloom"}
        num_parameters = _estimate_dense_transformer_parameters(
            num_hidden_layers=int(layers),
            hidden_size=int(hidden_size),
            num_attention_heads=int(attn_heads),
            num_key_value_heads=int(kv_heads),
            head_dim=effective_head_dim,
            intermediate_size=int(intermediate_size),
            vocab_size=int(vocab_size),
            tie_word_embeddings=tie_embeddings,
            gated_mlp=gated_mlp,
        )

    resolved_name = name or str(cfg.get("_name_or_path") or model_type or "hf-config-model")
    return ModelSpec(
        name=resolved_name,
        num_parameters=int(num_parameters),
        num_hidden_layers=int(layers),
        num_attention_heads=int(attn_heads),
        num_key_value_heads=int(kv_heads),
        hidden_size=int(hidden_size),
        head_dim=head_dim,
        max_position_embeddings=int(max_pos),
        sliding_window=sliding_window,
        source=source,
    )


def load_model_spec_from_hf_config(
    path: str | Path,
    *,
    name: str | None = None,
    num_parameters: int | None = None,
) -> ModelSpec:
    """Load a ModelSpec from a local Hugging Face ``config.json`` file."""
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Model config file not found: {config_path}")
    data = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {config_path}, got {type(data).__name__}")
    return load_model_spec_from_hf_dict(
        data,
        name=name or config_path.parent.name or config_path.stem,
        num_parameters=num_parameters,
        source=str(config_path),
    )
