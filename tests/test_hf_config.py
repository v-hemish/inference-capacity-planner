"""Tests for offline Hugging Face config.json loading and architecture guardrails."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from inference_capacity_planner.cli import main
from inference_capacity_planner.hf_config import (
    UnsupportedArchitectureError,
    load_model_spec_from_hf_config,
    load_model_spec_from_hf_dict,
)
from inference_capacity_planner.models import AttentionType


def test_load_llama_style_config_derives_close_param_count(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(
        json.dumps(
            {
                "model_type": "llama",
                "num_hidden_layers": 32,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "hidden_size": 4096,
                "intermediate_size": 14336,
                "vocab_size": 128256,
                "max_position_embeddings": 131072,
                "tie_word_embeddings": False,
            }
        ),
        encoding="utf-8",
    )
    spec = load_model_spec_from_hf_config(cfg_file)
    assert spec.attention_type is AttentionType.GQA
    assert spec.effective_head_dim == 128
    # Exact Llama-3.1-8B is 8.03B; dense formula matches within <0.2%
    assert 8_000_000_000 <= spec.num_parameters <= 8_060_000_000


def test_load_gemma_explicit_head_dim_and_falcon_mqa() -> None:
    gemma_spec = load_model_spec_from_hf_dict(
        {
            "model_type": "gemma2",
            "num_hidden_layers": 42,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "hidden_size": 3584,
            "head_dim": 256,
            "max_position_embeddings": 8192,
        },
        num_parameters=9_240_000_000,
    )
    assert gemma_spec.effective_head_dim == 256

    falcon_spec = load_model_spec_from_hf_dict(
        {
            "model_type": "falcon",
            "n_layer": 32,
            "n_head": 71,
            "n_embd": 4544,
            "multi_query": True,
        },
        num_parameters=6_920_000_000,
    )
    assert falcon_spec.attention_type is AttentionType.MQA
    assert falcon_spec.num_key_value_heads == 1


def test_unsupported_mla_ssm_and_moe_without_params_rejected() -> None:
    with pytest.raises(UnsupportedArchitectureError, match="kv_lora_rank"):
        load_model_spec_from_hf_dict(
            {
                "model_type": "deepseek_v2",
                "num_hidden_layers": 60,
                "num_attention_heads": 128,
                "hidden_size": 5120,
                "kv_lora_rank": 512,
            }
        )

    with pytest.raises(UnsupportedArchitectureError, match="recurrent/SSM"):
        load_model_spec_from_hf_dict({"model_type": "mamba2"})

    with pytest.raises(UnsupportedArchitectureError, match="Mixture-of-Experts"):
        load_model_spec_from_hf_dict(
            {
                "model_type": "mixtral",
                "num_hidden_layers": 32,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "hidden_size": 4096,
                "num_local_experts": 8,
            }
        )

    # MoE succeeds when caller supplies explicit total parameter count
    mixtral = load_model_spec_from_hf_dict(
        {
            "model_type": "mixtral",
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "hidden_size": 4096,
            "num_local_experts": 8,
        },
        num_parameters=46_700_000_000,
    )
    assert mixtral.num_parameters == 46_700_000_000


def test_cli_model_config_flag(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(
        json.dumps(
            {
                "model_type": "llama",
                "num_hidden_layers": 32,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "hidden_size": 4096,
                "intermediate_size": 14336,
                "vocab_size": 128256,
                "max_position_embeddings": 131072,
            }
        ),
        encoding="utf-8",
    )
    rc = main(
        [
            "estimate",
            "--model-config",
            str(cfg_file),
            "--gpu",
            "rtx-4090",
            "--weight-precision",
            "bf16",
            "--format",
            "json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["fits"] is True
