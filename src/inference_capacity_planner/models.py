"""Core transformer architecture specifications for memory capacity modeling."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class AttentionType(StrEnum):
    """Standard transformer attention key-value head layout."""

    MHA = "mha"
    GQA = "gqa"
    MQA = "mqa"


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Transformer architecture specification for inference memory estimation.

    Attributes:
        name: Human-readable model identifier.
        num_parameters: Total parameter count (e.g. 8_030_000_000 for Llama-3.1-8B).
        num_hidden_layers: Number of decoder transformer layers.
        num_attention_heads: Number of query attention heads per layer.
        num_key_value_heads: Number of key/value heads per layer (1 for MQA,
            < num_attention_heads for GQA, == num_attention_heads for MHA).
        hidden_size: Hidden dimension size (d_model).
        head_dim: Per-head dimension. Defaults to ``hidden_size // num_attention_heads``
            when omitted; set explicitly for architectures where
            ``num_attention_heads * head_dim != hidden_size`` (e.g., Gemma 2, Qwen3).
        max_position_embeddings: Model's configured maximum context length.
        sliding_window: Optional sliding-window attention span, if configured.
        source: Optional citation or config URL documenting the architecture numbers.
    """

    name: str
    num_parameters: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    hidden_size: int
    head_dim: int | None = None
    max_position_embeddings: int = 4096
    sliding_window: int | None = None
    source: str = ""

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Model name must be non-empty")
        if self.num_parameters <= 0:
            raise ValueError(f"num_parameters must be positive, got {self.num_parameters}")
        if self.num_hidden_layers <= 0:
            raise ValueError(f"num_hidden_layers must be positive, got {self.num_hidden_layers}")
        if self.num_attention_heads <= 0:
            raise ValueError(
                f"num_attention_heads must be positive, got {self.num_attention_heads}"
            )
        if self.num_key_value_heads <= 0:
            raise ValueError(
                f"num_key_value_heads must be positive, got {self.num_key_value_heads}"
            )
        if self.num_key_value_heads > self.num_attention_heads:
            raise ValueError(
                "num_key_value_heads "
                f"({self.num_key_value_heads}) cannot exceed "
                f"num_attention_heads ({self.num_attention_heads})"
            )
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                "num_attention_heads "
                f"({self.num_attention_heads}) must be divisible by "
                f"num_key_value_heads ({self.num_key_value_heads})"
            )
        if self.hidden_size <= 0:
            raise ValueError(f"hidden_size must be positive, got {self.hidden_size}")
        if self.head_dim is None:
            if self.hidden_size % self.num_attention_heads != 0:
                raise ValueError(
                    f"hidden_size ({self.hidden_size}) is not divisible by "
                    f"num_attention_heads ({self.num_attention_heads}); provide head_dim explicitly"
                )
        elif self.head_dim <= 0:
            raise ValueError(f"head_dim must be positive, got {self.head_dim}")
        if self.max_position_embeddings <= 0:
            raise ValueError(
                f"max_position_embeddings must be positive, got {self.max_position_embeddings}"
            )
        if self.sliding_window is not None and self.sliding_window <= 0:
            raise ValueError(f"sliding_window must be positive, got {self.sliding_window}")

    @property
    def effective_head_dim(self) -> int:
        if self.head_dim is not None:
            return self.head_dim
        return self.hidden_size // self.num_attention_heads

    @property
    def attention_type(self) -> AttentionType:
        if self.num_key_value_heads == 1 and self.num_attention_heads > 1:
            return AttentionType.MQA
        if self.num_key_value_heads == self.num_attention_heads:
            return AttentionType.MHA
        return AttentionType.GQA

    @property
    def gqa_group_size(self) -> int:
        """Number of query heads sharing each KV head."""
        return self.num_attention_heads // self.num_key_value_heads
