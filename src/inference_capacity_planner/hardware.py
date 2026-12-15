"""GPU hardware specifications with explicit binary (GiB) and decimal (GB) VRAM views."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from inference_capacity_planner.units import MemorySize


@dataclass(frozen=True, slots=True)
class GPUSpec:
    """Single-GPU hardware specification for inference capacity planning.

    Note on VRAM units:
        GPU DRAM/HBM modules are physically sized in binary powers of two (GiB),
        even when marketed as "GB" (e.g., an RTX 4090 "24 GB" exposes ~24,564 MiB
        ≈ 24 GiB, and an H100 "80 GB" exposes ~81,559 MiB ≈ 79.6 GiB in
        ``nvidia-smi``). Storing exact bytes via ``vram`` lets callers inspect
        both binary GiB and decimal GB explicitly.
    """

    name: str
    vram: MemorySize
    memory_bandwidth_gb_s: float | None = None
    memory_type: str = ""
    source: str = ""

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("GPU name must be non-empty")
        if self.vram.num_bytes <= 0:
            raise ValueError("GPU VRAM must be positive")
        if self.memory_bandwidth_gb_s is not None and self.memory_bandwidth_gb_s <= 0:
            raise ValueError(
                f"memory_bandwidth_gb_s must be positive, got {self.memory_bandwidth_gb_s}"
            )

    @classmethod
    def from_vram(
        cls,
        name: str,
        vram_amount: float,
        *,
        unit: Literal["gib", "gb"] = "gib",
        memory_bandwidth_gb_s: float | None = None,
        memory_type: str = "",
        source: str = "",
    ) -> GPUSpec:
        """Create a GPUSpec from a binary GiB or decimal GB VRAM figure."""
        if vram_amount <= 0:
            raise ValueError(f"vram_amount must be positive, got {vram_amount}")
        if unit == "gib":
            vram = MemorySize.from_gib(vram_amount)
        elif unit == "gb":
            vram = MemorySize.from_gb(vram_amount)
        else:
            raise ValueError(f"unit must be 'gib' or 'gb', got {unit!r}")
        return cls(
            name=name,
            vram=vram,
            memory_bandwidth_gb_s=memory_bandwidth_gb_s,
            memory_type=memory_type,
            source=source,
        )
