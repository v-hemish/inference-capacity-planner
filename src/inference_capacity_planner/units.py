"""Explicit binary (GiB/MiB) vs decimal (GB/MB) memory unit utilities.

GPU datasheets and marketing labels commonly report VRAM in decimal gigabytes
(GB, 10^9 bytes) or binary gibibytes (GiB, 2^30 bytes) interchangeably, while
CUDA allocators and Linux memory tools report binary GiB/MiB. This module keeps
exact byte quantities internally and exposes both binary and decimal views so
capacity estimates never silently conflate the two conventions.
"""

from __future__ import annotations

from dataclasses import dataclass

BYTES_PER_KB: int = 1_000
BYTES_PER_MB: int = 1_000**2
BYTES_PER_GB: int = 1_000**3

BYTES_PER_KIB: int = 1_024
BYTES_PER_MIB: int = 1_024**2
BYTES_PER_GIB: int = 1_024**3


def gib_to_bytes(gib: float) -> int:
    """Convert binary gibibytes (2^30 bytes) to an integer byte count."""
    if gib < 0:
        raise ValueError(f"Memory size in GiB must be non-negative, got {gib}")
    return round(gib * BYTES_PER_GIB)


def gb_to_bytes(gb: float) -> int:
    """Convert decimal gigabytes (10^9 bytes) to an integer byte count."""
    if gb < 0:
        raise ValueError(f"Memory size in GB must be non-negative, got {gb}")
    return round(gb * BYTES_PER_GB)


@dataclass(frozen=True, slots=True)
class MemorySize:
    """Immutable memory size stored in exact bytes with GiB and GB views."""

    num_bytes: int

    def __post_init__(self) -> None:
        if self.num_bytes < 0:
            raise ValueError(f"MemorySize cannot be negative, got {self.num_bytes} bytes")

    @classmethod
    def from_gib(cls, gib: float) -> MemorySize:
        return cls(num_bytes=gib_to_bytes(gib))

    @classmethod
    def from_gb(cls, gb: float) -> MemorySize:
        return cls(num_bytes=gb_to_bytes(gb))

    @property
    def mib(self) -> float:
        return self.num_bytes / BYTES_PER_MIB

    @property
    def mb(self) -> float:
        return self.num_bytes / BYTES_PER_MB

    @property
    def gib(self) -> float:
        return self.num_bytes / BYTES_PER_GIB

    @property
    def gb(self) -> float:
        return self.num_bytes / BYTES_PER_GB

    def __add__(self, other: MemorySize) -> MemorySize:
        if not isinstance(other, MemorySize):
            return NotImplemented
        return MemorySize(self.num_bytes + other.num_bytes)

    def __sub__(self, other: MemorySize) -> MemorySize:
        if not isinstance(other, MemorySize):
            return NotImplemented
        if self.num_bytes < other.num_bytes:
            raise ValueError("MemorySize subtraction would produce a negative byte count")
        return MemorySize(self.num_bytes - other.num_bytes)

    def format_both(self, decimals: int = 2) -> str:
        """Render both binary GiB and decimal GB for unambiguous reporting."""
        return f"{self.gib:.{decimals}f} GiB ({self.gb:.{decimals}f} GB)"
