"""Unit tests for binary (GiB) and decimal (GB) memory conversions."""

from __future__ import annotations

import pytest

from inference_capacity_planner.units import (
    BYTES_PER_GB,
    BYTES_PER_GIB,
    MemorySize,
    gb_to_bytes,
    gib_to_bytes,
)


def test_gib_and_gb_distinction() -> None:
    one_gib = MemorySize.from_gib(1.0)
    assert one_gib.num_bytes == BYTES_PER_GIB == 1_073_741_824
    assert one_gib.gib == pytest.approx(1.0)
    assert one_gib.gb == pytest.approx(1.073741824)

    one_gb = MemorySize.from_gb(1.0)
    assert one_gb.num_bytes == BYTES_PER_GB == 1_000_000_000
    assert one_gb.gb == pytest.approx(1.0)
    assert one_gb.gib == pytest.approx(0.9313225746)


def test_memory_size_arithmetic_and_formatting() -> None:
    a = MemorySize.from_gib(16.0)
    b = MemorySize.from_gib(8.0)
    assert (a + b).gib == pytest.approx(24.0)
    assert (a - b).gib == pytest.approx(8.0)
    assert a.format_both(decimals=2) == "16.00 GiB (17.18 GB)"


def test_negative_values_rejected() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        gib_to_bytes(-1.0)
    with pytest.raises(ValueError, match="non-negative"):
        gb_to_bytes(-0.5)
    with pytest.raises(ValueError, match="cannot be negative"):
        MemorySize(-1)
    with pytest.raises(ValueError, match="negative byte count"):
        _ = MemorySize.from_gib(1.0) - MemorySize.from_gib(2.0)
