"""Module entry point for ``python -m inference_capacity_planner``."""

from __future__ import annotations

import sys

from inference_capacity_planner.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
