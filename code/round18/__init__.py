"""Ablations of the train-only calibrator with fixed round 17 inputs."""
import os
from pathlib import Path

CACHE = Path(os.environ.get("LP_ROOT", ".")) / "runs/round17"

OUT = CACHE.parent / "round18"
METHODS = ("ppr", "sum8", "fixed", "base", "margin", "flow", "counts",
           "no_flow", "no_margin", "matched", "full")
BANDS = ("low", "mid", "high", "zero")
