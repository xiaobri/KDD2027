"""Round 19. External temporal baselines on the exact round 17 panels."""
import os
from pathlib import Path

OUT = Path(os.environ.get("LP_ROOT", ".")) / "runs/round19"
PREVIOUS = OUT.parent / "round17"
SOURCES = {"CRAFT": "81590a78dddf1f0f589bc710fec2effd83f6cd5a",
           "DyGLib": "3aacc36b94b8d2d8293d70a74fdf6d39089b4163"}
