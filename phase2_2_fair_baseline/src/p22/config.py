"""Phase 2.2 的固定配置。所有实验脚本只从这里取值。"""

from __future__ import annotations

import sys
from pathlib import Path

P22_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = P22_ROOT.parent

for _p in (
    REPO_ROOT / "src",
    REPO_ROOT / "phase2_cost_sensitive" / "src",
    REPO_ROOT / "phase2_1_stop_audit" / "src",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from p21.config import (  # noqa: E402
    BUDGET_GRID,
    HI_GRID,
    LO_GRID,
    MAX_STEPS,
    SEEDS,
    THR_GRID,
)
from scl90ml.config import ANALYSIS_READY  # noqa: E402

DATA_PATH = ANALYSIS_READY
OUTPUT_DIR = P22_ROOT / "outputs"
CACHE_DIR = OUTPUT_DIR / "_cache"
LEGACY_OUTPUT = REPO_ROOT / "phase2_1_stop_audit" / "outputs"

K_GRID = (5, 6, 8, 10, 12, 15, 20, 25, 30, 35, 40)
TARGETS = (0.90, 0.95)
SPEC_FLOOR = 0.80

N_FOLDS = 5
L1_CS = (0.05, 0.1, 0.3, 1.0)
GREEDY_INNER_VAL_FRAC = 0.20

METHODS = ("B1", "B2", "G", "F_auc", "F_l1", "F_greedy", "D0", "D")
