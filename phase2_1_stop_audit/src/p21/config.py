"""Phase 2.1 常量与路径；数据定位与 Phase 2 共用同一套逻辑。"""

from __future__ import annotations

import sys
from pathlib import Path

PHASE21_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = PHASE21_ROOT.parent
PHASE2_ROOT = REPO_ROOT / "phase2_cost_sensitive"
PHASE1_ROOT = REPO_ROOT

for _p in (str(PHASE2_ROOT / "src"), str(PHASE1_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scl90ml.config import ANALYSIS_READY, N_ITEMS  # noqa: E402

OUTPUT_DIR = PHASE21_ROOT / "outputs"
MODEL_DIR = PHASE21_ROOT / "model"
PHASE2_OUTPUT = PHASE2_ROOT / "outputs"

N_VALUES = 5
SEED = 20261021
SEEDS = [SEED] + list(range(1, 10))

# 与 Phase 2 保持一致的停止参数网格，便于逐配置对拍
HI_GRID = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.98)
LO_GRID = (0.02, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50)
THR_GRID = (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70)
BUDGET_GRID = (5, 6, 8, 10, 12, 15, 20, 30, 40)
RECALL_TARGETS = (0.90, 0.95, 0.98)
SPEC_FLOOR = 0.80
MAX_STEPS = 40

STOP_MODES = ("S0", "S1", "S2", "S3")


def ensure_dirs() -> None:
    for path in (OUTPUT_DIR, MODEL_DIR):
        path.mkdir(parents=True, exist_ok=True)
