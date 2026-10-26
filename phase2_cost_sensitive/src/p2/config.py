"""Phase 2 常量与路径。所有阈值、网格、种子都在这里集中，便于复现。"""

from __future__ import annotations

import os
import sys
from pathlib import Path

PHASE2_ROOT = Path(__file__).resolve().parents[2]
PHASE1_ROOT = PHASE2_ROOT.parent
PHASE1_SRC = PHASE1_ROOT / "src"

if str(PHASE1_SRC) not in sys.path:
    sys.path.insert(0, str(PHASE1_SRC))

ANALYSIS_READY = Path(
    os.environ.get(
        "SCL90_ANALYSIS_READY",
        PHASE1_ROOT.parent / "phase1_audit" / "outputs" / "analysis_ready.csv",
    )
)

OUTPUT_DIR = PHASE2_ROOT / "outputs"
MODEL_DIR = PHASE2_ROOT / "model"
FIG_DIR = OUTPUT_DIR / "figures"

N_ITEMS = 90
N_VALUES = 5
SEED = 20261021
SEEDS = [SEED + i for i in range(10)]

# 训练时随机遮蔽的“已答题量”，覆盖早期少量作答到接近完整答卷
MASK_LEVELS = (0, 3, 6, 10, 15, 20, 30, 45, 60, 75, 90)
N_MASK_DRAWS = 3

# 候选题筛选：每步只在互信息最高的若干题里比较，控制计算量
CANDIDATE_POOL = 25

RECALL_TARGETS = (0.90, 0.95, 0.98)
SPEC_FLOOR = 0.80
BUDGET_GRID = (6, 8, 10, 12, 15, 20)
K_GRID = (5, 8, 10, 15, 20, 30)
HI_GRID = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.98)
LO_GRID = (0.02, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50)

# Phase 1 训练出的树在同一新划分上重训时使用的配置
PHASE1_TREE = {"max_depth": 10, "min_samples_leaf": 10, "class_weight": "balanced"}


def ensure_dirs() -> None:
    for path in (OUTPUT_DIR, MODEL_DIR, FIG_DIR):
        path.mkdir(parents=True, exist_ok=True)
