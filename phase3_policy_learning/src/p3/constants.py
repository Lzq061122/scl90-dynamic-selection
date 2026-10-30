"""Phase 3 受约束回放环境的冻结常量。

阈值与因子映射直接取自 `scl90ml.config`，保证与历史 R0 口径只有一处事实源；
本模块不复制这些数字，只集中 Phase 3 的动作、预算与编码约定。
"""

from __future__ import annotations

from scl90ml.config import (
    C1_TOTAL_THRESHOLD as TOTAL_THRESHOLD,
    C2_PST_THRESHOLD as PST_THRESHOLD,
    C3_FACTOR_THRESHOLD as FACTOR_THRESHOLD,
    FACTOR_ITEMS,
    ITEM_COLS,
    MAIN_FACTORS,
    N_ITEMS,
)

MIN_ANSWER = 0
MAX_ANSWER = 4
N_VALUES = 5
UNANSWERED = -1

ACTION_ASK = "ASK"
ACTION_STOP_POS = "STOP_POS"
ACTION_STOP_NEG = "STOP_NEG"
ACTIONS = (ACTION_ASK, ACTION_STOP_POS, ACTION_STOP_NEG)

DEFAULT_BUDGET = 40
ASK_COST = 1.0

# 早停网格（C 协议 §3），等号进入对应停止分支。
STOP_HI_GRID = (0.65, 0.75, 0.85, 0.95)
STOP_LO_GRID = (0.02, 0.05, 0.08, 0.10)
STOP_THR_GRID = (0.30, 0.40, 0.50, 0.60, 0.70)
STOP_MIN_ITEMS = 0
# 研究工作点（C 协议）：主分析 召回 .95 / 特异 .80，次分析 .90 / .80。
# .80/.80 仅为开发可行性诊断，不进入主要结论，也不得追称预注册。
STOP_MIN_RECALL = 0.95
STOP_MIN_SPECIFICITY = 0.80
STOP_MIN_RECALL_SECONDARY = 0.90
WORKPOINTS = {
    "primary": (STOP_MIN_RECALL, STOP_MIN_SPECIFICITY),
    "secondary": (STOP_MIN_RECALL_SECONDARY, STOP_MIN_SPECIFICITY),
    "dev": (0.80, 0.80),
}
DEFAULT_WORKPOINT = "primary"

REASON_ASK = 0
REASON_BUDGET = 1
REASON_EARLY_POSITIVE = 2
REASON_EARLY_NEGATIVE = 3
REASON_POLICY_STOP = 4

SPLIT_SEED = 20261030
TRAIN_SEED = 20261101

SMOKE_MAX_SUBJECTS = 512
SMOKE_MAX_EPISODES = 5000
SMOKE_MAX_ASKS = 200_000
# 预计算揭示（前缀行 × 题数）的独立上限，与 ASK 额度分开计。
# 审查给定的 512 行规模下最重组合约 163,840，此处留 36,160 余量。
SMOKE_MAX_PREDICTIONS = 200_000
SMOKE_WALL_SECONDS = 7200.0

# 强固定题序里 Greedy 先生成的题数，其余候选按 fit 分区的 AUC 序补齐。
STRONG_ORDER_GREEDY_STEPS = 40

# 主比较只有这五条；其余十条例入辅助诊断，不参与“最强固定基线”选择。
PRIMARY_METHODS = ("fixed_auc", "fixed_l1", "fixed_greedy", "eig", "dynamic_greedy")
AUXILIARY_METHODS = (
    "fixed_asc",
    "fixed_balanced",
    "fixed_desc",
    "fixedK_10",
    "fixedK_20",
    "fixedK_30",
    "fixedK_40",
    "all_positive",
    "all_negative",
    "all_ask_r0",
)

__all__ = [
    "ACTION_ASK",
    "ACTION_STOP_POS",
    "ACTION_STOP_NEG",
    "ACTIONS",
    "ASK_COST",
    "DEFAULT_BUDGET",
    "FACTOR_ITEMS",
    "FACTOR_THRESHOLD",
    "ITEM_COLS",
    "MAIN_FACTORS",
    "MAX_ANSWER",
    "AUXILIARY_METHODS",
    "MIN_ANSWER",
    "N_ITEMS",
    "N_VALUES",
    "PRIMARY_METHODS",
    "PST_THRESHOLD",
    "REASON_ASK",
    "REASON_BUDGET",
    "REASON_EARLY_NEGATIVE",
    "REASON_EARLY_POSITIVE",
    "REASON_POLICY_STOP",
    "SMOKE_MAX_ASKS",
    "SMOKE_MAX_EPISODES",
    "SMOKE_MAX_PREDICTIONS",
    "SMOKE_MAX_SUBJECTS",
    "SMOKE_WALL_SECONDS",
    "SPLIT_SEED",
    "STOP_HI_GRID",
    "STOP_LO_GRID",
    "STOP_MIN_ITEMS",
    "STOP_MIN_RECALL",
    "STOP_MIN_RECALL_SECONDARY",
    "STOP_MIN_SPECIFICITY",
    "STOP_THR_GRID",
    "STRONG_ORDER_GREEDY_STEPS",
    "TOTAL_THRESHOLD",
    "TRAIN_SEED",
    "UNANSWERED",
    "WORKPOINTS",
]
