"""Phase 3-C（C0/C1）常量与路径。

所有阈值、网格与随机种子集中在此，便于复现与审计。原始数据只读；
本包不改动 Phase 1/2 的任何文件。

冻结口径来源
------------
R0 标签：`scl90ml.config` / `scl90ml.data.compute_r0_labels`（Phase 1 冻结，
被 Phase 2 / 2.1 / 2.2 复用）。
数据划分：`scl90ml.splits.stratified_group_split`（按完整答卷模式分组，
70/15/15，主种子 20261021）。
"""

from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------
# 路径
# --------------------------------------------------------------------------
PACKAGE_ROOT = Path(__file__).resolve().parents[2]          # phase3_positive_heterogeneity/
REPO_ROOT = PACKAGE_ROOT.parent                             # scl90-dynamic-selection/
OUTPUT_DIR = PACKAGE_ROOT / "outputs"
CACHE_DIR = OUTPUT_DIR / "cache"
FIG_DIR = OUTPUT_DIR / "figures"

# 原始数据只读；与 data_audit.md 记录的 SHA256 前 8 位对应
RAW_DATA = Path(
    r"E:\lzq的文件\大学\03_竞赛与项目\心理组\个人研究\scl90\scl90-research"
    r"\Data_collegestudent.csv"
)
ANALYSIS_READY = Path(
    r"E:\lzq的文件\大学\03_竞赛与项目\心理组\个人研究\scl90\phase1_audit\outputs"
    r"\analysis_ready.csv"
)
ANALYSIS_READY_SHA256 = "0889d014bc969eb8030ff4c30fa3088c304d402c7e8426a20db9f89929ea1f0c"
RAW_DATA_SHA256 = "73a5aaa00cbc02f242228369508754f9d1277f590ce3c3cb108487f9ea17179a"
EXPECTED_ROWS = 14371

# 历史产物（只读，用于 C0-3 复核，不得覆盖）
HIST_ERROR_FILE = REPO_ROOT / "phase2_cost_sensitive" / "outputs" / "errors_phase2.csv"
HIST_ERROR_SUMMARY = REPO_ROOT / "phase2_cost_sensitive" / "outputs" / "error_summary.json"
HIST_TRAJ_CACHE = REPO_ROOT / "phase2_cost_sensitive" / "outputs" / "traj_cache_20261021.npz"
HIST_TRAIN_META = REPO_ROOT / "phase2_cost_sensitive" / "outputs" / "train_meta.json"
HIST_SPLIT_MANIFEST = REPO_ROOT / "outputs" / "split_manifest.json"
HIST_SPLIT_SUMMARY = REPO_ROOT / "outputs" / "split_summary.csv"
HIST_P2_REPORT = REPO_ROOT / "phase2_cost_sensitive" / "PHASE2_RESEARCH_REPORT.md"
HIST_P21_REPORT = REPO_ROOT / "phase2_1_stop_audit" / "PHASE2_1_RESEARCH_REPORT.md"

# --------------------------------------------------------------------------
# 题目结构与冻结的 R0 口径（与 scl90ml.config 逐字一致，见 tests）
# --------------------------------------------------------------------------
N_ITEMS = 90
N_VALUES = 5  # 0..4
ITEM_COL = "S{}"
MIN_ANSWER = 0
MAX_ANSWER = 4

C1_TOTAL_THRESHOLD = 70        # 0–4 编码总分 >= 70（等价 1–5 编码 >= 160）
C2_PST_THRESHOLD = 43          # 阳性题数 > 43
C3_FACTOR_THRESHOLD = 1.0      # 任一主要因子 0–4 均分 >= 1

MAIN_FACTORS = [
    "somatisation",
    "obsessive",
    "relationship",
    "depression",
    "anxiety",
    "Hostility",
    "Terrorism",
    "paranoia",
    "Psychotic",
]

FACTOR_ITEMS: dict[str, list[int]] = {
    "somatisation": [1, 4, 12, 27, 40, 42, 48, 49, 52, 53, 56, 58],
    "obsessive": [3, 9, 10, 28, 38, 45, 46, 51, 55, 65],
    "relationship": [6, 21, 34, 36, 37, 41, 61, 69, 73],
    "depression": [5, 14, 15, 20, 22, 26, 29, 30, 31, 32, 54, 71, 79],
    "anxiety": [2, 17, 23, 33, 39, 57, 72, 78, 80, 86],
    "Hostility": [11, 24, 63, 67, 74, 81],
    "Terrorism": [13, 25, 47, 50, 70, 75, 82],
    "paranoia": [8, 18, 43, 68, 76, 83],
    "Psychotic": [7, 16, 35, 62, 77, 84, 85, 87, 88, 90],
}
FACTOR_SIZE = {name: len(items) for name, items in FACTOR_ITEMS.items()}
OTHER_ITEMS = [19, 44, 59, 60, 64, 66, 89]
ITEM_FACTOR_INDEX = {
    item: idx for idx, name in enumerate(MAIN_FACTORS) for item in FACTOR_ITEMS[name]
}
ITEM_TO_FACTOR = {item: name for name, items in FACTOR_ITEMS.items() for item in items}

# --------------------------------------------------------------------------
# 数据划分（沿用冻结实现与主种子）
# --------------------------------------------------------------------------
SPLIT_SEED = 20261021
SEEDS = (20261021, 20261022, 20261023, 20261024)   # 第 0 个为历史主划分
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
TEST_FRAC = 0.15
# 必须与历史实现逐字一致（0.70, 0.15, 0.15）；用 1-0.7-0.15 会引入
# 0.15000000000000002 的浮点差异，足以翻转 argmax 的并列判定。
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)

# --------------------------------------------------------------------------
# 阳性规则亚组：位编码 (c1, c2, c3) -> G0..G7
# --------------------------------------------------------------------------
GROUP_NAMES = tuple(f"G{i}" for i in range(8))
# 任务书表 1 的互斥分组：G1=仅C1, G2=仅C2, G3=仅C3, G4=C1C2, G5=C1C3, G6=C2C3, G7=三项
# 索引是二进制位值 4*c1+2*c2+c3，值是 G 编号
GROUP_BIT_TO_CODE = (0, 3, 2, 6, 1, 5, 4, 7)
GROUP_CODE_TO_BITS = {
    0: (0, 0, 0),
    1: (1, 0, 0),
    2: (0, 1, 0),
    3: (0, 0, 1),
    4: (1, 1, 0),
    5: (1, 0, 1),
    6: (0, 1, 1),
    7: (1, 1, 1),
}
GROUP_LABELS = {
    "G0": "三项均不满足（总体阴性）",
    "G1": "仅 C1 总分",
    "G2": "仅 C2 阳性题数",
    "G3": "仅 C3 因子均分",
    "G4": "C1+C2（无 C3）",
    "G5": "C1+C3（无 C2）",
    "G6": "C2+C3（无 C1）",
    "G7": "C1+C2+C3",
}
AGG_GROUPS = {
    "S1": ("G1", "G2", "G3"),
    "S2": ("G4", "G5", "G6"),
    "S3": ("G7",),
}

# --------------------------------------------------------------------------
# 模型与训练
# --------------------------------------------------------------------------
# Phase 2 主模型（部分答卷 HGB）的冻结超参，用于与历史结果配对比较
PR_MODEL_PARAMS = dict(
    max_iter=300,
    learning_rate=0.06,
    max_leaf_nodes=31,
    min_samples_leaf=40,
    l2_regularization=1.0,
    max_bins=64,
)
N_MASK_DRAWS = 3
MASK_LEVELS = (0, 3, 6, 10, 15, 20, 30, 45, 60, 75, 90)

MODEL_NAMES = ("hgb", "logit", "et")

# --------------------------------------------------------------------------
# 选题与停止
# --------------------------------------------------------------------------
CANDIDATE_POOL = 25           # EIG 每步比较的候选池（与 Phase 2 一致）
EIG_TOP_K_ASSOC = 3           # 条件分布近似用的已答题数

BUDGETS = (5, 10, 20, 40)
BUDGET_FULL = 90

RECALL_TARGET = 0.90          # 主要召回目标（历史主口径）
SPEC_FLOOR = 0.80             # 联合达标的特异下限（历史冻结）
RECALL_TARGET_SENS = (0.95,)

HI_GRID = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.98)
LO_GRID = (0.02, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50)
THR_GRID = (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80)
MIN_ITEMS_GRID = (0, 1, 2, 3, 4, 5, 6, 8, 10)

# 策略族
STRATEGIES = ("natural", "l1_order", "greedy_order", "eig_dynamic", "random_order")
STRATEGY_LABELS = {
    "natural": "固定自然题序 1..90",
    "l1_order": "固定 L1 系数题序（Phase 2 冻结）",
    "greedy_order": "固定 Greedy 前向题序（train-only）",
    "eig_dynamic": "EIG 动态选题（Phase 2 同构两两近似）",
    "random_order": "随机题序（信息不可知对照）",
    "oracle_diag": "Oracle 诊断上界（读取完整答卷，仅诊断）",
}

# --------------------------------------------------------------------------
# 统计与判定
# --------------------------------------------------------------------------
BOOTSTRAP_REPS = 2000
BOOTSTRAP_SEED = 20261101
ALPHA = 0.05

# C1-1 阈值距离归一化：用全部 14,371 份答卷的标准差做尺度
MARGIN_SCALE_MODE = "sd"      # "sd" | "iqr"

# 预先声明的分析口径（写入 EXPERIMENT_SPEC.md，测试结果不得修改）
PRIMARY_SEED = SEEDS[0]
PRIMARY_STRATEGY = "eig_dynamic"
PRIMARY_BUDGET = 10

DETERMINISM_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "PYTHONHASHSEED": "0",
}


def ensure_dirs() -> None:
    for path in (OUTPUT_DIR, CACHE_DIR, FIG_DIR):
        path.mkdir(parents=True, exist_ok=True)


def apply_determinism_env() -> None:
    for key, value in DETERMINISM_ENV.items():
        os.environ.setdefault(key, value)
