"""EXP-02 常量：路径、冻结口径引用、预算、预声明门槛、命名常量。

设计原则
--------
1. **只引用，不重定义**：C1/C2/C3 阈值、G0..G7 分组、因子题目映射全部来自
   `exp01.config` / `p3c.config`（已在 EXP-01 与 Phase 3 冻结并经测试对拍）。
   本文件只做"引用 + 命名"，不改数值。
2. **预声明先于结果**：所有门槛（样本量、δ、特异度约束、召回目标）写在这里，
   实验脚本不得在看完结果后修改。任何偏离必须写进 `outputs/<子实验>/deviations.md`。
3. **隐私**：逐人轨迹只允许落在 `outputs/_traces/` 与 `private/`，并在
   `exp02_hidden_stratification/.gitignore` 中排除。`assert_private_path()` 是硬闸。

环境变量
--------
`SCL90_ANALYSIS_READY` 覆盖原始数据路径（同 exp01）。
`EXP02_FLIP_DISTANCE_CSV` 覆盖 flip_distance 产物路径（见 `data.flip_distance_status`）。

PYTHONPATH 需要同时包含：
    exp01_intrinsic/src
    exp02_hidden_stratification/src
"""

from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------
# 路径
# --------------------------------------------------------------------------
PACKAGE_ROOT = Path(__file__).resolve().parents[2]        # exp02_hidden_stratification/
REPO_ROOT = PACKAGE_ROOT.parent                           # scl90-dynamic-selection/

EXP01_PACKAGE = REPO_ROOT / "exp01_intrinsic"
EXP01_SRC = EXP01_PACKAGE / "src"                         # exp01 共享模块（Lead 维护）
EXP01_REVISION_DIR = REPO_ROOT / "exp01_revision"         # EXP-01-R（Lead/r-* 产出）
EXP01_REVISION_SRC = EXP01_REVISION_DIR / "src"

OUTPUT_DIR = PACKAGE_ROOT / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"
CACHE_DIR = OUTPUT_DIR / "cache"
TRACE_DIR = OUTPUT_DIR / "_traces"                        # 逐人轨迹，不入库
PRIVATE_DIR = PACKAGE_ROOT / "private"                    # 其他逐人产物，不入库

SUB_NAMES = ("a", "b", "c", "d", "e", "x")
SUB_DIRS = {k: OUTPUT_DIR / k for k in SUB_NAMES}
SUB_FIG_DIRS = {k: FIG_DIR / k for k in SUB_NAMES}

# --------------------------------------------------------------------------
# 冻结口径（值来自 exp01 / p3c，这里只做可读别名）
# --------------------------------------------------------------------------
N_ITEMS = 90
N_VALUES = 5                       # 0..4 编码
ITEM_COL = "S{}"
EXPECTED_ROWS = 14371              # 仅作断言冗余；权威校验在 exp01.data
ITEM_MIN, ITEM_MAX = 0, 4

C1_TOTAL_THRESHOLD = 70            # total >= 70
C2_PST_THRESHOLD = 43              # pst > 43（严格大于）
C3_FACTOR_THRESHOLD = 1.0          # max_factor_mean >= 1.0

GROUP_NAMES = tuple(f"G{i}" for i in range(8))
POSITIVE_GROUPS = tuple(f"G{i}" for i in range(1, 8))
GROUP_LABELS_ZH = {
    "G0": "三项均不满足（总体阴性）",
    "G1": "仅 C1 总分",
    "G2": "仅 C2 阳性题数",
    "G3": "仅 C3 因子均分",
    "G4": "C1+C2（无 C3）",
    "G5": "C1+C3（无 C2）",
    "G6": "C2+C3（无 C1）",
    "G7": "C1+C2+C3",
}

# 冻结划分（`p3c.data.frozen_split`，按 pattern_hash 分组）
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)
SPLIT_SEED = 20261021
SEEDS = (20261021, 20261022, 20261023, 20261024)   # 第 0 个为历史主划分
SPLIT_NAMES = ("train", "val", "test")

# 开发/评价分离（规范 2.6）：calib 从 **train 内部**按 pattern_hash 再切，
# 只用于选超参与阈值；val 只用于报告；test 只在 Lead 汇总时读一次。
CALIB_FRACTION_OF_TRAIN = 0.30
CALIB_SEED = 20261022
DEV_SPLIT = "train"                # 方法开发
CALIB_SPLIT = "calib"              # 训练内子分区
REPORT_SPLIT = "val"               # 唯一允许的正式报告分区
FINAL_SPLIT = "test"               # 仅 Lead 一次性汇总

# --------------------------------------------------------------------------
# 预算
# --------------------------------------------------------------------------
BUDGETS_K = (5, 10, 15, 20, 30, 40)    # EXP-02A/02D 固定题量（不得只挑有利题量）
BUDGETS_L = (1, 3, 5, 10)              # EXP-02C 判阴后追加复核题量
BUDGET_MAX = max(BUDGETS_K)            # 40（固定题序最多需要这么长）
FULL_LENGTH = N_ITEMS                  # 90
SMALL_MED_LARGE = ((5, 10), (15, 20), (30, 40))   # EXP-02D 小/中/大预算

# --------------------------------------------------------------------------
# 预声明门槛（写在分析之前；改门槛 = 不可接受的偏离）
# --------------------------------------------------------------------------
MIN_N_INFER = 300          # n>=300 才做推断
MIN_N_EXPLORE = 80         # 80<=n<300 只做探索并标注
MIN_N_COUNT_ONLY = 80      # n<80 只报计数

ALPHA = 0.05
FDR_Q = 0.05
BOOTSTRAP_REPS = 1000      # 聚类 bootstrap 次数（按 pattern_hash）
BOOTSTRAP_SEED = 20261124

# 主要亚组（规范 2.7）：G3/G5/G6/G7 为主，G2 仅探索性
PRIMARY_GROUPS = ("G3", "G5", "G6", "G7")
EXPLORATORY_GROUPS = ("G2",)

# hard_positive（规范 0.6）：G3/G5/G6/G7 内按**预声明规则**定义的困难子群。
HARD_POSITIVE_GROUPS = ("G3", "G5", "G6", "G7")
# 近边界层：hard_positive 中 **flip_distance** 最低 25% 分位的子群（分位阈值由数据算出，
# 见 data.build_strata(ds).attrs["hard_fd_threshold"]）。
# 注意：不用 min_satisfied_margin / dist_to_boundary —— R6 已证明二者不能代表整体翻转
# 距离（压线阳性里 7.2% 的 flip_distance 仍 >20）。margin 只作描述性列。
HARD_BOUNDARY_QUANTILE = 0.25

# 性能约束（EXP-02E 主要工作点；必须在看评价结果前确定）
SPEC_CONSTRAINTS = (0.90, 0.95)
RECALL_TARGETS = (0.95, 0.97, 0.98, 0.99)
SPEC_MATCH_TOL = 0.01      # "同特异度"比较的预声明容差（±1 个百分点）

# 实际意义门槛 δ（规范 0.4 第 8 条）：主张"无收益"时必须能排除的量级
DELTA_MIN_RECALL = 0.02    # 2 个百分点召回
DELTA_MIN_SPEC = 0.02
DELTA_MIN_ITEMS = 1.0      # 1 道题

# 校准指标
ECE_BINS = 10

# --------------------------------------------------------------------------
# 命名常量（规范 0.6 强制；禁止出现 greedy / Greedy 之类简称）
# --------------------------------------------------------------------------
ORIGINAL_ORDER = "original_order"
RANDOM = "random"
FIXED_HIGH_VALUE = "fixed_high_value"
STATIC_GREEDY = "static_greedy"
DYNAMIC_GREEDY = "dynamic_greedy"
HISTORICAL_RL = "historical_rl"
RULE_AWARE_REF = "rule_aware_ref"

POLICY_NAMES = (
    ORIGINAL_ORDER,
    RANDOM,
    FIXED_HIGH_VALUE,
    STATIC_GREEDY,
    DYNAMIC_GREEDY,
    HISTORICAL_RL,
    RULE_AWARE_REF,
)
FIXED_POLICIES = (ORIGINAL_ORDER, RANDOM, FIXED_HIGH_VALUE, STATIC_GREEDY, RULE_AWARE_REF)
DYNAMIC_POLICIES = (DYNAMIC_GREEDY,)

# 纯数据驱动 vs 规则知情（规范 0.6：两条路线分开报告）
PURE_DATA_DRIVEN_POLICIES = (
    ORIGINAL_ORDER, RANDOM, FIXED_HIGH_VALUE, STATIC_GREEDY, DYNAMIC_GREEDY, HISTORICAL_RL,
)
RULE_INFORMED_POLICIES = (RULE_AWARE_REF,)

POLICY_LABELS_ZH = {
    ORIGINAL_ORDER: "量表原始题序 S1→S90",
    RANDOM: "每受测者独立随机题序",
    FIXED_HIGH_VALUE: "训练集单题 AUC 降序固定题序（train-only）",
    STATIC_GREEDY: "训练集一次性生成的固定贪心题序（train-only）",
    DYNAMIC_GREEDY: "按当前已答信息实时选下一题（单步期望分类收益）",
    HISTORICAL_RL: "仓库历史 Q-learning/DQN（须先核查可复现性）",
    RULE_AWARE_REF: "规则参照题序（按因子映射轮转，单独报告）",
}

# 复核策略（EXP-02C，规范 2.9）
REVIEW_IMMEDIATE_STOP = "immediate_stop"
REVIEW_CONTINUE_ORIGINAL = "continue_original"
REVIEW_RANDOM = "random_review"
REVIEW_FIXED = "fixed_review"
REVIEW_STANDARD_GREEDY = "standard_greedy_review"
REVIEW_RISK_AWARE = "risk_aware_review"
REVIEW_SELECTIVE = "selective_review"
REVIEW_RULE_AWARE = "rule_aware_review"
REVIEW_STRATEGIES = (
    REVIEW_IMMEDIATE_STOP,
    REVIEW_CONTINUE_ORIGINAL,
    REVIEW_RANDOM,
    REVIEW_FIXED,
    REVIEW_STANDARD_GREEDY,
    REVIEW_RISK_AWARE,
    REVIEW_SELECTIVE,
    REVIEW_RULE_AWARE,
)

# 状态标记
NOT_COMPARABLE = "not_comparable"
OK = "ok"
DEGRADED = "degraded"

# --------------------------------------------------------------------------
# 目录与隐私
# --------------------------------------------------------------------------
def ensure_dirs() -> None:
    """创建输出目录（含不入库的 _traces / cache / private）。"""
    for path in (
        OUTPUT_DIR, FIG_DIR, CACHE_DIR, TRACE_DIR, PRIVATE_DIR,
        *SUB_DIRS.values(), *SUB_FIG_DIRS.values(),
    ):
        path.mkdir(parents=True, exist_ok=True)


def is_private_path(path) -> bool:
    """路径是否位于不入库区域（_traces / private / cache）。"""
    p = Path(path).resolve()
    for root in (TRACE_DIR, PRIVATE_DIR, CACHE_DIR):
        try:
            p.relative_to(root.resolve())
            return True
        except ValueError:
            continue
    return "_traces" in p.parts or "private" in p.parts


def assert_private_path(path) -> Path:
    """硬闸：逐人级产物只允许写进不入库区域。

    任何含 record_id / pattern_hash / 90 题原始作答的文件都必须过这一关。
    违反直接抛错，不允许"先写再 gitignore"。
    """
    p = Path(path)
    if not is_private_path(p):
        raise PermissionError(
            f"逐人级产物只允许写入 {TRACE_DIR} 或 {PRIVATE_DIR}，拒绝写入：{p}"
        )
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def sub_dir(name: str) -> Path:
    if name not in SUB_DIRS:
        raise KeyError(f"unknown sub dir: {name}")
    return SUB_DIRS[name]


def trace_path(run: str, tag: str | None = None) -> Path:
    """逐人轨迹的默认落盘路径（自动保证在 _traces 下）。"""
    out = TRACE_DIR / run
    out.mkdir(parents=True, exist_ok=True)
    name = f"{tag}.jsonl" if tag else "trace.jsonl"
    return assert_private_path(out / name)


def pythonpath_hint() -> str:
    return (
        "PowerShell:\n"
        f'  $env:PYTHONPATH = "{EXP01_SRC};{PACKAGE_ROOT / "src"}"\n'
        '  $env:PYTHONIOENCODING = "utf-8"\n'
    )
