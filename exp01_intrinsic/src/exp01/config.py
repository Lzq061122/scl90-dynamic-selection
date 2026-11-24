"""EXP-01 常量、路径与冻结口径引用。

设计原则
--------
1. 原始数据只读：仅调用 `p3c.data.load_dataset`，不写回任何原始/历史文件。
2. 标签口径不重定义：C1/C2/C3 与 G0..G7 直接复用 `p3c.data` 的冻结实现
   （与 `scl90ml.data.compute_r0_labels` 逐位一致，已被上一轮测试对拍）。
3. 划分不重新随机：复用 `p3c.data.frozen_split`（种子 20261021），并允许
   SEEDS 中的其余种子作为"重复划分稳定性"检验，最终测试集只做一次性确认。
"""

from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------
# 路径
# --------------------------------------------------------------------------
PACKAGE_ROOT = Path(__file__).resolve().parents[2]        # exp01_intrinsic/
REPO_ROOT = PACKAGE_ROOT.parent                           # scl90-dynamic-selection/
P3C_SRC = REPO_ROOT / "phase3_positive_heterogeneity" / "src"

OUTPUT_DIR = PACKAGE_ROOT / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"
CACHE_DIR = OUTPUT_DIR / "cache"

# 每个成员写自己的子目录，避免互相覆盖
SUB_DIRS = {k: OUTPUT_DIR / k for k in ("a", "b", "c", "d", "e", "x")}
SUB_FIG_DIRS = {k: FIG_DIR / k for k in ("a", "b", "c", "d", "e", "x")}

# 原始数据不入库。默认指向本机开发时的路径，可用环境变量覆盖：
#   PowerShell: $env:SCL90_ANALYSIS_READY="D:\path\to\analysis_ready.csv"
_DEFAULT_ANALYSIS_READY = (
    r"E:\lzq的文件\大学\03_竞赛与项目\心理组\个人研究\scl90\phase1_audit\outputs"
    r"\analysis_ready.csv"
)
ANALYSIS_READY = Path(os.environ.get("SCL90_ANALYSIS_READY", _DEFAULT_ANALYSIS_READY))
ANALYSIS_READY_SHA256 = "0889d014bc969eb8030ff4c30fa3088c304d402c7e8426a20db9f89929ea1f0c"
_DEFAULT_RAW = (
    r"E:\lzq的文件\大学\03_竞赛与项目\心理组\个人研究\scl90\scl90-research"
    r"\Data_collegestudent.csv"
)
RAW_DATA = Path(os.environ.get("SCL90_RAW_DATA", _DEFAULT_RAW))
EXPECTED_ROWS = 14371

# --------------------------------------------------------------------------
# 冻结口径（read-only 引用，不在本包内重新定义数值）
# --------------------------------------------------------------------------
N_ITEMS = 90
N_VALUES = 5            # 0..4 编码
ITEM_COL = "S{}"

C1_TOTAL_THRESHOLD = 70
C2_PST_THRESHOLD = 43   # 严格大于
C3_FACTOR_THRESHOLD = 1.0

MAIN_FACTORS = (
    "somatisation",
    "obsessive",
    "relationship",
    "depression",
    "anxiety",
    "Hostility",
    "Terrorism",
    "paranoia",
    "Psychotic",
)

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
GROUP_BITS = {
    "G0": (0, 0, 0), "G1": (1, 0, 0), "G2": (0, 1, 0), "G3": (0, 0, 1),
    "G4": (1, 1, 0), "G5": (1, 0, 1), "G6": (0, 1, 1), "G7": (1, 1, 1),
}

# --------------------------------------------------------------------------
# 划分与随机性
# --------------------------------------------------------------------------
SPLIT_SEED = 20261021
SEEDS = (20261021, 20261022, 20261023, 20261024)   # 第 0 个为历史主划分
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)

BOOTSTRAP_REPS = 1000
BOOTSTRAP_SEED = 20261124
ALPHA = 0.05

# --------------------------------------------------------------------------
# 研究性门槛（预先声明，写进 EXPERIMENT_SPEC_EXP01.md）
# --------------------------------------------------------------------------
MIN_GROUP_N = 300        # 足以支持独立实验的最小分组样本量（预声明）
MIN_GROUP_N_SOFT = 80    # 仅做描述/探索、不做强推断的最小样本量
TOP_K = 10               # 高价值题目排序比较的 top-K
DISTRACTOR_POOL = (5, 10, 15, 20, 30, 40)   # EXP-01E 部分作答题量
PROBE_MODEL = "logit"    # 主探针模型（可复现、可解释）；hgb 作敏感性分析
N_PROBE_REPEATS = 5      # 每个题量的重复抽样次数（随机题序用）


def ensure_dirs() -> None:
    for path in (OUTPUT_DIR, FIG_DIR, CACHE_DIR, *SUB_DIRS.values(), *SUB_FIG_DIRS.values()):
        path.mkdir(parents=True, exist_ok=True)
