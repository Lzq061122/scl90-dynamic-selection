"""SCL-90 动态选题 PoC 的配置：数据、标签口径、实验网格。"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
SCL90_DIR = BASE_DIR.parent


def _locate(relative: tuple[str, ...]) -> Path:
    """在仓库上一级目录里定位只读输入文件。

    先看“直接相邻”的位置，再看“上两级嵌套”的位置，使整体复制仓库后
    默认路径仍然有效；找不到时返回直接相邻路径，便于报错定位。
    """
    direct = SCL90_DIR.joinpath(*relative)
    if direct.exists():
        return direct
    for depth in (2, 3):
        pattern = "/".join(["*"] * (depth - 1) + list(relative))
        hits = sorted(SCL90_DIR.glob(pattern))
        if hits:
            return hits[0]
    return direct


def _locate_analysis_ready() -> Path:
    """`SCL90_ANALYSIS_READY` 优先，否则按 `_locate` 查找。"""
    override = os.environ.get("SCL90_ANALYSIS_READY")
    if override:
        return Path(override)
    return _locate(("phase1_audit", "outputs", "analysis_ready.csv"))


RAW_DATA = _locate(("scl90-research", "Data_collegestudent.csv"))
ANALYSIS_READY = _locate_analysis_ready()

MODEL_DIR = BASE_DIR / "model"
OUTPUT_DIR = BASE_DIR / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"

N_ITEMS = 90
ITEM_COLS = [f"S{i}" for i in range(1, N_ITEMS + 1)]
MIN_ANSWER = 0
MAX_ANSWER = 4

SEED = 20261021
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
TEST_FRAC = 0.15

# 冻结的 R0 口径（phase2_design/phase2_experiment_spec.md §2.1）
C1_TOTAL_THRESHOLD = 70
C2_PST_THRESHOLD = 43
C3_FACTOR_THRESHOLD = 1.0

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

OTHER_ITEMS = [19, 44, 59, 60, 64, 66, 89]

FACTOR_SIZE = {name: len(items) for name, items in FACTOR_ITEMS.items()}
ITEM_FACTOR_INDEX = {
    item: idx for idx, name in enumerate(MAIN_FACTORS) for item in FACTOR_ITEMS[name]
}

# 既有 dboc 项目冻结的题序，用于复现上下界早停基线
FIXED_ORDER = list(range(1, N_ITEMS + 1))
BALANCED_ORDER = [
    1, 3, 6, 5, 2, 11, 13, 8, 7, 19, 4, 9, 21, 14, 17, 24, 25, 18, 16, 44,
    12, 10, 34, 15, 23, 63, 47, 43, 35, 59, 27, 28, 36, 20, 33, 67, 50, 68,
    62, 60, 40, 38, 37, 22, 39, 74, 70, 76, 77, 64, 42, 45, 41, 26, 57, 81,
    75, 83, 84, 66, 48, 46, 61, 29, 72, 82, 85, 89, 49, 51, 69, 30, 78, 87,
    52, 55, 73, 31, 80, 88, 53, 65, 32, 86, 90, 56, 54, 58, 71, 79,
]

# 预注册的调参网格与选优规则
DEPTH_GRID = [3, 4, 5, 6, 7, 8, 10, 12, 15, None]
MIN_LEAF_GRID = [10, 20, 50, 100, 200, 400]
CLASS_WEIGHT_GRID = [None, "balanced"]
BAL_ACC_TOLERANCE = 0.002
FIXED_K_GRID = [5, 6, 7, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90]


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def ensure_dirs() -> None:
    for path in (MODEL_DIR, OUTPUT_DIR, FIG_DIR):
        path.mkdir(parents=True, exist_ok=True)
