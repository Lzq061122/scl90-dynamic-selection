"""R5 / R7 共享工具（只读复用原版口径，不写 exp01_intrinsic）。

设计约束
--------
1. **只读**：本模块不调用任何 `d_common.write_*`，不修改 `exp01_intrinsic/outputs/`。
   复用 `exp01_intrinsic/scripts/d_common.py` 的模型与分折原语，以保证与
   `d_pair_synergy.csv` 的口径**逐位一致**（而不是"看起来差不多"）。
2. 所有重抽样种子固定、集中声明，可从干净进程重跑。
3. 向量化 AUC：一次对 (n_pairs, n_rows) 矩阵算秩，避免 696×(500~1000) 次
   rankdata 的 Python 循环开销；数值上等价于 `scipy.stats.rankdata` 逐行调用。

口径来源
--------
- 模型：`d_common.crossfit_val`（单题/两题 one-hot(5) + L2 逻辑回归 C=1.0，
  train 内 5 折 `StratifiedGroupKFold(pattern_hash)` 交叉拟合，val 取 5 折平均概率）。
- 聚类：`pattern_hash`（val 记录）。bootstrap 一律按聚类重抽样。
- 统计量：`exp01.stats.auc_score` / `bh_fdr` / `cliffs_delta`。
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

HERE = Path(__file__).resolve().parent          # exp01_revision/scripts
REV = HERE.parent                               # exp01_revision
PKG = REV.parent                                # scl90-dynamic-selection
EXP01 = PKG / "exp01_intrinsic"

for _p in (str(EXP01 / "src"), str(EXP01 / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import d_common as C                            # noqa: E402  (只读复用)
from exp01 import config, data                  # noqa: E402
from exp01 import stats as est                  # noqa: E402

OUT_ROOT = REV / "outputs"
OUT_R5 = OUT_ROOT / "r5"
OUT_R7 = OUT_ROOT / "r7"
FIG_ROOT = OUT_ROOT / "figures"

SEED = config.SPLIT_SEED                        # 20261021
B_MAIN = 1000                                   # 主重抽样次数
B_AUX = 500
BOOT_SEED_R5 = 20261124                          # 与原版 BOOTSTRAP_SEED 一致（可对照）
BOOT_SEED_R5_MATCH = 20261211                    # 本轮新增的匹配设计重抽样种子
EXT_CONTROL_N = 480                              # 扩展随机对照（新增，见 deviations.md）
EXT_CONTROL_SEED = 20261207

T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def ensure_dirs() -> None:
    for d in (OUT_R5, OUT_R7, FIG_ROOT / "r5", FIG_ROOT / "r7"):
        d.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------
# 数据
# --------------------------------------------------------------------------
def get_ds(seed: int = SEED):
    return data.get_dataset(seed)


def item_id(j: int) -> str:
    return C.item_id(j)


# --------------------------------------------------------------------------
# 交叉拟合 val 预测（与原版同口径）
# --------------------------------------------------------------------------
_SPLIT_CACHE: dict = {}


def fold_splits(ds, seed: int = SEED, mode: str = "group"):
    """train 内折划分只算一次（`_split_folds` 每次调用耗时 ~1.5s，重复 700 次不可接受）。

    划分本身是确定性的（seed + pattern_hash 决定），因此缓存后与
    `d_common.crossfit_val` 逐折一致；本函数用同一 `_split_folds` 生成。
    """
    key = (seed, mode, len(ds))
    if key not in _SPLIT_CACHE:
        tr = ds.idx(split="train")
        _SPLIT_CACHE[key] = C._split_folds(ds.y[tr], seed, C.FOLDS,
                                           ds.pattern_hash[tr], mode)[0]
    return _SPLIT_CACHE[key]


def crossfit_pairs(ds, cols_list, seed: int = SEED, mode: str = "group"):
    """对每个列组合做 train 内交叉拟合，返回 {cols_tuple: val 概率 (n_val,)}。

    与 `d_common.crossfit_val` 逐位等价（同 one-hot、同 LR、同折），只是复用已算好的折。
    """
    tr, va = ds.idx(split="train"), ds.idx(split="val")
    Xtr, ytr, Xva = ds.X[tr], ds.y[tr], ds.X[va]
    splits = fold_splits(ds, seed, mode)
    out = {}
    for cols in cols_list:
        cols = list(cols)
        Ftr = C.onehot(Xtr, cols)
        Fva = C.onehot(Xva, cols)
        acc = np.zeros(Fva.shape[0], dtype=np.float64)
        for a, _b in splits:
            model = C._make_lr(C.LR_C).fit(Ftr[a], ytr[a])
            acc += model.predict_proba(Fva)[:, 1]
        out[tuple(cols)] = acc / len(splits)
    return out


# --------------------------------------------------------------------------
# 向量化 AUC / 聚类重抽样
# --------------------------------------------------------------------------
def auc_rows(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    """对 (m, n) 的分数矩阵逐行算 AUC（与 exp01.stats.auc_score 等价）。"""
    P = np.asarray(P, dtype=float)
    y = np.asarray(y).astype(bool)
    n1 = int(y.sum())
    n0 = int(y.size - n1)
    if n1 == 0 or n0 == 0:
        return np.full(P.shape[0], np.nan)
    R = sps.rankdata(P, axis=1)
    return (R[:, y].sum(axis=1) - n1 * (n1 + 1) / 2.0) / (n1 * n0)


class ClusterSampler:
    """按 pattern_hash 聚类重抽样；返回行索引（一次全部生成，保证可比）。"""

    def __init__(self, clusters: np.ndarray, n_boot: int, seed: int):
        clusters = np.asarray(clusters)
        uniq, inv = np.unique(clusters, return_inverse=True)
        self.members = [np.where(inv == k)[0] for k in range(len(uniq))]
        self.n_clusters = len(uniq)
        self.n_boot = n_boot
        rng = np.random.default_rng(seed)
        self.idxs = [
            np.concatenate([self.members[c] for c in
                            rng.integers(0, self.n_clusters, size=self.n_clusters)])
            for _ in range(n_boot)
        ]


def pct_ci(v: np.ndarray, alpha: float = 0.05):
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if v.size < 20:
        return (np.nan, np.nan)
    return (float(np.percentile(v, 100 * alpha / 2)),
            float(np.percentile(v, 100 * (1 - alpha / 2))))


def boot_p(v: np.ndarray, null: float = 0.0) -> float:
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if v.size < 20:
        return float("nan")
    p_lo = float((v <= null).mean())
    p_hi = float((v >= null).mean())
    return float(min(1.0, max(2.0 * min(p_lo, p_hi), 1.0 / (v.size + 1.0))))


# --------------------------------------------------------------------------
# 落盘
# --------------------------------------------------------------------------
def write_csv(df: pd.DataFrame, path: Path, index: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index, encoding="utf-8")
    log(f"[CSV ] {path.relative_to(PKG)}  rows={len(df)}")
    return path


def write_json(obj, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)

    def conv(v):
        if isinstance(v, (np.floating,)):
            return float(v)
        if isinstance(v, (np.integer,)):
            return int(v)
        if isinstance(v, (np.bool_,)):
            return bool(v)
        if isinstance(v, dict):
            return {str(k): conv(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [conv(x) for x in v]
        if isinstance(v, np.ndarray):
            return conv(v.tolist())
        return v

    path.write_text(json.dumps(conv(obj), ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"[JSON] {path.relative_to(PKG)}")
    return path


def env_report() -> dict:
    import matplotlib
    import scipy
    import sklearn

    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "sklearn": sklearn.__version__,
        "matplotlib": matplotlib.__version__,
        "split_seed": SEED,
        "seeds": list(config.SEEDS),
        "bootstrap_seed_r5": BOOT_SEED_R5,
        "bootstrap_seed_r5_match": BOOT_SEED_R5_MATCH,
        "ext_control_n": EXT_CONTROL_N,
        "ext_control_seed": EXT_CONTROL_SEED,
        "n_boot_main": B_MAIN,
        "fold_mode_primary": "group:StratifiedGroupKFold(pattern_hash)",
        "model": "one-hot(5)/item + L2 LogisticRegression C=1.0, train-inner 5-fold crossfit, "
                 "val = mean of 5 fold probabilities",
    }
