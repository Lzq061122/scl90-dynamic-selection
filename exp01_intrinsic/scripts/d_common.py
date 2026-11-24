"""EXP-01D 共享工具：数据入口、受控模型、聚类 bootstrap、互信息与落盘约定。

设计要点（写进 outputs/d/d_pool_spec.json 与方法说明）
------------------------------------------------------
1. 三层证据分离：本模块只提供“无状态”原语，
   统计关联层（d1）、组合预测价值层（d2）、序贯决策层（d3）各自落盘，互不替代。
2. 所有区间一律按 `pattern_hash` 聚类 bootstrap（重复答卷模式造成虚高精度）。
3. 受控模型统一为“单题/两题 one-hot(0..4) + L2 逻辑回归”，
   两题模型用 train 内 5 折交叉拟合（每个折模型只在 4/5 训练集上拟合，
   val 预测取 5 个折模型的平均概率），因此 val 上的 AUC 不含拟合泄漏。
   **分折必须按 `pattern_hash` 分组**（`StratifiedGroupKFold`，mode="group"）：
   同一条答卷模式（如 726 条完全相同的全零答卷）不允许跨拟合折/预测折出现。
   `mode="record"`（`StratifiedKFold`，记录级分折）只为与旧结果对照而保留。
4. 单题 AUC 有三种口径，必须分清：
   - `auc_train_raw`：train 上原始 0..4 分数的秩 AUC（无拟合，用于选题/选池）；
   - `auc_val_cf`   ：one-hot 单题模型的交叉拟合 val AUC（与两题模型同族，用于 ΔAUC）；
   - `auc_full_raw` ：全样本原始分数 AUC（仅描述）。
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    GroupKFold,
    StratifiedGroupKFold,
    StratifiedKFold,
)

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
for _p in (str(PKG / "src"), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from exp01 import config, data  # noqa: E402
from exp01 import stats as est  # noqa: E402
from p3c.config import FACTOR_ITEMS  # noqa: E402

N_ITEMS = config.N_ITEMS
N_VALUES = config.N_VALUES
N_CELLS = N_VALUES * N_VALUES
OUT_D = config.SUB_DIRS["d"]
FIG_D = config.SUB_FIG_DIRS["d"]

# 预声明的固定参数（全部落盘，避免事后调参）
FOLDS = 5
LR_C = 1.0
MIN_SUBGROUP_N = 200          # 条件子组做子组 AUC 的最小样本量
BOOT_PAIR = 500               # 两两/逐对扫描的 bootstrap 次数
BOOT_HEADLINE = 1000          # 头部结论（序贯净增益）的 bootstrap 次数
PERM_SYNERGY = 500            # 信息论协同置换零分布次数
MAIN_SEED = config.SPLIT_SEED
MODES = ("group", "record")   # group = 按 pattern_hash 分组（主口径）；record = 记录级（仅新旧对照）
T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def item_id(j: int) -> str:
    return f"S{j + 1}"


# --------------------------------------------------------------------------
# 分组与因子顺序
# --------------------------------------------------------------------------
def factor_order() -> tuple[list[int], list[int], list[str]]:
    """返回 (item 下标顺序 0-based, 因子边界, 因子名)；额外题放在最后。"""
    order: list[int] = []
    bounds: list[int] = []
    names: list[str] = []
    used: set[int] = set()
    for name in config.MAIN_FACTORS:
        items = [int(i) - 1 for i in FACTOR_ITEMS[name]]
        bounds.append(len(order))
        order.extend(items)
        names.append(name)
        used.update(items)
    extra = [j for j in range(N_ITEMS) if j not in used]
    if extra:
        bounds.append(len(order))
        order.extend(extra)
        names.append("additional")
    return order, bounds, names


def item_factor() -> dict[int, str]:
    return data.item_factor_map()


# --------------------------------------------------------------------------
# 落盘
# --------------------------------------------------------------------------
def ensure_dirs() -> None:
    OUT_D.mkdir(parents=True, exist_ok=True)
    FIG_D.mkdir(parents=True, exist_ok=True)


def write_csv(df: pd.DataFrame, name: str, index: bool = False) -> Path:
    ensure_dirs()
    path = OUT_D / name
    df.to_csv(path, index=index, encoding="utf-8")
    log(f"[CSV ] {name}  rows={len(df)}")
    return path


def write_json(obj, name: str) -> Path:
    ensure_dirs()
    path = OUT_D / name
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"[JSON] {name}")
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
        "seeds": list(config.SEEDS),
        "main_seed": MAIN_SEED,
        "bootstrap_seed": config.BOOTSTRAP_SEED,
        "folds": FOLDS,
        "fold_modes": {m: fold_label_name(m) for m in MODES},
        "lr_C": LR_C,
        "min_subgroup_n": MIN_SUBGROUP_N,
        "boot_pair": BOOT_PAIR,
        "boot_headline": BOOT_HEADLINE,
        "perm_synergy": PERM_SYNERGY,
    }


# --------------------------------------------------------------------------
# 受控模型：one-hot + L2 逻辑回归，train 内 5 折交叉拟合
# --------------------------------------------------------------------------
def onehot(X: np.ndarray, cols) -> np.ndarray:
    n = X.shape[0]
    k = len(cols)
    F = np.zeros((n, k * N_VALUES), dtype=np.float32)
    rows = np.arange(n)
    for t, c in enumerate(cols):
        F[rows, t * N_VALUES + X[:, c]] = 1.0
    return F


def _make_lr(C: float = LR_C) -> LogisticRegression:
    return LogisticRegression(penalty="l2", C=C, solver="lbfgs", max_iter=2000, tol=1e-4)


def _split_folds(ytr, seed: int, folds: int, groups=None, mode: str = "group"):
    """train 内折划分。

    mode="group"（默认，修正后口径）
        `StratifiedGroupKFold`，groups = `pattern_hash`：**完全相同的答卷模式整簇落在同一折**，
        避免重复模式（如 726 条全零答卷）同时出现在拟合折与预测折造成乐观偏差；
        若分组分层失败则退回 `GroupKFold`（保证分组优先于分层）。
    mode="record"（旧口径，仅用于新旧对照）
        `StratifiedKFold(shuffle=True)`，记录级随机分折，**不做模式分组**。
    """
    n = len(ytr)
    if mode == "record":
        skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        return list(skf.split(np.zeros(n), ytr)), "StratifiedKFold(record)"
    if groups is None:
        raise ValueError("分组口径必须提供 pattern_hash（防止同模式答卷跨折泄漏）")
    try:
        sgkf = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
        return list(sgkf.split(np.zeros(n), ytr, groups)), "StratifiedGroupKFold(pattern_hash)"
    except Exception as exc:  # 分层分组不可行时优先保证分组
        log(f"StratifiedGroupKFold 失败（{exc}）→ 退回 GroupKFold")
        gkf = GroupKFold(n_splits=folds)
        return list(gkf.split(np.zeros(n), ytr, groups)), "GroupKFold(pattern_hash)"


def crossfit_val(Xtr, ytr, Xva, cols, seed: int, groups=None, folds: int = FOLDS,
                 C: float = LR_C, mode: str = "group"):
    """train 内 K 折交叉拟合，返回 val 上的平均概率（不含任何 val 拟合）。

    `groups` 必须是 train 记录的 `pattern_hash`（mode="group" 时必填）。
    """
    cols = list(cols)
    Ftr = onehot(Xtr, cols)
    Fva = onehot(Xva, cols)
    splits, _label = _split_folds(ytr, seed, folds, groups, mode)
    acc = np.zeros(Fva.shape[0], dtype=np.float64)
    for a, _b in splits:
        model = _make_lr(C).fit(Ftr[a], ytr[a])
        acc += model.predict_proba(Fva)[:, 1]
    return acc / len(splits)


def cv_auc_train(Xtr, ytr, cols, seed: int, groups=None, folds: int = FOLDS,
                 C: float = LR_C, mode: str = "group") -> float:
    """train 内部 K 折 CV 的 AUC（仅用于 train-only 的选题决策）。"""
    cols = list(cols)
    F = onehot(Xtr, cols)
    pred = np.zeros(len(ytr), dtype=np.float64)
    splits, _label = _split_folds(ytr, seed, folds, groups, mode)
    for a, b in splits:
        model = _make_lr(C).fit(F[a], ytr[a])
        pred[b] = model.predict_proba(F[b])[:, 1]
    return est.auc_score(pred, ytr)


def fold_label(seed: int, mode: str) -> str:
    return f"{mode}:{fold_label_name(mode)}"


def fold_label_name(mode: str) -> str:
    return {"group": "StratifiedGroupKFold(pattern_hash)", "record": "StratifiedKFold(record)"}[mode]


# --------------------------------------------------------------------------
# 聚类 bootstrap（按 pattern_hash）
# --------------------------------------------------------------------------
class ClusterBoot:
    """按聚类重抽样；一次构造可重复产出同一批重抽样索引（供成对比较复用）。"""

    def __init__(self, clusters: np.ndarray):
        uniq, inv, sizes = np.unique(np.asarray(clusters), return_inverse=True, return_counts=True)
        self.n_clusters = int(len(uniq))
        self.inv = inv
        self.sizes = sizes
        self.order = np.argsort(inv, kind="stable")
        self.inv_sorted = inv[self.order]
        self.n = int(inv.size)
        self.rng = np.random.default_rng(config.BOOTSTRAP_SEED)

    def sample(self) -> np.ndarray:
        cnt = np.bincount(
            self.rng.integers(0, self.n_clusters, size=self.n_clusters), minlength=self.n_clusters
        ).astype(np.int64)
        w = cnt[self.inv_sorted]
        pos = np.repeat(np.arange(self.n), w)
        return self.order[pos]

    def indices(self, n_boot: int) -> list[np.ndarray]:
        return [self.sample() for _ in range(n_boot)]

    def dist(self, fn, n_boot: int = BOOT_PAIR, idxs=None) -> np.ndarray:
        if idxs is None:
            idxs = self.indices(n_boot)
        vals = np.empty(len(idxs), dtype=float)
        for b, idx in enumerate(idxs):
            try:
                vals[b] = fn(idx)
            except Exception:
                vals[b] = np.nan
        return vals


def pct_ci(vals: np.ndarray, alpha: float = config.ALPHA) -> tuple[float, float]:
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    if v.size < 20:
        return (float("nan"), float("nan"))
    lo, hi = np.percentile(v, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return (float(lo), float(hi))


def boot_p_two_sided(vals: np.ndarray, null: float = 0.0) -> float:
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    if v.size < 20:
        return float("nan")
    p_lo = float((v <= null).mean())
    p_hi = float((v >= null).mean())
    # 百分位 bootstrap 的分辨率上限：p 不能低于 1/(B+1)
    return float(min(1.0, max(2.0 * min(p_lo, p_hi), 1.0 / (v.size + 1.0))))


def boot_diff_ci(clusters, score_a, score_b, y, n_boot: int = BOOT_PAIR, seed_offset: int = 0):
    """成对（同一重抽样）的 ΔAUC = AUC(a) - AUC(b) 分布 + 点估计。"""
    cb = ClusterBoot(clusters)
    cb.rng = np.random.default_rng(config.BOOTSTRAP_SEED + seed_offset)
    point = est.auc_score(score_a, y) - est.auc_score(score_b, y)

    def _f(idx):
        return est.auc_score(score_a[idx], y[idx]) - est.auc_score(score_b[idx], y[idx])

    dist = cb.dist(_f, n_boot=n_boot)
    lo, hi = pct_ci(dist)
    return {
        "point": float(point),
        "lo": lo,
        "hi": hi,
        "p": boot_p_two_sided(dist),
        "n_boot": int(np.isfinite(dist).sum()),
    }


# --------------------------------------------------------------------------
# 离散互信息（nats）
# --------------------------------------------------------------------------
def mi_from_joint(counts: np.ndarray) -> float:
    c = np.asarray(counts, dtype=float)
    tot = c.sum()
    if tot <= 0:
        return float("nan")
    P = (c / tot).reshape(N_VALUES, N_VALUES)
    pj = P.sum(axis=1, keepdims=True)
    pk = P.sum(axis=0, keepdims=True)
    Q = pj * pk
    nz = P > 0
    return float(np.sum(P[nz] * np.log(P[nz] / Q[nz])))


def pair_code(X: np.ndarray, j: int, k: int) -> np.ndarray:
    return (X[:, j].astype(np.int32) * N_VALUES + X[:, k].astype(np.int32))


def pair_mi(X: np.ndarray, j: int, k: int) -> float:
    return mi_from_joint(np.bincount(pair_code(X, j, k), minlength=N_CELLS))


def mi_matrix(X: np.ndarray, pairs=None) -> np.ndarray:
    """90×90 互信息矩阵（nats，对角 0）。pairs 给定时只算这些 (j,k)。"""
    M = np.zeros((N_ITEMS, N_ITEMS), dtype=float)
    if pairs is None:
        pairs = [(j, k) for j in range(N_ITEMS) for k in range(j + 1, N_ITEMS)]
    else:
        pairs = [(int(j), int(k)) for j, k in pairs if j != k]
    for j, k in pairs:
        v = pair_mi(X, j, k)
        M[j, k] = v
        M[k, j] = v
    return M


def mi_pair_boot(code: np.ndarray, idxs: list[np.ndarray], mask: np.ndarray | None = None) -> np.ndarray:
    """同一批聚类重抽样下，某一对的 MI 分布（mask 用于群体子集）。"""
    out = np.empty(len(idxs), dtype=float)
    for b, idx in enumerate(idxs):
        ii = idx if mask is None else idx[mask[idx]]
        out[b] = mi_from_joint(np.bincount(code[ii], minlength=N_CELLS))
    return out


def mi_cond_y(x: np.ndarray, y: np.ndarray) -> float:
    """I(X;Y)（离散，nats），x 为若干列编码后的类别。"""
    x = np.asarray(x).astype(np.int64)
    y = np.asarray(y).astype(np.int64)
    n = len(x)
    jt = np.zeros((x.max() + 1, 2))
    np.add.at(jt, (x, y), 1)
    P = jt / n
    px = P.sum(axis=1, keepdims=True)
    py = P.sum(axis=0, keepdims=True)
    Q = px * py
    nz = P > 0
    return float(np.sum(P[nz] * np.log(P[nz] / Q[nz])))


def json_ready(v):
    """把 numpy 标量转成原生类型，便于 JSON 落盘。"""
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, dict):
        return {k: json_ready(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [json_ready(x) for x in v]
    return v
