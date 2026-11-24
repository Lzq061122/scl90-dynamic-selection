"""EXP-01E 探针模块：部分作答状态构造、掩码模型、预期收益估计。

设计约束（与 EXPERIMENT_SPEC_EXP01.md 第 4 节 EXP-01E 一致）
--------------------------------------------------------------
1. 状态的唯一表示：(n, 90) 浮点矩阵 `Z`，**未答 = NaN，已答 0 分 = 0.0**。
   0.0 与 NaN 在 one-hot 里映射到不同列（1+score 与 0），因此严格可区分。
2. 模型输入只由 `Z` 派生：每题 6 状态 one-hot（缺失/0/1/2/3/4）+ 已答题数 K/90。
   K 是掩码自身的和，属于"已答掩码"信息；不使用 total / pst / y / group。
3. 本模块不读 `analysis_ready.csv`，只接收调用方给的 X（int 0..4）与标签。
4. 所有拟合只在调用方传入的训练子集上进行。

复用声明：`masked_training_block` / `onehot_features` / 掩码模型的思路来自
`phase3_positive_heterogeneity/src/p3c/models.py`（上一轮冻结实现），
本题按需重写（增加 K 特征、增加题量覆盖更密的掩码档位），不修改原文件。
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy import sparse
from scipy import stats as sps
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

N_ITEMS = 90
N_VALUES = 5

# 训练期随机掩码的"题量档位"：覆盖 5/10/15/20/30/40 全部评估预算，
# 并在小 K 区间加密，避免在评估点上做外推。
PROBE_MASK_LEVELS = (2, 3, 5, 8, 10, 15, 20, 25, 30, 40, 60, 90)
PROBE_MASK_DRAWS = 5           # 每轮按行随机取档位；总训练行数 = draws * n_train
LOGIT_C = 0.5                  # 与 p3c 冻结值一致
HGB_PARAMS = dict(             # 与 p3c/Phase 2 冻结超参一致
    max_iter=300,
    learning_rate=0.06,
    max_leaf_nodes=31,
    min_samples_leaf=40,
    l2_regularization=1.0,
    max_bins=64,
)


# --------------------------------------------------------------------------
# 1. 状态构造
# --------------------------------------------------------------------------
def build_state(X: np.ndarray, keep: np.ndarray, check: bool = True) -> np.ndarray:
    """把完整答卷 X 按 keep 掩码转成部分作答状态 Z（未答 = NaN）。"""
    X = np.asarray(X)
    keep = np.asarray(keep, dtype=bool)
    if X.ndim != 2 or X.shape[1] != N_ITEMS:
        raise ValueError(f"X 形状异常：{X.shape}")
    if keep.shape != X.shape:
        raise ValueError(f"keep 形状 {keep.shape} != X 形状 {X.shape}")
    Z = X.astype(np.float64)
    Z[~keep] = np.nan
    if check:
        assert_state_invariants(Z, X, keep)
    return Z


def assert_state_invariants(Z: np.ndarray, X: np.ndarray, keep: np.ndarray) -> None:
    """未答=NaN、已答=原值（含 0 分）、未答数=90-K。"""
    keep = np.asarray(keep, dtype=bool)
    miss = np.isnan(Z)
    if not np.array_equal(miss, ~keep):
        raise AssertionError("未答位置与掩码不一致")
    if keep.any():
        if not np.array_equal(Z[keep], np.asarray(X, dtype=np.float64)[keep]):
            raise AssertionError("已答位置分数被改动（0 分与未答混淆？）")
    n_miss = miss.sum(axis=1)
    if not np.array_equal(n_miss, N_ITEMS - keep.sum(axis=1)):
        raise AssertionError("未答数 != 90 - K")
    if miss.any() and keep.any():
        # 同一行内必须同时出现 NaN 与有限的 0.0，才谈得上"可区分"
        both = ((Z == 0.0).any(axis=1) & miss.any(axis=1)).sum()
        if both == 0 and (Z == 0.0).any():
            raise AssertionError("状态里没有同时出现已答 0 分与未答")


def keep_prefix(order0, k: int, n: int) -> np.ndarray:
    """固定题序前 k 题（0-based 题号列表）。所有行同一集合。"""
    order0 = np.asarray(order0, dtype=int)
    if k > order0.size:
        raise ValueError(f"题序长度 {order0.size} < k={k}")
    keep = np.zeros((n, N_ITEMS), dtype=bool)
    keep[:, order0[:k]] = True
    return keep


def keep_random(k: int, n: int, rng: np.random.Generator) -> np.ndarray:
    """每行独立的随机 k 题子集。"""
    keep = np.zeros((n, N_ITEMS), dtype=bool)
    if k <= 0:
        return keep
    order = np.argsort(rng.random((n, N_ITEMS)), axis=1)
    rows = np.arange(n)[:, None]
    keep[rows, order] = np.arange(N_ITEMS)[None, :] < k
    return keep


# --------------------------------------------------------------------------
# 2. 特征构造（唯一入口，便于审计"输入只有已答信息"）
# --------------------------------------------------------------------------
def answered_count(Z: np.ndarray) -> np.ndarray:
    return (~np.isnan(Z)).sum(axis=1)


def onehot_features(Z: np.ndarray) -> sparse.csr_matrix:
    """每题 6 状态 one-hot（0=未答，1..5 对应 0..4 分）+ 已答比例 K/90。"""
    Z = np.asarray(Z, dtype=np.float64)
    n, p = Z.shape
    codes = np.where(np.isnan(Z), 0, Z + 1.0).astype(np.int64)   # NaN -> 0
    if codes.min() < 0 or codes.max() > N_VALUES:
        raise AssertionError("one-hot 编码越界")
    rows = np.repeat(np.arange(n), p)
    cols = (np.tile(np.arange(p), n) * 6 + codes.ravel()).astype(np.int64)
    data = np.ones(rows.size, dtype=np.float32)
    Xf = sparse.csr_matrix((data, (rows, cols)), shape=(n, p * 6))
    kf = sparse.csr_matrix((answered_count(Z) / N_ITEMS)[:, None])
    return sparse.hstack([Xf, kf], format="csr")


def nan_features(Z: np.ndarray) -> np.ndarray:
    """HGB 用：保留 NaN 的原始 90 列 + 已答比例。"""
    Z = np.asarray(Z, dtype=np.float64)
    return np.column_stack([Z, answered_count(Z) / N_ITEMS])


FEATURE_DIM = N_ITEMS * 6 + 1          # 90 题 × 6 状态 + 1 列（已答比例）


def features_with_extra(Z: np.ndarray, extra) -> sparse.csr_matrix:
    """**仅用于负控/反例**：把额外信息（如 total、y）拼进特征矩阵。

    正式流程绝不调用本函数。它存在的唯一目的，是让"特征是否只由状态决定"的
    结构探针（`is_state_only_features`）有一次可被证伪的机会：拼进 extra 后
    列数从 541 变成 541+k，探针必须返回 False。
    """
    F = onehot_features(Z)
    E = np.asarray(extra, dtype=np.float64)
    if E.ndim == 1:
        E = E[:, None]
    if E.shape[0] != F.shape[0]:
        raise ValueError("extra 行数与 Z 不一致")
    return sparse.hstack([F, sparse.csr_matrix(E)], format="csr")


def is_state_only_features(F, Z: np.ndarray) -> bool:
    """结构探针：特征矩阵是否**只**由 (题号, 分数, 掩码) 生成。

    三个条件缺一即 False（因此可被泄漏版本证伪）：
    1. 形状恰为 (n, 90*6 + 1)；
    2. 最后一列恰等于 已答数/90（任何把 total/y 塞进末列的写法都会失败）；
    3. 每题恰有一个状态位（每行 90 个非零），且"未答位"列块之和 = 90 - K。
    """
    Z = np.asarray(Z, dtype=np.float64)
    F = sparse.csr_matrix(F)
    n, p = Z.shape
    if p != N_ITEMS:            # 只对真实 90 题状态成立（其余形状直接判否）
        return False
    if F.shape != (n, FEATURE_DIM):
        return False
    body = F[:, :p * 6]
    last = np.asarray(F[:, -1].todense()).ravel()
    if not np.allclose(last, answered_count(Z) / N_ITEMS):
        return False
    if body.data.size and not np.all((body.data == 0.0) | (body.data == 1.0)):
        return False
    if not np.array_equal(np.diff(body.indptr), np.full(n, p)):
        return False
    code0 = np.asarray(body[:, ::6].sum(axis=1)).ravel()
    if not np.array_equal(code0, (N_ITEMS - answered_count(Z)).astype(float)):
        return False
    return True


# --------------------------------------------------------------------------
# 3. 掩码训练块与模型包装
# --------------------------------------------------------------------------
def masked_training_block(X, y, seed: int, draws: int = PROBE_MASK_DRAWS,
                          levels=PROBE_MASK_LEVELS):
    """训练期随机遮蔽：只改变"看到多少题"，不改变答案；返回 (Z, y, K)。"""
    X = np.asarray(X)
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    lv = np.asarray(levels, dtype=int)
    blocks = []
    for _ in range(draws):
        lvl = rng.choice(lv, size=len(X))
        Z = X.astype(np.float64)
        order = np.argsort(rng.random((len(X), N_ITEMS)), axis=1)
        keep = np.zeros((len(X), N_ITEMS), dtype=bool)
        rows = np.arange(len(X))[:, None]
        keep[rows, order] = np.arange(N_ITEMS)[None, :] < lvl[:, None]
        Z[~keep] = np.nan
        blocks.append(Z)
    Z = np.vstack(blocks)
    yy = np.tile(y, draws)
    return Z, yy


@dataclass
class Probe:
    """二分类探针：输入 NaN 状态矩阵，输出 P(总体阳性)。"""

    kind: str
    est: object
    mode: str                  # 'onehot' | 'nan'
    info: dict = field(default_factory=dict)

    def predict(self, Z: np.ndarray) -> np.ndarray:
        Z = np.asarray(Z, dtype=np.float64)
        if Z.ndim == 1:
            Z = Z[None, :]
        F = onehot_features(Z) if self.mode == "onehot" else nan_features(Z)
        return np.asarray(self.est.predict_proba(F)[:, 1], dtype=np.float64)


def fit_probe(kind: str, X_tr: np.ndarray, y_tr: np.ndarray, seed: int,
              draws: int = PROBE_MASK_DRAWS) -> Probe:
    Z, yy = masked_training_block(X_tr, y_tr, seed, draws=draws)
    if kind == "logit":
        clf = LogisticRegression(C=LOGIT_C, max_iter=2000, solver="lbfgs",
                                 random_state=seed)
        clf.fit(onehot_features(Z), yy)
        return Probe("logit", clf, "onehot",
                     {"C": LOGIT_C, "draws": draws,
                      "levels": list(PROBE_MASK_LEVELS), "n_train_rows": int(Z.shape[0])})
    if kind == "hgb":
        clf = HistGradientBoostingClassifier(random_state=seed, **HGB_PARAMS)
        clf.fit(nan_features(Z), yy)
        return Probe("hgb", clf, "nan",
                     {"params": dict(HGB_PARAMS), "draws": draws,
                      "levels": list(PROBE_MASK_LEVELS), "n_train_rows": int(Z.shape[0])})
    raise ValueError(kind)


@dataclass
class MultiProbe:
    """多分类探针：输出 (n, n_classes) 的 group 概率。"""

    classes: np.ndarray        # 原始标签（字符串）
    est: object
    info: dict = field(default_factory=dict)

    def predict_proba(self, Z: np.ndarray) -> np.ndarray:
        Z = np.asarray(Z, dtype=np.float64)
        if Z.ndim == 1:
            Z = Z[None, :]
        return np.asarray(self.est.predict_proba(onehot_features(Z)), dtype=np.float64)


def fit_multi_probe(X_tr, g_tr, seed: int, draws: int = PROBE_MASK_DRAWS) -> MultiProbe:
    classes = np.unique(np.asarray(g_tr))
    code = {c: i for i, c in enumerate(classes)}
    ycode = np.asarray([code[g] for g in g_tr])
    Z, yy = masked_training_block(X_tr, ycode, seed, draws=draws)
    clf = LogisticRegression(C=LOGIT_C, max_iter=1500, solver="lbfgs",
                             random_state=seed)
    clf.fit(onehot_features(Z), yy)
    return MultiProbe(classes=classes, est=clf,
                      info={"C": LOGIT_C, "draws": draws, "classes": classes.tolist()})


# --------------------------------------------------------------------------
# 4. 训练集关联表（用于 P(候选题=v | 已答)，train-only）
# --------------------------------------------------------------------------
def train_association(X_tr: np.ndarray, eps: float = 1e-9):
    """返回 (marginal (90,5), mi (90,90), cond (90,90,5,5))。

    `cond[j, k, b, a] = P(x_j = a | x_k = b)` —— 索引顺序与 p3c 冻结实现一致，
    便于按"已答题的取值"直接索引。
    """
    X = np.asarray(X_tr, dtype=int)
    n, p = X.shape
    marginal = np.vstack([np.bincount(X[:, j], minlength=N_VALUES) / n for j in range(p)])
    joint = np.zeros((p, p, N_VALUES, N_VALUES))
    for j in range(p):
        aj = X[:, j] * N_VALUES
        for k in range(p):
            idx = aj + X[:, k]
            joint[j, k] = np.bincount(idx, minlength=N_VALUES * N_VALUES).reshape(
                N_VALUES, N_VALUES) / n
    pj = np.clip(marginal, eps, None)[:, None, :, None]
    pk = np.clip(marginal, eps, None)[None, :, None, :]
    mi = np.maximum(0.0, np.sum(
        joint * np.log(np.clip(joint, eps, None) / (pj * pk)), axis=(2, 3)))
    np.fill_diagonal(mi, 0.0)
    denom = joint.sum(axis=2)                       # (p,p,5) = P(x_k=b)
    cond_ab = joint / np.clip(denom, eps, None)[:, :, None, :]
    cond = np.transpose(cond_ab, (0, 1, 3, 2))      # [j,k,b,a]
    return marginal, mi, cond


def candidate_weights(Z: np.ndarray, cand: int, mi: np.ndarray, cond: np.ndarray,
                      marginal: np.ndarray, top_k: int = 3) -> np.ndarray:
    """P(x_cand = v | 已答) 的 top-k 关联近似，(n,5)。无已答题时退回边际分布。"""
    Z = np.asarray(Z, dtype=np.float64)
    answered = ~np.isnan(Z)
    n = Z.shape[0]
    if not answered.any():
        return np.tile(marginal[cand], (n, 1))
    score = np.where(answered, mi[cand][None, :], -np.inf)
    k = max(1, min(top_k, answered.shape[1]))
    top = np.argsort(-score, axis=1, kind="stable")[:, :k]
    rows = np.arange(n)[:, None]
    valid = np.take_along_axis(answered, top, axis=1)             # (n,k)
    vals = np.nan_to_num(np.take_along_axis(Z, top, axis=1), nan=0.0).astype(int)
    cf = cond[cand, top, vals]                                    # (n,k,5)
    w = (np.clip(cf, 1e-12, None) * valid[:, :, None]).sum(axis=1) / np.maximum(
        valid.sum(axis=1, keepdims=True), 1.0)
    w = np.clip(w, 1e-12, None)
    return w / w.sum(axis=1, keepdims=True)


# --------------------------------------------------------------------------
# 5. 指标与聚类 bootstrap
# --------------------------------------------------------------------------
_METRICS = ("auc", "balanced_acc", "brier", "logloss", "calib_slope")


def auc_fast(p: np.ndarray, y: np.ndarray) -> float:
    y = np.asarray(y).astype(bool)
    n1 = int(y.sum())
    n0 = y.size - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = sps.rankdata(p)
    return float((r[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return np.log(p / (1 - p))


def metric_vector(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """[auc, balanced_acc, brier, logloss, calib_slope]，一次算完。"""
    p = np.asarray(p, dtype=float)
    y = np.asarray(y).astype(float)
    auc = auc_fast(p, y)
    pred = (p >= 0.5).astype(float)
    pos, neg = y == 1, y == 0
    tpr = pred[pos].mean() if pos.any() else np.nan
    tnr = 1 - pred[neg].mean() if neg.any() else np.nan
    ba = float(np.nanmean([tpr, tnr]))
    brier = float(np.mean((p - y) ** 2))
    pc = np.clip(p, 1e-9, 1 - 1e-9)
    ll = float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc)))
    lp = _logit(p)
    A = np.column_stack([np.ones_like(lp), lp])
    try:
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        slope = float(coef[1])
    except Exception:
        slope = float("nan")
    return np.array([auc, ba, brier, ll, slope], dtype=float)


def multi_boot(clusters, fns, n_boot: int = 1000, seed: int = 20261124,
               alpha: float = 0.05):
    """聚类 bootstrap：fns = [idx -> (k,) 指标向量]。

    返回 (point, lo, hi, samples)；point 为全部数据的指标在 fns 上的均值，
    lo/hi 为百分位区间（对 fns 的均值做逐轮聚合，用于"多次重复取均值"的区间）。
    """
    clusters = np.asarray(clusters)
    uniq, inv = np.unique(clusters, return_inverse=True)
    members = [np.where(inv == kk)[0] for kk in range(len(uniq))]
    full = np.arange(clusters.size)
    vals_full = np.vstack([f(full) for f in fns])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        point = np.nanmean(vals_full, axis=0)
        rng = np.random.default_rng(seed)
        k = point.size
        samples = np.empty((n_boot, k), dtype=float)
        n_cl = len(uniq)
        for b in range(n_boot):
            pick = rng.integers(0, n_cl, size=n_cl)
            idx = np.concatenate([members[c] for c in pick])
            try:
                samples[b] = np.nanmean(np.vstack([f(idx) for f in fns]), axis=0)
            except Exception:
                samples[b] = np.nan
    ok = np.isfinite(samples).all(axis=1)
    s = samples[ok]
    if s.shape[0] < 20:
        lo = np.full(k, np.nan)
        hi = np.full(k, np.nan)
    else:
        lo = np.percentile(s, 100 * alpha / 2, axis=0)
        hi = np.percentile(s, 100 * (1 - alpha / 2), axis=0)
    return point, lo, hi, samples


# --------------------------------------------------------------------------
# 6. 预期收益（下一题）
# --------------------------------------------------------------------------
def entropy01(p: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def next_item_gain(probe: Probe, Z: np.ndarray, candidates, marginal, mi, cond,
                   chunk: int = 6, top_k: int = 3) -> dict:
    """给定状态与候选题，估计继续问该题的预期收益。

    定义（对每行、每个候选 j）：
    - w_v     = P(x_j = v | 已答)，train-only top-k 关联近似；
    - Δp      = E_v |p(state, k_j=v) - p(state)|      （风险读数变化幅度）
    - ΔBrier  = p(1-p) - E_v [p_v(1-p_v)]             （模型内期望 Brier 下降）
    - ΔH      = H(p) - E_v H(p_v)                      （期望信息增益，nats）
    返回 dict: item -> (n,3) 数组；另含 p_now。
    """
    Z = np.asarray(Z, dtype=np.float64)
    n = Z.shape[0]
    p_now = probe.predict(Z)
    cand = np.asarray(list(candidates), dtype=int)
    out = {j: np.full((n, 3), np.nan) for j in cand}
    h_now = entropy01(p_now)
    for s in range(0, cand.size, chunk):
        block = cand[s:s + chunk]
        hypos, map_rows = [], []
        for b, j in enumerate(block):
            H = np.repeat(Z, N_VALUES, axis=0)
            H[np.arange(H.shape[0]), j] = np.tile(np.arange(N_VALUES, dtype=float), n)
            hypos.append(H)
            map_rows.append(np.arange(n * N_VALUES) + b * n * N_VALUES)
        H = np.vstack(hypos)
        p_after = probe.predict(H).reshape(len(block), n, N_VALUES)
        for b, j in enumerate(block):
            w = candidate_weights(Z, j, mi, cond, marginal, top_k=top_k)
            pa = p_after[b]
            d_p = (w * np.abs(pa - p_now[:, None])).sum(axis=1)
            d_b = (p_now * (1 - p_now)) - (w * (pa * (1 - pa))).sum(axis=1)
            d_h = h_now - (w * entropy01(pa)).sum(axis=1)
            out[j] = np.column_stack([d_p, d_b, d_h])
    return {"p_now": p_now, "gain": out}
