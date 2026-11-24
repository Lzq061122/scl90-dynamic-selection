"""状态编码、部分答卷分类器、概率校准与**泄漏审计**。

三条纪律
--------
1. 编码只能来自 `observe(state)`：未答=掩码位 0，已答 0 分=编码 1，已答 4 分=编码 5。
   **禁止**用 `np.nan_to_num(scores, nan=0)` 之类把未答直接当 0 分（那是把
   "没问"和"回答完全没有症状"合成一类，会系统性低估症状）。
2. 校准用标准 Logistic Calibration（Platt）：在 `calib` 分区上拟合
   `σ(a·logit(p)+b)`，只在 `val` 报告。
3. 概率指标：Brier / LogLoss / ECE（等宽分箱），三者都要报，禁止只报 AUC。

泄漏审计（`audit_*` / `assert_no_feature_leak`）
------------------------------------------------
两个**互不相同**的检查，任何一个通过都不代表另一个通过：

- `audit_mask_consistency(encode_fn, obs)`：把未答位置的分数换成垃圾值后重建特征，
  特征必须一字不差。抓"编码时没看掩码、把未答当 0"这类错误。
- `assert_no_feature_leak(feats, ds=..., rows=..., y=...)`：抓"把完整答卷聚合量
  （total / pst / max_factor_mean）或标签本身塞进特征"。这类泄漏在数值上与真值
  逐行相等或近完全相关，可被精确检出。

`scripts/run_00_sanity.py` 把两条检查都跑成正/负控：干净特征必须**不**报警，
注入完整总分的特征必须**真的**报警（否则自检视为失败）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression

from . import config as C

N_CODES = C.N_VALUES + 1          # 0=未答, 1..5 = 已答 0..4
CODE_UNANSWERED = 0

DEFAULT_MASK_LEVELS = (0, 1, 2, 3, 5, 8, 10, 15, 20, 30, 45, 60, 90)


class LeakageError(RuntimeError):
    """特征里出现了不该有的信息（未答分数 / 完整总分 / 标签）。"""


# ==========================================================================
# 编码
# ==========================================================================
def _obs_from_z(Z: np.ndarray) -> dict[str, np.ndarray]:
    Z = np.asarray(Z, dtype=float)
    answered = ~np.isnan(Z)
    return {
        "scores": Z,
        "answered": answered,
        "n_asked": answered.sum(axis=1).astype(np.int16),
        "order": np.full(Z.shape, -1, dtype=np.int16),
        "Z": Z,
    }


def feature_names() -> list[str]:
    return [f"S{j + 1}:c{c}" for j in range(C.N_ITEMS) for c in range(N_CODES)]


def encode_obs(
    obs: dict[str, np.ndarray],
    *,
    inject: str | None = None,
    truth: np.ndarray | None = None,
    y: np.ndarray | None = None,
) -> sparse.csr_matrix:
    """(n, 540) 稀疏 one-hot。`inject` 只用于**负控**，正常路径必须为 None。

    inject='full_total'   : 追加 [total, pst, max_factor_mean]（用完整答卷算，故意泄漏）
    inject='oracle_label' : 追加 [y]（故意泄漏）
    """
    scores = np.asarray(obs["scores"], dtype=float)
    answered = np.asarray(obs["answered"], dtype=bool)
    if scores.shape != answered.shape or scores.shape[1] != C.N_ITEMS:
        raise ValueError(f"obs 形状不对：{scores.shape} vs {answered.shape}")
    n, p = scores.shape

    codes = np.where(answered, np.nan_to_num(scores, nan=0.0) + 1.0, 0.0).astype(np.int64)
    if (codes > N_CODES - 1).any() or (codes < 0).any():
        raise ValueError("已答分数越界（必须在 0..4）")
    rows = np.repeat(np.arange(n), p)
    cols = (np.tile(np.arange(p), n) * N_CODES + codes.ravel()).astype(np.int64)
    data = np.ones(rows.size, dtype=np.float32)
    mats = [sparse.csr_matrix((data, (rows, cols)), shape=(n, p * N_CODES))]

    if inject == "full_total":
        if truth is None:
            raise ValueError("inject='full_total' 需要 truth（完整答卷）")
        X = np.asarray(truth, dtype=float)
        agg = np.column_stack([X.sum(axis=1), (X > 0).sum(axis=1)])
        fac = _max_factor_mean(X)
        mats.append(sparse.csr_matrix(np.column_stack([agg, fac]).astype(np.float32)))
    elif inject == "oracle_label":
        if y is None:
            raise ValueError("inject='oracle_label' 需要 y")
        mats.append(sparse.csr_matrix(np.asarray(y, dtype=np.float32).reshape(n, 1)))
    elif inject is not None:
        raise ValueError(f"unknown inject: {inject}")

    return sparse.hstack(mats, format="csr") if len(mats) > 1 else mats[0]


def encode_z(Z: np.ndarray, **kwargs) -> sparse.csr_matrix:
    return encode_obs(_obs_from_z(Z), **kwargs)


def _max_factor_mean(X: np.ndarray) -> np.ndarray:
    from .data import FACTOR_ITEMS, MAIN_FACTORS

    X = np.asarray(X, dtype=float)
    means = np.column_stack([X[:, np.asarray(FACTOR_ITEMS[m]) - 1].mean(axis=1)
                             for m in MAIN_FACTORS])
    return means.max(axis=1)


# ==========================================================================
# 泄漏审计
# ==========================================================================
def _dense(feats) -> np.ndarray:
    return feats.toarray() if sparse.issparse(feats) else np.asarray(feats, dtype=float)


def detect_feature_leak(
    feats,
    *,
    ds=None,
    rows=None,
    y: np.ndarray | None = None,
    corr_tol: float = 0.9999,
    atol: float = 1e-9,
) -> list[dict[str, Any]]:
    """返回泄漏清单（空列表 = 未发现）。只做可判定的精确检查，不做"看着像"的判断。

    小批次（n<50 或某一类少于 5 个）不做"完全分离/整列等于标签"检查：
    6 行 540 列的 one-hot 会天然出现巧合的完美分离，那不是泄漏证据。
    """
    M = _dense(feats)
    findings: list[dict[str, Any]] = []
    n = M.shape[0]

    if y is not None:
        yv = np.asarray(y).astype(float).ravel()
        enough = (
            yv.size == n and n >= 50
            and min(int((yv == 1).sum()), int((yv == 0).sum())) >= 5
        )
        if enough:
            exact = np.where(np.all(np.abs(M - yv[:, None]) <= atol, axis=0))[0]
            for j in exact:
                findings.append({"type": "column_equals_label", "column": int(j)})
            # 完全分离（一个阈值就能把 y 分干净）也算泄漏
            for j in range(M.shape[1]):
                col = M[:, j]
                if np.unique(col).size > 1:
                    thr = (col[yv == 1].min() + col[yv == 0].max()) / 2.0
                    sep = ((col > thr) == (yv == 1)).all()
                    if sep:
                        findings.append({"type": "perfect_separation", "column": int(j)})
                        break

    if ds is not None and rows is not None:
        rows = np.asarray(rows, dtype=np.int64)
        targets = {
            "total": ds.total[rows].astype(float),
            "pst": ds.pst[rows].astype(float),
            "max_factor_mean": ds.max_factor_mean[rows].astype(float),
        }
        for name, v in targets.items():
            v = np.asarray(v, dtype=float)
            if v.size != n or np.allclose(v, v[0]):
                continue
            exact = np.where(np.all(np.abs(M - v[:, None]) <= atol, axis=0))[0]
            for j in exact:
                findings.append({"type": "aggregate_from_full_answers", "aggregate": name,
                                 "column": int(j)})
            if not exact.size:
                sd = M.std(axis=0)
                ok = sd > 0
                if ok.any():
                    r = np.abs(np.corrcoef(np.column_stack([M[:, ok], v]), rowvar=False)[-1, :-1])
                    hit = np.where(r >= corr_tol)[0]
                    for jj in hit:
                        findings.append(
                            {"type": "aggregate_correlated", "aggregate": name,
                             "column": int(np.where(ok)[0][jj]), "corr": float(r[jj])}
                        )
    return findings


def assert_no_feature_leak(feats, **kwargs) -> None:
    found = detect_feature_leak(feats, **kwargs)
    if found:
        raise LeakageError(f"特征泄漏：{found[:5]}{' ...' if len(found) > 5 else ''}")


def audit_mask_consistency(
    encode_fn: Callable[[dict], Any],
    obs: dict[str, np.ndarray],
    *,
    seed: int = 0,
    trials: int = 3,
    atol: float = 1e-12,
) -> dict[str, Any]:
    """未答位置的分数是垃圾值时，特征必须**完全不变**。

    这是真正会失败的检查：一个"把未答当 0 求和 / 不看掩码"的编码器
    （见 `leaky_encoder_using_raw_scores`）会在这里被抓到。
    """
    base = _dense(encode_fn(obs))
    rng = np.random.default_rng(seed)
    unanswered = ~np.asarray(obs["answered"], dtype=bool)
    worst = 0.0
    for _ in range(trials):
        obs2 = dict(obs)
        sc = np.array(obs["scores"], dtype=float, copy=True)
        if unanswered.any():
            sc[unanswered] = rng.integers(0, C.N_VALUES, size=int(unanswered.sum()))
        obs2["scores"] = sc
        obs2["Z"] = sc
        got = _dense(encode_fn(obs2))
        if got.shape != base.shape:
            raise LeakageError(f"编码维度随未答垃圾值改变：{base.shape} -> {got.shape}")
        worst = max(worst, float(np.max(np.abs(got - base))) if base.size else 0.0)
    if worst > atol:
        raise LeakageError(f"未答位置的分数影响了特征（max|Δ|={worst:.3g}），编码器读了未答分数")
    return {"passed": True, "max_abs_diff": worst, "n_unanswered_cells": int(unanswered.sum())}


def leaky_encoder_using_raw_scores(obs: dict[str, np.ndarray]) -> np.ndarray:
    """**故意违规**的编码器（只在自检里当负控用）：把未答当 0 分求和。"""
    Z = np.nan_to_num(np.asarray(obs["scores"], dtype=float), nan=0.0)
    return np.column_stack([Z.sum(axis=1), (Z > 0).sum(axis=1)])


# ==========================================================================
# 部分答卷分类器
# ==========================================================================
def mask_rows(X: np.ndarray, rng: np.random.Generator, levels=DEFAULT_MASK_LEVELS) -> np.ndarray:
    """每行随机保留 `levels` 中抽中的题数，其余置 NaN（训练时模拟任意已答数）。"""
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    m = rng.choice(np.asarray(levels, dtype=int), size=n)
    order = np.argsort(rng.random((n, p)), axis=1)
    keep = np.zeros((n, p), dtype=bool)
    rows = np.arange(n)[:, None]
    keep[rows, order] = np.arange(p)[None, :] < m[:, None]
    out = X.copy()
    out[~keep] = np.nan
    return out


@dataclass
class MaskedProbe:
    """部分答卷阳性概率模型（logit，主模型；HGB 只作敏感性分析）。"""

    model: LogisticRegression
    C_reg: float = 0.5
    seed: int = C.SPLIT_SEED
    n_draws: int = 2
    mask_levels: tuple = DEFAULT_MASK_LEVELS
    tables: Any = None
    meta: dict = field(default_factory=dict)

    # --- 拟合 -----------------------------------------------------------
    @classmethod
    def fit(
        cls,
        ds,
        ids=None,
        *,
        seed: int = C.SPLIT_SEED,
        C_reg: float = 0.5,
        n_draws: int = 2,
        mask_levels=DEFAULT_MASK_LEVELS,
        with_tables: bool = True,
        split: str = "train",
    ) -> "MaskedProbe":
        if ids is None:
            ids = np.where(ds.split == split)[0]
        ids = np.asarray(ids, dtype=np.int64)
        if split == "train" and not bool(np.all(ds.split[ids] == "train")):
            raise PermissionError("探针只能用训练集拟合（规范 2.6）")
        X, y = ds.X[ids].astype(float), ds.y[ids].astype(int)
        rng = np.random.default_rng(seed)
        blocks, targets = [], []
        for _ in range(n_draws):
            blocks.append(encode_z(mask_rows(X, rng, mask_levels)))
            targets.append(y)
        Xf = sparse.vstack(blocks, format="csr")
        yy = np.concatenate(targets)
        clf = LogisticRegression(C=C_reg, max_iter=2000, solver="lbfgs", random_state=seed)
        clf.fit(Xf, yy)
        tables = None
        if with_tables:
            from p3c.orders import AssociationTables   # 与 p3c/Phase2 同构的两两近似

            tables = AssociationTables(ds.X[ids])
        return cls(
            model=clf, C_reg=C_reg, seed=seed, n_draws=n_draws,
            mask_levels=tuple(mask_levels), tables=tables,
            meta={"n_train": int(ids.size), "n_features": int(Xf.shape[1]), "model": "logit"},
        )

    # --- 预测 -----------------------------------------------------------
    def predict_obs(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        return self.model.predict_proba(encode_obs(obs))[:, 1].astype(float)

    def predict_z(self, Z: np.ndarray) -> np.ndarray:
        return self.predict_obs(_obs_from_z(Z))

    def answer_weights(self, obs: dict[str, np.ndarray], item, top_k: int = 3) -> np.ndarray:
        """P(x_item = v | 已答题) 的 (n,5) 近似（top-k 互信息已答项的条件分布平均）。"""
        items = np.asarray(item, dtype=np.int64).ravel()
        n = items.size
        cand = items - 1
        if self.tables is None:
            raise RuntimeError("probe 未携带 AssociationTables，无法估计作答分布")
        marginal = self.tables.marginal
        out = marginal[cand].astype(float).copy()
        answered = np.asarray(obs["answered"], dtype=bool)
        if not answered.any():
            return out / out.sum(axis=1, keepdims=True)
        mi_j = self.tables.mi[cand]                       # (n,90)
        score = np.where(answered, mi_j, -np.inf)
        k = int(min(top_k, answered.shape[1]))
        top = np.argsort(-score, axis=1, kind="stable")[:, :k]
        rows = np.arange(n)[:, None]
        valid = np.take_along_axis(answered, top, axis=1)         # (n,k)
        vals = np.nan_to_num(np.take_along_axis(obs["scores"], top, axis=1), nan=0).astype(int)
        cond = self.tables.cond[cand[:, None], top, vals]         # (n,k,5)
        denom = np.maximum(valid.sum(axis=1, keepdims=True), 1)
        w = (cond * valid[:, :, None]).sum(axis=1) / denom
        none = valid.sum(axis=1) == 0
        if none.any():
            w[none] = marginal[cand[none]]
        w = np.clip(w, 1e-9, None)
        return w / w.sum(axis=1, keepdims=True)

    def predict_after(self, obs: dict[str, np.ndarray], item) -> np.ndarray:
        """(n,5)：若该题答 0..4，则阳性概率各自为多少。"""
        items = np.asarray(item, dtype=np.int64).ravel()
        n = items.size
        rows = np.arange(n)
        answered = np.asarray(obs["answered"], dtype=bool)
        scores = np.asarray(obs["scores"], dtype=float)
        out = np.empty((n, C.N_VALUES), dtype=float)
        for v in range(C.N_VALUES):
            a2 = answered.copy()
            s2 = scores.copy()
            a2[rows, items - 1] = True
            s2[rows, items - 1] = float(v)
            out[:, v] = self.predict_obs(
                {"scores": s2, "answered": a2,
                 "n_asked": a2.sum(axis=1).astype(np.int16),
                 "order": np.full(a2.shape, -1, dtype=np.int16), "Z": s2}
            )
        return out

    @staticmethod
    def risk(p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, dtype=float)
        return np.minimum(p, 1.0 - p)

    def gain(self, obs: dict[str, np.ndarray], item, weights: np.ndarray | None = None) -> np.ndarray:
        """单步期望分类收益（风险下降量）：L(p) − E_v[L(p_after)]。"""
        items = np.asarray(item, dtype=np.int64).ravel()
        w = self.answer_weights(obs, items) if weights is None else np.asarray(weights, float)
        p_now = self.predict_obs(obs)
        pa = self.predict_after(obs, items)
        exp_after = (w * self.risk(pa)).sum(axis=1)
        return self.risk(p_now) - exp_after

    def candidate_pool(self, obs: dict[str, np.ndarray], pool: int | None = 25) -> np.ndarray:
        """(n,pool) 候选题号（1-based），按与已答题的互信息和排序；`pool=None` → 全部未答。"""
        answered = np.asarray(obs["answered"], dtype=bool)
        n = answered.shape[0]
        if pool is None or pool >= C.N_ITEMS:
            return np.stack([np.where(~answered[i])[0] + 1 for i in range(n)]).astype(np.int64) \
                if n else np.zeros((0, 0), dtype=np.int64)
        if self.tables is None:
            raise RuntimeError("probe 未携带 AssociationTables")
        mi = self.tables.mi
        score = mi @ answered.astype(float).T                      # (90,n)
        empty = answered.sum(axis=1) == 0
        if empty.any():
            score[:, empty] = mi.sum(axis=1)[:, None]
        score = np.where(answered.T, -np.inf, score)
        order = np.argsort(-score, axis=0, kind="stable")[:pool]
        return (order.T + 1).astype(np.int64)

    def greedy_choice(self, obs: dict[str, np.ndarray], pool: int | None = 25) -> np.ndarray:
        """逐行选单步收益最大的题（1-based）。同分取题号最小。"""
        cand = self.candidate_pool(obs, pool=pool)
        n, n_cand = cand.shape
        p_now = self.predict_obs(obs)
        best_gain = np.full(n, -np.inf)
        best_item = np.full(n, -1, dtype=np.int64)
        l_now = self.risk(p_now)
        answered = np.asarray(obs["answered"], dtype=bool)
        rows = np.arange(n)
        for c in range(n_cand):
            item = cand[:, c]
            valid = (item >= 1) & (~answered[rows, np.clip(item - 1, 0, C.N_ITEMS - 1)])
            if not valid.any():
                continue
            safe = np.where(valid, item, 1)
            w = self.answer_weights(obs, safe)
            pa = self.predict_after(obs, safe)
            g = l_now - (w * self.risk(pa)).sum(axis=1)
            better = valid & (g > best_gain + 1e-12)
            best_gain = np.where(better, g, best_gain)
            best_item = np.where(better, item, best_item)
        need = best_item < 1
        if need.any():                                   # 兜底：随便一道未答的题
            for i in np.where(need)[0]:
                rem = np.where(~answered[i])[0]
                if rem.size == 0:
                    raise RuntimeError("已答满 90 题")
                best_item[i] = int(rem[0]) + 1
        return best_item


# ==========================================================================
# 概率校准与概率型指标
# ==========================================================================
@dataclass
class PlattCalibrator:
    """标准 Logistic Calibration：σ(a·logit(p)+b)，在 calib 分区上拟合。"""

    model: LogisticRegression | None = None
    eps: float = 1e-6

    def _logit(self, p: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(p, dtype=float), self.eps, 1 - self.eps)
        return np.log(p / (1 - p)).reshape(-1, 1)

    def fit(self, p: np.ndarray, y: np.ndarray) -> "PlattCalibrator":
        y = np.asarray(y).astype(int).ravel()
        if np.unique(y).size < 2:
            raise ValueError("校准分区只有单一类别，无法拟合")
        self.model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
        self.model.fit(self._logit(p), y)
        return self

    def transform(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, dtype=float).ravel()
        if self.model is None:
            return p
        return self.model.predict_proba(self._logit(p))[:, 1]

    def coef(self) -> dict[str, float]:
        if self.model is None:
            return {}
        return {"a": float(self.model.coef_[0][0]), "b": float(self.model.intercept_[0])}


def brier(p: np.ndarray, y: np.ndarray) -> float:
    p = np.asarray(p, float).ravel()
    y = np.asarray(y, int).ravel()
    return float(np.mean((p - y) ** 2))


def log_loss_score(p: np.ndarray, y: np.ndarray, eps: float = 1e-12) -> float:
    p = np.clip(np.asarray(p, float).ravel(), eps, 1 - eps)
    y = np.asarray(y, int).ravel()
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def reliability_table(p: np.ndarray, y: np.ndarray, n_bins: int = C.ECE_BINS) -> np.ndarray:
    """等宽分箱的 (bin_lo, bin_hi, n, mean_p, obs_rate)。"""
    p = np.asarray(p, float).ravel()
    y = np.asarray(y, int).ravel()
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges, right=False) - 1, 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = idx == b
        n = int(m.sum())
        rows.append(
            (float(edges[b]), float(edges[b + 1]), n,
             float(p[m].mean()) if n else np.nan,
             float(y[m].mean()) if n else np.nan)
        )
    return np.asarray(rows, dtype=object)


def ece(p: np.ndarray, y: np.ndarray, n_bins: int = C.ECE_BINS) -> float:
    """Expected Calibration Error（等宽分箱，按样本数加权）。"""
    tbl = reliability_table(p, y, n_bins)
    n = sum(int(r[2]) for r in tbl)
    if n == 0:
        return float("nan")
    return float(sum(int(r[2]) / n * abs(float(r[3]) - float(r[4])) for r in tbl
                     if int(r[2]) > 0))


def calibration_report(p: np.ndarray, y: np.ndarray, prefix: str = "") -> dict[str, float]:
    return {
        f"{prefix}brier": brier(p, y),
        f"{prefix}log_loss": log_loss_score(p, y),
        f"{prefix}ece": ece(p, y),
        f"{prefix}p_mean": float(np.mean(p)),
        f"{prefix}obs_rate": float(np.mean(y)),
    }
