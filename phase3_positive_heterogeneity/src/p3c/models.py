"""部分答卷预测模型。

三个模型族共用同一接口 `predict_masked(Z)`：
输入 (n, 90) 浮点矩阵，未答题记为 NaN，输出 P(R0 阳性 | 已答集合与分数)。

- `hgb`  : HistGradientBoosting（Phase 2 冻结超参），NaN 原生处理 → 与历史结果可比。
- `logit`: 每题 6 状态 one-hot（缺失/0/1/2/3/4）的 L2 逻辑回归，稀疏实现。
- `et`   : ExtraTrees，缺失编码为 -1（0–4 之外的独立取值）。

所有模型只在训练集上拟合；训练时的随机遮蔽只改变"看到多少题"，不改变答案。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import sparse
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from .config import MASK_LEVELS, N_ITEMS, N_MASK_DRAWS, PR_MODEL_PARAMS


def mask_matrix(X: np.ndarray, rng: np.random.Generator, levels=MASK_LEVELS) -> np.ndarray:
    """随机遮蔽：每行精确保留抽中的“已答题量”列，其余置 NaN。"""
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


def masked_training_block(
    X: np.ndarray, y: np.ndarray, seed: int, draws: int = N_MASK_DRAWS, sample_weight=None
):
    rng = np.random.default_rng(seed)
    blocks, targets, weights = [], [], []
    for _ in range(draws):
        blocks.append(mask_matrix(X, rng))
        targets.append(np.asarray(y))
        if sample_weight is not None:
            weights.append(np.asarray(sample_weight, dtype=float))
    w = np.concatenate(weights) if weights else None
    return np.vstack(blocks), np.concatenate(targets), w


@dataclass
class MaskedModel:
    """统一包装：`predict_masked` 接收 NaN 矩阵。"""

    name: str
    estimator: object
    feature_mode: str = "nan"  # "nan" | "onehot"
    extra: dict = field(default_factory=dict)

    def predict_masked(self, Z: np.ndarray) -> np.ndarray:
        Z = np.asarray(Z, dtype=float)
        if Z.ndim == 1:
            Z = Z[None, :]
        if self.feature_mode == "onehot":
            Zf = onehot_features(Z)
        elif self.feature_mode == "sentinel":
            Zf = np.nan_to_num(Z, nan=-1.0)
        else:
            Zf = Z
        return self.estimator.predict_proba(Zf)[:, 1].astype(np.float64)


def onehot_features(Z: np.ndarray) -> sparse.csr_matrix:
    """每题 6 状态 one-hot：0=缺失，1..5 对应分数 0..4。"""
    Z = np.asarray(Z, dtype=float)
    n, p = Z.shape
    codes = np.where(np.isnan(Z), 0, Z + 1).astype(np.int64)
    rows = np.repeat(np.arange(n), p)
    cols = (np.tile(np.arange(p), n) * 6 + codes.ravel()).astype(np.int64)
    data = np.ones(rows.size, dtype=np.float32)
    return sparse.csr_matrix((data, (rows, cols)), shape=(n, p * 6))


def fit_model(
    name: str, X_tr: np.ndarray, y_tr: np.ndarray, seed: int, sample_weight=None
) -> MaskedModel:
    """在训练集上拟合一个部分答卷模型。`sample_weight` 只在训练期使用。"""
    if name == "hgb":
        Z, yy, w = masked_training_block(X_tr, y_tr, seed, sample_weight=sample_weight)
        clf = HistGradientBoostingClassifier(random_state=seed, **PR_MODEL_PARAMS)
        clf.fit(Z, yy, sample_weight=w)
        return MaskedModel(
            "hgb", clf, "nan", {"params": dict(PR_MODEL_PARAMS), "draws": N_MASK_DRAWS}
        )

    if name == "logit":
        Z, yy, w = masked_training_block(X_tr, y_tr, seed, sample_weight=sample_weight)
        Xf = onehot_features(Z)
        clf = LogisticRegression(
            C=0.5, max_iter=2000, solver="lbfgs", class_weight=None, random_state=seed
        )
        clf.fit(Xf, yy, sample_weight=w)
        return MaskedModel("logit", clf, "onehot", {"C": 0.5, "draws": N_MASK_DRAWS})

    if name == "et":
        Z, yy, w = masked_training_block(X_tr, y_tr, seed, sample_weight=sample_weight)
        clf = ExtraTreesClassifier(
            n_estimators=300,
            max_features="sqrt",
            min_samples_leaf=10,
            n_jobs=-1,
            random_state=seed,
        )
        clf.fit(np.nan_to_num(Z, nan=-1.0), yy, sample_weight=w)
        return MaskedModel("et", clf, "sentinel", {"n_estimators": 300, "draws": N_MASK_DRAWS})

    raise ValueError(f"unknown model: {name}")


def fit_full_model(name: str, X_tr: np.ndarray, y_tr: np.ndarray, seed: int) -> MaskedModel:
    """不遮蔽、直接用完整答卷拟合的模型（仅用于全 90 题的参照点与诊断）。"""
    if name == "hgb":
        clf = HistGradientBoostingClassifier(random_state=seed, **PR_MODEL_PARAMS)
        clf.fit(X_tr.astype(float), y_tr)
        return MaskedModel("hgb_full", clf, "nan", {})
    if name == "logit":
        Z = X_tr.astype(float)
        clf = LogisticRegression(C=0.5, max_iter=300, solver="lbfgs", random_state=seed)
        clf.fit(onehot_features(Z), y_tr)
        return MaskedModel("logit_full", clf, "onehot", {})
    raise ValueError(name)
