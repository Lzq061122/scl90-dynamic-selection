"""题序生成。三者全部只用 outer train（greedy 只用 train 的 inner split）。"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from scl90ml.baselines import rank_items_by_auc

from .config import GREEDY_INNER_VAL_FRAC, L1_CS, MAX_STEPS, N_FOLDS


def group_folds(groups: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    """把完全相同的答卷模式整组分到同一折，按组大小做均衡分配。"""
    groups = np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    counts = np.bincount(inv)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(uniq))
    order = order[np.argsort(-counts[order], kind="stable")]
    fold_of_group = np.empty(len(uniq), dtype=np.int64)
    load = np.zeros(n_folds, dtype=np.int64)
    for gi in order:
        f = int(np.argmin(load))
        fold_of_group[gi] = f
        load[f] += counts[gi]
    return fold_of_group[inv]


def group_holdout_mask(groups: np.ndarray, y: np.ndarray, seed: int, frac: float) -> np.ndarray:
    """按组、按标签分层抽出一部分作为 inner-val。"""
    groups = np.asarray(groups)
    y = np.asarray(y)
    uniq, inv = np.unique(groups, return_inverse=True)
    counts = np.bincount(inv)
    g_label = np.empty(len(uniq), dtype=np.int64)
    for gi in range(len(uniq)):
        g_label[gi] = int(y[inv == gi][0])

    rng = np.random.default_rng(seed)
    hold = np.zeros(len(uniq), dtype=bool)
    for cls in np.unique(g_label):
        gids = np.where(g_label == cls)[0]
        rng.shuffle(gids)
        target = frac * counts[gids].sum()
        filled = 0
        for gid in gids:
            if filled >= target:
                break
            hold[gid] = True
            filled += counts[gid]
    return hold[inv]


def l1_order_train_cv(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    seed: int,
    cs: tuple[float, ...] = L1_CS,
    n_folds: int = N_FOLDS,
) -> tuple[list[int], float, dict[float, float]]:
    folds = group_folds(groups, n_folds, seed)
    scores: dict[float, float] = {}
    for c in cs:
        fold_scores = []
        for f in range(n_folds):
            tr = folds != f
            va = ~tr
            model = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "lr",
                        LogisticRegression(
                            solver="liblinear",
                            l1_ratio=1.0,
                            C=c,
                            max_iter=2000,
                            random_state=seed,
                        ),
                    ),
                ]
            )
            model.fit(X[tr], y[tr])
            fold_scores.append(balanced_accuracy_score(y[va], model.predict(X[va])))
        scores[c] = float(np.mean(fold_scores))

    best_c = max(cs, key=lambda c: (scores[c], -c))
    final = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "lr",
                LogisticRegression(
                    solver="liblinear",
                    l1_ratio=1.0,
                    C=best_c,
                    max_iter=2000,
                    random_state=seed,
                ),
            ),
        ]
    )
    final.fit(X, y)
    coef = np.abs(final.named_steps["lr"].coef_[0])

    auc_order = rank_items_by_auc(X, y)
    rank_of = {item: i for i, item in enumerate(auc_order)}
    order = sorted(range(X.shape[1]), key=lambda j: (-coef[j], rank_of[j + 1]))
    return [j + 1 for j in order], best_c, scores


def greedy_order_inner(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    seed: int,
    auc_fallback: list[int],
    k_max: int = MAX_STEPS,
    val_frac: float = GREEDY_INNER_VAL_FRAC,
) -> tuple[list[int], list[tuple[int, float]]]:
    """在 train 的 inner split 上做前向贪心，outer val 完全不参与。"""
    in_val = group_holdout_mask(groups, y, seed, val_frac)
    Xt, yt = X[~in_val], y[~in_val]
    Xv, yv = X[in_val], y[in_val]

    scaler = StandardScaler().fit(Xt)
    Xt_s = scaler.transform(Xt)
    Xv_s = scaler.transform(Xv)

    selected: list[int] = []
    history: list[tuple[int, float]] = []
    remaining = list(range(X.shape[1]))
    for _ in range(min(k_max, X.shape[1])):
        best_j = -1
        best_score = -1.0
        for j in remaining:
            cols = selected + [j]
            model = LogisticRegression(max_iter=500, solver="lbfgs", random_state=seed)
            model.fit(Xt_s[:, cols], yt)
            score = float(balanced_accuracy_score(yv, model.predict(Xv_s[:, cols])))
            if score > best_score + 1e-12:
                best_score, best_j = score, j
        selected.append(best_j)
        remaining.remove(best_j)
        history.append((best_j + 1, best_score))

    tail = [item for item in auc_fallback if item - 1 not in selected]
    order = [j + 1 for j in selected] + tail
    return order, history


def build_orders(sp, seed: int) -> dict[str, list[int]]:
    X, y, g = sp.X_tr, sp.y_tr, sp.groups[sp.tr]
    auc = rank_items_by_auc(X, y)
    l1, _, _ = l1_order_train_cv(X, y, g, seed)
    greedy, _ = greedy_order_inner(X, y, g, seed, auc_fallback=auc)
    return {"auc": auc, "l1": l1, "greedy": greedy}
