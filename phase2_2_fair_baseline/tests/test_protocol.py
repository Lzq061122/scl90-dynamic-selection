"""Phase 2.2 协议的红灯测试。

这些测试锁死三条性质，任何一条被破坏都会让「公平对照」失效：
1. 外层划分按 pattern_hash 分组、同种子可复现；
2. 生成题序时绝不触碰 outer val / test；
3. 最终固定模型只在 outer train 上拟合，翻转 val 标签不改变 test 预测。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

P22_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = P22_ROOT.parent
sys.path.insert(0, str(P22_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "phase2_cost_sensitive" / "src"))
sys.path.insert(0, str(REPO_ROOT / "phase2_1_stop_audit" / "src"))


def _synthetic(n=480, seed=7):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 5, size=(n, 90)).astype(np.int64)
    # 让前 10 题与标签强相关，其余是噪声
    signal = X[:, :10].sum(axis=1)
    y = (signal >= np.percentile(signal, 60)).astype(np.int64)
    return X, y


def test_outer_split_is_deterministic_and_grouped():
    from p22.protocol import outer_split
    from scl90ml.data import pattern_hash

    X, y = _synthetic()
    groups = pattern_hash(X)
    a = outer_split(X, y, groups, seed=3)
    b = outer_split(X, y, groups, seed=3)

    assert np.array_equal(a.tr, b.tr) and np.array_equal(a.va, b.va) and np.array_equal(a.te, b.te)
    assert set(a.tr) & set(a.va) == set()
    assert set(a.tr) & set(a.te) == set()
    assert set(a.va) & set(a.te) == set()
    assert len(a.tr) + len(a.va) + len(a.te) == len(y)

    # 同组样本必须落在同一集合
    g = np.asarray(groups)
    for idx in (a.tr, a.va, a.te):
        seen = {}
        for i in idx:
            key = g[i]
            seen.setdefault(key, len(idx))
        # 组不在不同集合间分裂：检查每个组在三个集合中的出现次数只有一个非零
        for key in set(g[idx]):
            in_tr = int(np.isin(np.where(g == key)[0], a.tr).sum())
            in_va = int(np.isin(np.where(g == key)[0], a.va).sum())
            in_te = int(np.isin(np.where(g == key)[0], a.te).sum())
            assert (in_tr > 0) + (in_va > 0) + (in_te > 0) == 1


def test_orders_ignore_outer_val_and_test():
    """题序只能由 outer train 决定：扰动 val/test 后题序必须逐位相同。"""
    from p22.orders import build_orders
    from p22.protocol import outer_split
    from scl90ml.data import pattern_hash

    X, y = _synthetic(n=300, seed=11)
    groups = pattern_hash(X)
    sp = outer_split(X, y, groups, seed=5)

    base = build_orders(sp, seed=5)

    X2 = X.copy()
    y2 = y.copy()
    rng = np.random.default_rng(0)
    X2[sp.va] = rng.integers(0, 5, size=(len(sp.va), 90))
    X2[sp.te] = rng.integers(0, 5, size=(len(sp.te), 90))
    y2[sp.va] = 1 - y2[sp.va]
    y2[sp.te] = 1 - y2[sp.te]

    from p22.protocol import Split

    sp2 = Split(
        X=X2,
        y=y2,
        groups=groups,
        tr=sp.tr,
        va=sp.va,
        te=sp.te,
    )
    other = build_orders(sp2, seed=5)

    for name in ("auc", "l1", "greedy"):
        assert base[name] == other[name], f"{name} 题序被 val/test 污染"


def test_final_fixed_model_fits_train_only():
    """翻转 val 标签不得改变 test 预测：最终模型只吃 outer train。"""
    from p22.evaluate import fit_final_fixed
    from p22.protocol import outer_split
    from scl90ml.data import pattern_hash

    X, y = _synthetic(n=300, seed=13)
    groups = pattern_hash(X)
    sp = outer_split(X, y, groups, seed=9)
    order = list(range(1, 91))

    m1 = fit_final_fixed(sp, order, k=10)
    p1 = m1.predict_proba(sp.X[sp.te][:, :10])

    y2 = y.copy()
    y2[sp.va] = 1 - y2[sp.va]
    from p22.protocol import Split

    sp2 = Split(X=X, y=y2, groups=groups, tr=sp.tr, va=sp.va, te=sp.te)
    m2 = fit_final_fixed(sp2, order, k=10)
    p2 = m2.predict_proba(sp2.X[sp.te][:, :10])

    assert np.allclose(p1, p2)


def test_select_constrained_is_cheapest_then_highest_recall():
    from p22.evaluate import select_constrained

    rows = [
        {"cost_mean": 12.0, "recall": 0.96, "specificity": 0.82},
        {"cost_mean": 10.0, "recall": 0.95, "specificity": 0.81},
        {"cost_mean": 10.0, "recall": 0.97, "specificity": 0.80},
        {"cost_mean": 8.0, "recall": 0.90, "specificity": 0.90},   # 未达 0.95
        {"cost_mean": 7.0, "recall": 0.97, "specificity": 0.70},   # spec 不达标
    ]
    best = select_constrained(rows, recall_target=0.95, spec_floor=0.80)
    assert best["cost_mean"] == 10.0 and best["recall"] == 0.97

    assert select_constrained(rows, recall_target=0.99, spec_floor=0.80) is None


def test_fixed_and_dynamic_use_same_stop_grid():
    """F 与 D 的阈值网格必须来自同一常量，否则「停止语义相同」不成立。"""
    from p22.config import THR_GRID
    from p21.config import THR_GRID as P21_THR

    assert tuple(THR_GRID) == tuple(P21_THR)
