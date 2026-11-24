"""指标、区间、效应量与汇总一致性测试。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))

from p3c.metrics import (  # noqa: E402
    aggregate_seed_metrics,
    binary_metrics,
    check_seed_consistency,
    cluster_bootstrap,
    holm_adjust,
    item_stats,
    risk_comparison,
    subgroup_metrics,
    two_prop_test,
    wilson_ci,
)


def test_binary_metrics_basic():
    y = np.array([1, 1, 1, 0, 0, 0])
    pred = np.array([1, 0, 0, 0, 1, 0])
    m = binary_metrics(y, pred)
    assert m["tp"] == 1 and m["fn"] == 2 and m["fp"] == 1 and m["tn"] == 2
    assert m["recall"] == pytest.approx(1 / 3)
    assert m["specificity"] == pytest.approx(2 / 3)


def test_wilson_ci_bounds():
    lo, hi = wilson_ci(0, 20)
    assert lo == 0.0 and 0 < hi < 1
    lo, hi = wilson_ci(20, 20)
    assert hi == 1.0 and 0 < lo < 1
    lo, hi = wilson_ci(0, 0)
    assert np.isnan(lo) and np.isnan(hi)


def test_subgroup_metrics_handles_empty_and_small_groups():
    rng = np.random.default_rng(0)
    n = 200
    y = rng.integers(0, 2, n)
    pred = rng.integers(0, 2, n)
    cost = rng.integers(1, 10, n)
    reason = rng.integers(0, 4, n)
    group = np.zeros(n, dtype=int)
    group[:50] = 3
    group[50:60] = 2
    # G1/G4 观测为 0：必须不报错，且 recall 为 NaN
    tab = subgroup_metrics(y, pred, cost, reason, group)
    assert set(tab["subgroup"]) >= {"G0", "G2", "G3", "S1", "S2", "S3"}
    empty = tab[tab["subgroup"] == "G1"].iloc[0]
    assert empty["N"] == 0
    assert np.isnan(empty["recall"])
    g3 = tab[tab["subgroup"] == "G3"].iloc[0]
    assert g3["N"] == 50
    assert g3["positives"] == g3["TP"] + g3["FN"]


def test_subgroup_recall_matches_manual_count():
    y = np.array([1, 1, 1, 0, 1])
    pred = np.array([1, 0, 0, 0, 1])
    cost = np.array([3, 4, 5, 2, 6])
    reason = np.array([0, 3, 3, 2, 0])
    group = np.array([3, 3, 3, 0, 7])
    tab = subgroup_metrics(y, pred, cost, reason, group)
    g3 = tab[tab["subgroup"] == "G3"].iloc[0]
    assert g3["N"] == 3 and g3["TP"] == 1 and g3["FN"] == 2
    assert g3["recall"] == pytest.approx(1 / 3)
    assert g3["FN_early_stop"] == 2
    assert g3["early_negative_rate"] == pytest.approx(2 / 3)
    assert g3["median_items"] == 4


def test_risk_comparison_known_table():
    y = np.array([1] * 100 + [1] * 100)
    pred = np.array([1] * 90 + [0] * 10 + [1] * 95 + [0] * 5)
    group = np.array([3] * 100 + [7] * 100)
    df = risk_comparison(
        y, pred, group, [("G3 vs G7", group == 3, group == 7)]
    )
    row = df.iloc[0]
    assert row["fn_rate_A"] == pytest.approx(0.10)
    assert row["fn_rate_B"] == pytest.approx(0.05)
    assert row["risk_ratio"] == pytest.approx(2.0)
    assert row["risk_difference"] == pytest.approx(0.05)
    assert row["rd_ci_low"] < 0.05 < row["rd_ci_high"]
    assert 0 <= row["p_value"] <= 1


def test_risk_comparison_zero_events():
    y = np.array([1] * 50 + [1] * 50)
    pred = np.ones(100, dtype=int)
    group = np.array([3] * 50 + [7] * 50)
    df = risk_comparison(y, pred, group, [("x", group == 3, group == 7)])
    row = df.iloc[0]
    assert row["risk_ratio"] != row["risk_ratio"] or np.isinf(row["risk_ratio"]) or row["risk_ratio"] == 0
    assert row["risk_difference"] == 0


def test_holm_adjust_is_monotone_and_bounded():
    p = np.array([0.01, 0.04, 0.03, np.nan, 0.5])
    adj = holm_adjust(p)
    assert np.isnan(adj[3])
    assert adj[0] <= adj[2] <= adj[4]
    assert np.all((adj[~np.isnan(adj)] >= 0) & (adj[~np.isnan(adj)] <= 1))


def test_two_prop_test_small_sample_uses_fisher():
    out = two_prop_test(1, 10, 5, 10)
    assert out["test"] == "fisher"
    assert 0 <= out["p_value"] <= 1


def test_cluster_bootstrap_runs():
    rng = np.random.default_rng(0)
    n = 300
    y = rng.integers(0, 2, n)
    pred = rng.integers(0, 2, n)
    group = rng.choice([3, 7], n)
    clusters = np.array([f"c{i%40}" for i in range(n)])
    out = cluster_bootstrap(
        y, pred, group, clusters, group == 3, group == 7, reps=50, seed=1
    )
    assert out["n_clusters"] == 40
    assert out["reps_used"] > 0


def test_item_stats_quantiles():
    st = item_stats(np.arange(1, 101))
    assert st["mean_items"] == pytest.approx(50.5)
    assert st["median_items"] == pytest.approx(50.5)
    assert st["p90_items"] == pytest.approx(np.percentile(np.arange(1, 101), 90))


def test_aggregate_seed_metrics_and_consistency():
    rows = []
    for seed in (1, 2, 3):
        for sub in ("S1", "S3"):
            rows.append(
                {
                    "method": "m",
                    "subgroup": sub,
                    "seed": seed,
                    "recall": 0.9 - 0.1 * seed if sub == "S1" else 0.99,
                    "FNR": float(seed) / 100,
                    "mean_items": 5.0,
                    "median_items": 5.0,
                    "p90_items": 9.0,
                    "early_negative_rate": 0.1,
                }
            )
    df = pd.DataFrame(rows)
    agg = aggregate_seed_metrics(df)
    s1 = agg[agg["subgroup"] == "S1"].iloc[0]
    assert s1["recall_mean"] == pytest.approx(np.mean([0.8, 0.7, 0.6]))
    assert s1["recall_count"] == 3
    chk = check_seed_consistency(df)
    assert (chk["n_seeds"] == 3).all()
    assert not chk["has_nan"].any()
