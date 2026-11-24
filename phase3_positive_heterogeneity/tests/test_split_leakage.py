"""数据划分防泄漏与历史划分复现测试。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parent
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(REPO / "src"))

from p3c import config as C  # noqa: E402
from p3c.data import frozen_split, load_dataset, split_indices, split_summary  # noqa: E402


@pytest.fixture(scope="module")
def ds():
    return load_dataset()


@pytest.fixture(scope="module")
def split(ds):
    return frozen_split(ds.y, ds.frame["pattern_hash"].to_numpy(), C.SPLIT_SEED)


def test_matches_frozen_implementation(ds, split):
    """与 `scl90ml.splits.stratified_group_split` 逐条一致。"""
    from scl90ml.splits import stratified_group_split

    ref = stratified_group_split(
        ds.y, ds.frame["pattern_hash"].to_numpy(), seed=C.SPLIT_SEED,
        fractions=(0.70, 0.15, 0.15),
    )
    assert np.array_equal(ref, split)


def test_no_pattern_leaks_across_splits(ds, split):
    groups = ds.frame.assign(split=split).groupby("pattern_hash")["split"].nunique()
    assert int(groups.gt(1).sum()) == 0


def test_split_sizes_match_history(ds, split):
    summ = split_summary(ds.frame, split).set_index("split")
    assert summ.loc["train", "n_records"] == 10060
    assert summ.loc["val", "n_records"] == 2156
    assert summ.loc["test", "n_records"] == 2155
    assert summ.loc["train", "n_positive"] == 4412
    assert summ.loc["val", "n_positive"] == 945
    assert summ.loc["test", "n_positive"] == 945


def test_test_ids_match_historical_artifact(ds, split):
    """测试集记录必须与 Phase 2 归档的逐样本预测完全一致（配对比较的前提）。"""
    import pandas as pd

    if not C.HIST_ERROR_FILE.exists():
        pytest.skip("historical artifact missing")
    hist = pd.read_csv(C.HIST_ERROR_FILE)
    te = split_indices(split)["test"]
    mine = set(ds.frame["record_id"].to_numpy()[te].tolist())
    assert mine == set(hist["record_id"].tolist())


def test_group_consistent_inside_pattern(ds):
    """同一作答模式必须对应同一标签与同一分组（否则分组划分会破坏分层）。"""
    by_pattern = ds.frame.groupby("pattern_hash").agg(
        n_labels=("y", "nunique"), n_groups=("group", "nunique")
    )
    assert by_pattern["n_labels"].max() == 1
    assert by_pattern["n_groups"].max() == 1


def test_other_seeds_also_grouped(ds):
    for seed in C.SEEDS[1:]:
        sp = frozen_split(ds.y, ds.frame["pattern_hash"].to_numpy(), seed)
        leak = ds.frame.assign(split=sp).groupby("pattern_hash")["split"].nunique()
        assert int(leak.gt(1).sum()) == 0
        assert abs((sp == "train").mean() - 0.70) < 0.01
