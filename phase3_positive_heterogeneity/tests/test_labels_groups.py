"""标签、分组与可达性测试。

覆盖任务书第九节要求的：
- R0 标签与亚组划分一致性；
- 亚组互斥性与完整覆盖；
- 阈值边界条件。
"""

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
from p3c import groups as G  # noqa: E402
from p3c.data import compute_components, group_codes, load_dataset  # noqa: E402


@pytest.fixture(scope="module")
def ds():
    return load_dataset()


def test_config_matches_frozen_scl90ml():
    """配置里的冻结口径必须与 Phase 1 的 scl90ml.config 逐字一致。"""
    import scl90ml.config as S

    assert C.N_ITEMS == S.N_ITEMS
    assert C.C1_TOTAL_THRESHOLD == S.C1_TOTAL_THRESHOLD
    assert C.C2_PST_THRESHOLD == S.C2_PST_THRESHOLD
    assert C.C3_FACTOR_THRESHOLD == S.C3_FACTOR_THRESHOLD
    assert C.MAIN_FACTORS == S.MAIN_FACTORS
    assert C.FACTOR_ITEMS == S.FACTOR_ITEMS
    assert C.SPLIT_FRACTIONS == (S.TRAIN_FRAC, S.VAL_FRAC, 0.15)


def test_r0_components_match_frozen_implementation(ds):
    """与 `scl90ml.data.compute_r0_labels` 逐位对拍。"""
    from scl90ml.data import compute_r0_labels

    ref = compute_r0_labels(ds.X.astype(np.int64))
    assert np.array_equal(ref["y"].astype(np.int8), ds.y)
    assert np.array_equal(ref["c1"].astype(np.int8), ds.c1)
    assert np.array_equal(ref["c2"].astype(np.int8), ds.c2)
    assert np.array_equal(ref["c3"].astype(np.int8), ds.c3)
    assert np.allclose(ref["max_factor_mean"], ds.max_factor_mean)


def test_group_mapping_matches_task_table(ds):
    """位组合到 G0..G7 的映射必须与任务书表 1 一致（不是二进制编号）。"""
    assert C.GROUP_BIT_TO_CODE == (0, 3, 2, 6, 1, 5, 4, 7)
    for bit, code in enumerate(C.GROUP_BIT_TO_CODE):
        c1, c2, c3 = bit // 4, (bit % 4) // 2, bit % 2
        assert C.GROUP_CODE_TO_BITS[code] == (c1, c2, c3)
        got = group_codes(np.array([c1]), np.array([c2]), np.array([c3]))[0]
        assert int(got) == code


def test_partition_exclusive_and_complete(ds):
    part = G.verify_partition(ds.group, ds.y)
    assert part["all_assigned"]
    assert part["sum_group_counts"] == part["n_records"] == len(ds)
    assert part["positive_union_matches_y"]
    assert part["n_positive_union"] == part["n_y_positive"] == int(ds.y.sum())


def test_aggregate_groups(ds):
    agg = G.aggregate_group(ds.group)
    pos = ds.group > 0
    assert set(agg[pos]) == {"S1", "S2", "S3"}
    assert set(agg[~pos]) == {""}
    sizes = {k: int((agg == k).sum()) for k in ("S1", "S2", "S3")}
    assert sum(sizes.values()) == int(pos.sum())
    # S1 只含单条件组，S2 只含双条件组，S3 只含三项全满足
    for code, members in ((1, "S1"), (2, "S1"), (3, "S1"), (4, "S2"), (5, "S2"), (6, "S2"), (7, "S3")):
        assert G.aggregate_group(np.array([code]))[0] == members


def test_reachability_witnesses_selfconsistent():
    reach = G.reachability_analysis()
    assert len(reach) == 8
    assert reach["logically_reachable"].all(), reach
    assert (reach["witness_recomputed_group"] == reach["group"]).all()


def test_observed_group_counts(ds):
    counts = {int(c): int((ds.group == c).sum()) for c in range(8)}
    assert counts[0] == 8069
    assert counts[1] == 0   # 仅 C1：逻辑可达但观测为 0
    assert counts[2] == 84
    assert counts[3] == 2839
    assert counts[4] == 0   # C1+C2 且无 C3：逻辑可达但观测为 0
    assert counts[5] == 409
    assert counts[6] == 471
    assert counts[7] == 2499


def test_threshold_boundaries():
    """三条规则的边界必须严格按冻结符号执行（>= 与 >）。"""
    vec = np.zeros((1, 90), dtype=np.int8)
    # C1 边界：总分 70 满足，69 不满足
    v69 = vec.copy(); v69[0, :69] = 1
    v70 = vec.copy(); v70[0, :70] = 1
    assert compute_components(v69)["c1"][0] == 0
    assert compute_components(v70)["c1"][0] == 1
    # C2 边界：PST 43 不满足，44 满足
    v43 = vec.copy(); v43[0, :43] = 1
    v44 = vec.copy(); v44[0, :44] = 1
    assert compute_components(v43)["c2"][0] == 0
    assert compute_components(v44)["c2"][0] == 1
    # C3 边界：因子均分恰为 1.0 满足（>= 1）
    fact = C.FACTOR_ITEMS["depression"]
    v = vec.copy(); v[0, np.asarray(fact) - 1] = 1
    comp = compute_components(v)
    assert comp["c3"][0] == 1
    assert comp["max_factor_mean"][0] == pytest.approx(1.0)


def test_all_zero_is_negative_but_missing_is_not_zero():
    """全零答卷判阴；但“未答”与“答 0”在标签层不可区分——记录该事实。"""
    zeros = np.zeros((1, 90), dtype=np.int8)
    comp = compute_components(zeros)
    assert comp["c1"][0] == 0 and comp["c2"][0] == 0 and comp["c3"][0] == 0
    assert comp["pst"][0] == 0
