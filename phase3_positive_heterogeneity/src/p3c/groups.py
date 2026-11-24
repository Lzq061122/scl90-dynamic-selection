"""分组可达性、聚合组与重复模式影响。

本模块只做逻辑与计数，不依赖任何模型，便于单独测试。

可达性采用“显式构造 + 自校验”：
对每个组合给出一份 90 题 0–4 整数答卷（witness），再用冻结的 R0 判定函数
重算 C1/C2/C3，验证结果等于目标组合。这比口头推理强：构造失败或判定不一致
都会被 `tests/test_labels_groups.py` 抓住。
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from .config import (
    AGG_GROUPS,
    FACTOR_ITEMS,
    FACTOR_SIZE,
    GROUP_BIT_TO_CODE,
    GROUP_CODE_TO_BITS,
    GROUP_LABELS,
    GROUP_NAMES,
    MAIN_FACTORS,
    N_ITEMS,
    OTHER_ITEMS,
)

COMBOS = tuple(range(8))
POSITIVE_COMBOS = tuple(range(1, 8))


def group_name(code: int) -> str:
    return GROUP_NAMES[int(code)]


def aggregate_group(codes: np.ndarray) -> np.ndarray:
    """把 G1..G7 映射到 S1/S2/S3；G0 为空串。"""
    codes = np.asarray(codes)
    out = np.empty(codes.shape, dtype=object)
    out[:] = ""
    for name, members in AGG_GROUPS.items():
        member_codes = [int(m[1:]) for m in members]
        out[np.isin(codes, member_codes)] = name
    return out


# --------------------------------------------------------------------------
# 可达性：显式见证答卷
# --------------------------------------------------------------------------
def _blank() -> np.ndarray:
    return np.zeros(N_ITEMS, dtype=np.int8)


def _set_items(vec: np.ndarray, items, value: int) -> None:
    for item in items:
        vec[int(item) - 1] = value


def witness_for(code: int) -> np.ndarray:
    """构造满足组合 `code` 的一份 90 题答卷。

    构造思路（v 为常数值，n 为非零题数）：
      G0 全零；
      G1 需要“总分≥70 但阳性题数≤43 且无因子均分≥1”——只能依靠少数极高
         分题，且每个因子都不能被填满（k*v < 因子题数）；
      G2 用大量 1 分题把 PST 推过 43，同时每个因子留一个 0 使因子均分 <1，
         总分 = PST <70；
      G3 只把一个因子填到均分 1.0；
      其余组按需叠加。
    """
    vec = _blank()
    if code == 0:
        return vec

    if code == 1:  # 仅 C1
        # 每个因子可放的最大 4 分题数 = ceil(s/4)-1
        for name in MAIN_FACTORS:
            s = FACTOR_SIZE[name]
            k = int(np.ceil(s / 4)) - 1
            _set_items(vec, FACTOR_ITEMS[name][:k], 4)
        _set_items(vec, OTHER_ITEMS[:2], 3)
        return vec

    if code == 2:  # 仅 C2
        # 50 个 1 分题，每个因子至少留一个 0（因子均分 <1）
        picks: list[int] = []
        for name in MAIN_FACTORS:
            items = FACTOR_ITEMS[name]
            picks.extend(items[: len(items) - 1])  # 故意漏掉最后 1 题
        picks.extend(OTHER_ITEMS)
        picks = picks[:50]
        _set_items(vec, picks, 1)
        return vec

    if code == 3:  # 仅 C3
        _set_items(vec, FACTOR_ITEMS["depression"], 1)  # 均分恰为 1.0
        return vec

    if code == 4:  # C1+C2，无 C3
        picks = []
        for name in MAIN_FACTORS:
            items = FACTOR_ITEMS[name]
            picks.extend(items[: len(items) - 1])
        picks.extend(OTHER_ITEMS)
        _set_items(vec, picks[:70], 1)  # 总分 = PST = 70
        return vec

    if code == 5:  # C1+C3，无 C2
        _set_items(vec, FACTOR_ITEMS["depression"], 2)  # 13*2 = 26
        rest = [i for i in range(1, N_ITEMS + 1) if i not in set(FACTOR_ITEMS["depression"])]
        _set_items(vec, rest[:11], 4)  # +44 = 70，PST = 24
        return vec

    if code == 6:  # C2+C3，无 C1
        _set_items(vec, FACTOR_ITEMS["depression"], 1)  # C3 成立
        rest = [i for i in range(1, N_ITEMS + 1) if i not in set(FACTOR_ITEMS["depression"])]
        _set_items(vec, rest[:31], 1)  # PST = 44，总分 44
        return vec

    if code == 7:  # 三项全满足
        _set_items(vec, range(1, N_ITEMS + 1), 1)  # 90 个 1 分题：总分 90，PST 90
        return vec

    raise ValueError(f"invalid combo code: {code}")


def reachability_analysis(compute_components=None) -> pd.DataFrame:
    """对 8 个组合给出可达性、见证答卷摘要与规则解释。"""
    if compute_components is None:  # 延迟导入，避免循环
        from .data import compute_components as _cc

        compute_components = _cc

    rows = []
    table = np.asarray(GROUP_BIT_TO_CODE, dtype=np.int8)
    for code in COMBOS:
        vec = witness_for(code)
        comp = compute_components(vec[None, :])
        bit = int(comp["c1"][0]) * 4 + int(comp["c2"][0]) * 2 + int(comp["c3"][0])
        got = int(table[bit])
        want_c1, want_c2, want_c3 = GROUP_CODE_TO_BITS[code]
        rows.append(
            {
                "group": GROUP_NAMES[code],
                "c1": want_c1,
                "c2": want_c2,
                "c3": want_c3,
                "logically_reachable": bool(got == code),
                "witness_total": int(comp["total"][0]),
                "witness_pst": int(comp["pst"][0]),
                "witness_max_factor_mean": float(comp["max_factor_mean"][0]),
                "witness_recomputed_group": GROUP_NAMES[got],
            }
        )
    return pd.DataFrame(rows)


def reachability_notes() -> pd.DataFrame:
    """规则层面的解释（与见证答卷一一对应）。"""
    notes = {
        "G0": "全零答卷：三项条件全不满足。",
        "G1": (
            "可达但需要极端的症状集中：总分≥70 只能由少数 4 分题贡献，"
            "且任一因子都不能被填满（k*4 < 因子题数），因此阳性题数必然远低于 43、"
            "因子均分必然 <1。真实作答分布下这类形态极其罕见。"
        ),
        "G2": (
            "可达：大量 1 分题可把 PST 推过 43，但只要每个因子留一个未作答位，"
            "因子均分就严格 <1；总分 = PST < 70，故不触发 C1。"
        ),
        "G3": "可达且最常见：单一因子均分达到 1.0（该因子全部题目均≥1 分），总分与 PST 都低。",
        "G4": "可达：PST≥44 且总分≥70 可由 70 个 1 分题同时满足，只要每个因子留一个 0。",
        "G5": "可达：一个因子整体 2 分即可满足 C3，其余高 4 分题把总分推过 70，PST 仍 ≤43。",
        "G6": "可达：PST>43 且 C3 成立，但全部取 1 分使总分 <70。",
        "G7": "可达：90 个 1 分题同时满足三项。",
    }
    return pd.DataFrame(
        [{"group": k, "rule_note": v} for k, v in notes.items()]
    )


# --------------------------------------------------------------------------
# 分布与覆盖
# --------------------------------------------------------------------------
def verify_partition(codes: np.ndarray, y: np.ndarray) -> dict:
    """校验互斥性、完整覆盖与 R0 阳性一致性。"""
    codes = np.asarray(codes)
    y = np.asarray(y).astype(np.int8)
    union_positive = np.isin(codes, POSITIVE_COMBOS).astype(np.int8)
    return {
        "n_records": int(codes.size),
        "sum_group_counts": int(sum(int((codes == c).sum()) for c in COMBOS)),
        "all_assigned": bool(np.all(np.isin(codes, COMBOS))),
        "positive_union_matches_y": bool(np.array_equal(union_positive, y)),
        "n_positive_union": int(union_positive.sum()),
        "n_y_positive": int(y.sum()),
        "n_g0": int((codes == 0).sum()),
        "n_positive_groups": int(union_positive.sum()),
    }


def group_distribution(codes: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    """各分组计数、占比、在阳性中的占比。"""
    codes = np.asarray(codes)
    y = np.asarray(y)
    n = int(codes.size)
    n_pos = int(y.sum())
    rows = []
    for code in COMBOS:
        cnt = int((codes == code).sum())
        want_c1, want_c2, want_c3 = GROUP_CODE_TO_BITS[code]
        rows.append(
            {
                "group": GROUP_NAMES[code],
                "label": GROUP_LABELS[GROUP_NAMES[code]],
                "c1": want_c1,
                "c2": want_c2,
                "c3": want_c3,
                "n": cnt,
                "share_of_all": cnt / n if n else float("nan"),
                "share_of_positive": (cnt / n_pos) if (n_pos and code > 0) else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def group_by_split(frame: pd.DataFrame, split: np.ndarray) -> pd.DataFrame:
    rows = []
    for code in COMBOS:
        m = (frame["group"] == code).to_numpy()
        row = {"group": GROUP_NAMES[code], "n_total": int(m.sum())}
        for name in ("train", "val", "test"):
            row[f"n_{name}"] = int((m & (split == name)).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def duplicate_impact(frame: pd.DataFrame) -> pd.DataFrame:
    """重复答卷模式对各分组的影响。"""
    out = []
    for code in COMBOS:
        part = frame.loc[frame["group"] == code]
        if part.empty:
            out.append(
                {
                    "group": GROUP_NAMES[code],
                    "n_records": 0,
                    "n_unique_patterns": 0,
                    "n_duplicate_groups": 0,
                    "n_records_in_dup_groups": 0,
                    "max_group_size": 0,
                    "n_after_dedup": 0,
                }
            )
            continue
        vc = part["pattern_hash"].value_counts()
        out.append(
            {
                "group": GROUP_NAMES[code],
                "n_records": int(len(part)),
                "n_unique_patterns": int(vc.size),
                "n_duplicate_groups": int((vc > 1).sum()),
                "n_records_in_dup_groups": int(vc[vc > 1].sum()),
                "max_group_size": int(vc.max()),
                "n_after_dedup": int(vc.size),
            }
        )
    return pd.DataFrame(out)


def components_overlap(c1: np.ndarray, c2: np.ndarray, c3: np.ndarray) -> pd.DataFrame:
    """三项判定条件的重叠结构（UpSet 式计数）。"""
    c1 = np.asarray(c1).astype(bool)
    c2 = np.asarray(c2).astype(bool)
    c3 = np.asarray(c3).astype(bool)
    table = np.asarray(GROUP_BIT_TO_CODE, dtype=np.int8)
    rows = []
    for bit in range(8):
        b1, b2, b3 = bool(bit // 4), bool((bit % 4) // 2), bool(bit % 2)
        m = (c1 == b1) & (c2 == b2) & (c3 == b3)
        combo = "".join(["C1" if b1 else "", "C2" if b2 else "", "C3" if b3 else ""])
        rows.append(
            {
                "combination": combo or "none",
                "group": GROUP_NAMES[int(table[bit])],
                "n": int(m.sum()),
            }
        )
    return pd.DataFrame(rows)


def pairwise_component_counts(c1: np.ndarray, c2: np.ndarray, c3: np.ndarray) -> pd.DataFrame:
    """单项与两两条件的命中计数，用来描述重叠关系。"""
    c1 = np.asarray(c1).astype(bool)
    c2 = np.asarray(c2).astype(bool)
    c3 = np.asarray(c3).astype(bool)
    rows = [
        {"term": "C1 总分≥70", "n": int(c1.sum())},
        {"term": "C2 阳性题数>43", "n": int(c2.sum())},
        {"term": "C3 最大因子均分≥1", "n": int(c3.sum())},
        {"term": "C1&C2", "n": int((c1 & c2).sum())},
        {"term": "C1&C3", "n": int((c1 & c3).sum())},
        {"term": "C2&C3", "n": int((c2 & c3).sum())},
        {"term": "C1&C2&C3", "n": int((c1 & c2 & c3).sum())},
        {"term": "C1|C2|C3 (R0 阳性)", "n": int((c1 | c2 | c3).sum())},
    ]
    return pd.DataFrame(rows)
