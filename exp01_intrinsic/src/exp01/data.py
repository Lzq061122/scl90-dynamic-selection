"""只读数据入口：复用 p3c 冻结实现，附缓存与派生量。

对外接口
--------
`get_dataset(seed=SPLIT_SEED, cache=True)` -> Dataset
    Dataset 字段：X (n,90) int8、y、c1/c2/c3、total、pst、factor_means、
    max_factor_mean、group_code、group_name、split、record_id、pattern_hash、
    pattern_size、margins。

`get_frame(...)` -> pandas.DataFrame（只含索引与派生量，不含 90 题答案）

注意：本模块永远不修改 `analysis_ready.csv`。
"""

from __future__ import annotations

import hashlib
import sys
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from .config import (
    ANALYSIS_READY,
    ANALYSIS_READY_SHA256,
    CACHE_DIR,
    EXPECTED_ROWS,
    GROUP_NAMES,
    N_ITEMS,
    P3C_SRC,
    SPLIT_FRACTIONS,
    SPLIT_SEED,
)

if str(P3C_SRC) not in sys.path:            # 只读复用上一轮冻结实现
    sys.path.insert(0, str(P3C_SRC))

from p3c import data as p3data            # noqa: E402
from p3c.config import FACTOR_ITEMS, MAIN_FACTORS  # noqa: E402,F401  (re-export)


@dataclass(frozen=True)
class Dataset:
    X: np.ndarray                # (n, 90) int8, 0..4
    y: np.ndarray                # (n,) int8 R0 总体阳性
    c1: np.ndarray
    c2: np.ndarray
    c3: np.ndarray
    total: np.ndarray
    pst: np.ndarray
    factor_means: np.ndarray     # (n, 9) 0..4 均分
    max_factor_mean: np.ndarray
    group_code: np.ndarray       # (n,) int8 0..7
    group_name: np.ndarray       # (n,) object 'G0'..'G7'
    split: np.ndarray            # (n,) object 'train'/'val'/'test'
    record_id: np.ndarray
    pattern_hash: np.ndarray
    pattern_size: np.ndarray
    margins: np.ndarray          # (n, 5) 见 compute_margins
    seed: int
    sha256_ok: bool

    def __len__(self) -> int:
        return int(self.X.shape[0])

    # --- 便捷子集 -------------------------------------------------------
    def idx(self, split: str | None = None, groups=None, positive=None) -> np.ndarray:
        m = np.ones(len(self), dtype=bool)
        if split is not None:
            m &= self.split == split
        if groups is not None:
            groups = (groups,) if isinstance(groups, str) else tuple(groups)
            m &= np.isin(self.group_name, groups)
        if positive is not None:
            m &= self.y == (1 if positive else 0)
        return np.where(m)[0]


MARGIN_COLUMNS = (
    "m1_total",            # total - 70        （>0 即 C1 成立）
    "m2_pst",              # pst - 43          （>0 即 C2 成立）
    "m3_factor",           # max_factor - 1.0  （>=0 即 C3 成立）
    "min_satisfied_margin",# 满足的条件里最小的标准化裕度；无满足条件为 nan
    "dist_to_boundary",    # 带符号的最近边界距离（正=已越过最近边界，0=正好压线，负=尚未越过）
)


def compute_margins(total, pst, max_factor_mean) -> np.ndarray:
    """三条件边界裕度（标准化到总体标准差，便于跨条件比较）。

    - m1/m2/m3 为原始单位（分）。
    - 标准化使用全样本 sd（常数尺度），只用于把三个条件放到同一量纲。
    - `min_satisfied_margin`：对已满足条件取 min(标准化裕度)，越大越"稳"。
      仅对阳性有意义；阴性为 nan。
    - `dist_to_boundary`：**带符号**的最近边界距离。
      对阳性记录 = min(已满足条件的标准化裕度)，>0 表示"越过最近那条阈值多少"，
      0 表示正好压线（如 total==70 或 max_factor==1.0），这是最不稳的阳性；
      对阴性记录 = max(全部标准化裕度)，恒 <0，表示"离最近阈值还差多少"。
      因此该列不能当"非负距离"读；跨群体比较时正负方向含义不同，报告须注明。
    """
    total = np.asarray(total, dtype=float)
    pst = np.asarray(pst, dtype=float)
    mf = np.asarray(max_factor_mean, dtype=float)

    m1 = total - 70.0
    m2 = pst - 43.0
    m3 = mf - 1.0

    sd1 = np.std(m1) or 1.0
    sd2 = np.std(m2) or 1.0
    sd3 = np.std(m3) or 1.0
    z1, z2, z3 = m1 / sd1, m2 / sd2, m3 / sd3

    sat1, sat2, sat3 = m1 >= 0, m2 > 0, m3 >= 0
    stack_z = np.column_stack([z1, z2, z3])
    stack_sat = np.column_stack([sat1, sat2, sat3])

    min_sat = np.where(
        stack_sat.any(axis=1),
        np.where(stack_sat, stack_z, np.inf).min(axis=1),
        np.nan,
    )
    # 距最近边界：全部条件都没满足时取最大的"未满足裕度"（越接近 0 越接近边界）
    dist = np.where(stack_sat.any(axis=1), min_sat, stack_z.max(axis=1))
    return np.column_stack([m1, m2, m3, min_sat, dist])


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _cache_path(seed: int):
    return CACHE_DIR / f"base_seed{seed}.npz"


def get_dataset(seed: int = SPLIT_SEED, cache: bool = True) -> Dataset:
    """加载数据 + 复现冻结划分。结果缓存到 outputs/cache（仅派生量，不含原始列改动）。"""
    sha = _sha256(ANALYSIS_READY)
    sha_ok = sha == ANALYSIS_READY_SHA256
    if not sha_ok:
        raise RuntimeError(
            f"analysis_ready.csv SHA256 与冻结记录不一致：{sha} != {ANALYSIS_READY_SHA256}"
        )

    ds = p3data.load_dataset(ANALYSIS_READY, verify_sha=False)
    if len(ds) != EXPECTED_ROWS:
        raise RuntimeError(f"行数 {len(ds)} != 冻结记录 {EXPECTED_ROWS}")

    split = p3data.frozen_split(ds.y, ds.frame["pattern_hash"].to_numpy(), seed, SPLIT_FRACTIONS)
    group_name = np.asarray([GROUP_NAMES[int(g)] for g in ds.group], dtype=object)
    margins = compute_margins(ds.total, ds.pst, ds.max_factor_mean)

    if cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path = _cache_path(seed)
        if not path.exists():
            np.savez_compressed(
                path,
                X=ds.X,
                y=ds.y,
                c1=ds.c1,
                c2=ds.c2,
                c3=ds.c3,
                total=ds.total,
                pst=ds.pst,
                max_factor_mean=ds.max_factor_mean,
                group=ds.group,
                split=split,
                record_id=ds.frame["record_id"].to_numpy(),
                pattern_hash=ds.frame["pattern_hash"].to_numpy().astype(str),
                pattern_size=ds.frame["pattern_group_size"].to_numpy(),
                margins=margins,
            )

    return Dataset(
        X=ds.X,
        y=ds.y,
        c1=ds.c1,
        c2=ds.c2,
        c3=ds.c3,
        total=ds.total,
        pst=ds.pst,
        factor_means=np.column_stack(
            [ds.X[:, np.asarray(FACTOR_ITEMS[n]) - 1].mean(axis=1) for n in MAIN_FACTORS]
        ),
        max_factor_mean=ds.max_factor_mean,
        group_code=ds.group,
        group_name=group_name,
        split=split,
        record_id=ds.frame["record_id"].to_numpy(),
        pattern_hash=ds.frame["pattern_hash"].to_numpy().astype(str),
        pattern_size=ds.frame["pattern_group_size"].to_numpy(),
        margins=margins,
        seed=seed,
        sha256_ok=sha_ok,
    )


def get_frame(seed: int = SPLIT_SEED) -> pd.DataFrame:
    """派生量表（不含 90 题答案列），供导出与检查。"""
    ds = get_dataset(seed)
    df = pd.DataFrame(
        {
            "record_id": ds.record_id,
            "pattern_hash": ds.pattern_hash,
            "pattern_size": ds.pattern_size,
            "split": ds.split,
            "group": ds.group_name,
            "y": ds.y,
            "c1": ds.c1,
            "c2": ds.c2,
            "c3": ds.c3,
            "total": ds.total,
            "pst": ds.pst,
            "max_factor_mean": ds.max_factor_mean,
        }
    )
    for j, name in enumerate(MARGIN_COLUMNS):
        df[name] = ds.margins[:, j]
    for j, name in enumerate(MAIN_FACTORS):
        df[f"fac_{name}"] = ds.factor_means[:, j]
    return df


@lru_cache(maxsize=8)
def item_factor_map() -> dict[int, str]:
    return {item: name for name, items in FACTOR_ITEMS.items() for item in items}


def dominant_factor(ds: Dataset) -> np.ndarray:
    """每条记录的 argmax 因子（C3 由它触发）。"""
    return np.asarray(MAIN_FACTORS, dtype=object)[np.argmax(ds.factor_means, axis=1)]


def sanity_report(seed: int = SPLIT_SEED) -> dict:
    """给所有成员用的自检：行数、SHA、分组、划分、边际。"""
    ds = get_dataset(seed)
    counts = {g: int((ds.group_name == g).sum()) for g in GROUP_NAMES}
    splits = {s: int((ds.split == s).sum()) for s in ("train", "val", "test")}
    return {
        "n": len(ds),
        "n_items": int(ds.X.shape[1]),
        "sha256_ok": bool(ds.sha256_ok),
        "item_range": [int(ds.X.min()), int(ds.X.max())],
        "group_counts": counts,
        "split_counts": splits,
        "positive_rate": float(ds.y.mean()),
        "group_positive_consistent": bool(
            np.array_equal((ds.group_code > 0).astype(np.int8), ds.y)
        ),
        "margins_finite_positive": bool(np.isfinite(ds.margins[ds.y == 1, 3]).all()),
        "seed": seed,
    }


if __name__ == "__main__":
    import json

    print(json.dumps(sanity_report(), ensure_ascii=False, indent=2))
