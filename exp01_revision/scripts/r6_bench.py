# -*- coding: utf-8 -*-
"""R6 性能与正确性快检：人工构造 + 小规模、测单条 MILP 耗时。"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "exp01_intrinsic" / "src"))
sys.path.insert(0, str(REPO / "exp01_revision" / "src"))

from exp01 import config, data  # noqa: E402
from p3c.config import FACTOR_ITEMS, MAIN_FACTORS  # noqa: E402
from exp01_revision.flip_distance import (  # noqa: E402
    flip_distance_negative,
    flip_distance_positive,
)

FACTOR_INDEX = [np.asarray(FACTOR_ITEMS[name], dtype=int) - 1 for name in MAIN_FACTORS]

ds = data.get_dataset()
print(f"ds: n={len(ds)}  factors={len(FACTOR_INDEX)}  "
      f"items_in_factors={sum(len(f) for f in FACTOR_INDEX)}")

# ---------------------------------------------------------------- 人工样本
# 1) 只有总分刚过线、因子全平：total=70 需降 1 到 69，但 C2/C3 也要失效
x = np.zeros(90)
x[:70] = 1.0                      # 70 个题各 1 分 -> total 70, pst 70, 每因子均分 ~0.78..1.4?
t = x.sum(); p = (x > 0).sum()
mf = max(x[f].mean() for f in FACTOR_INDEX)
print(f"[hand-1] total={t} pst={p} maxfac={mf:.3f}")
d, ok, kept = flip_distance_positive(x, FACTOR_INDEX)
print(f"         flip_distance={d} optimal={ok} kept={kept}")

# 2) 全 4 分的极端
x2 = np.full(90, 4.0)
d2, ok2, _ = flip_distance_positive(x2, FACTOR_INDEX)
print(f"[hand-2] 全4分 total=360 -> flip_distance={d2} optimal={ok2}")

# 3) 阴性：全零
x3 = np.zeros(90)
dn, path, feas = flip_distance_negative(x3, FACTOR_INDEX)
print(f"[hand-3] 全零阴性 -> d={dn} path={path} feasible={feas}  (期望 C1 路径 70)")

# ---------------------------------------------------------------- 单条耗时
pos = np.where(ds.y == 1)[0][:30]
t0 = time.time()
for i in pos:
    flip_distance_positive(ds.X[i], FACTOR_INDEX)
dt = (time.time() - t0) / len(pos)
print(f"[perf] 阳性 MILP 平均 {dt*1000:.1f} ms/条 -> 全量阳性 6302 条约 {dt*6302/60:.1f} 分钟")

neg = np.where(ds.y == 0)[0][:2000]
t0 = time.time()
for i in neg:
    flip_distance_negative(ds.X[i], FACTOR_INDEX)
dt2 = (time.time() - t0) / len(neg)
print(f"[perf] 阴性闭式平均 {dt2*1000:.3f} ms/条 -> 全量阴性 8069 条约 {dt2*8069:.1f} 秒")
