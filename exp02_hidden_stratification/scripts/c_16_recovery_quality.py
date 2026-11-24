r"""EXP-02C 稳健性 C：挽回的"质量"——挽回的是不是我们真正想找的那批人。

三问（对应任务原文）
--------------------
C1 被挽回者的**阳性模式构成**（G3/G5/G6/G7/G2）与各群体占比；
C2 挽回**一个 G3** 比挽回一个 G7 需要多问几题（按群体的"每挽回一人所需追加题量"）；
C3 有没有"挽回到一半又反转"（`p` 轨迹先越过阈值后又落回）的案例，数量多少。

补充质量判据：被挽回者与未被挽回者的 `flip_distance`（R6 精确 MILP；阳性=至少降多少分
才能让三个条件全部失效）中位数——如果被挽回者普遍**更远离边界**（本来更容易识别），
那"漏报可被挽回"的价值要打折。

口径说明（避免把小样本当总体）
------------------------------
行键 `stratum`：
- `G2/G3/G5/G6/G7`：该组**阳性**子群（互不重叠，合计 = 池内阳性）；
- `ALL_POS`：池内全部阳性（分母 = 阳性数，不是池规模）；
- `POOL_NEG`：池内**阴性**（只用于新增误报参考，`recovered` 恒为 0/NaN）。

产出
----
`outputs/c_robust/c_robust_recovery_composition.csv`（聚合；无逐人字段）
`outputs/c_robust/RECOVERY_QUALITY.md`（三问答案）
逐人信息：只写 `outputs/_traces/c_robust/`（不入库）

运行
----
    $env:PYTHONPATH = "exp01_intrinsic\src;exp02_hidden_stratification\src"
    python exp02_hidden_stratification/scripts/c_16_recovery_quality.py
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import c_lib as L  # noqa: E402
import c_robust_lib as R  # noqa: E402

from exp02 import config as C  # noqa: E402
from exp02 import data as D  # noqa: E402
from exp02 import evaluate as V  # noqa: E402
from exp02 import policies as P  # noqa: E402

TAU, KMIN = 0.5, 5
ARMS_C = (L.ARM_CONTINUE, L.ARM_FIXED, L.ARM_RISK, L.ARM_RULE, L.ARM_SELECTIVE,
          L.ARM_SEVERITY)
LS = (5, 10)
GROUPS = ("G2", "G3", "G5", "G6", "G7")


def masks(y, grp, stratum):
    """返回 (正性子群掩码, 是否阳性口径)。"""
    if stratum == "ALL_POS":
        return (y == 1), True
    if stratum == "POOL_NEG":
        return (y == 0), False
    return (y == 1) & (grp == stratum), True


def main() -> int:
    warnings.filterwarnings("ignore", message="All-NaN slice encountered")
    warnings.filterwarnings("ignore", message="Mean of empty slice")
    t0 = time.time()
    C.ensure_dirs()
    R.ensure_dirs()
    ds = L.load_dataset()
    strata = D.build_strata(ds)
    base_probe = L.build_base_probe(ds)
    hard_probe = L.build_hard_probe(ds, strata)
    fixed_order, _ = L.build_fixed_review_order(ds)

    cfg = R.run_config(ds, strata, base_probe, hard_probe, fixed_order,
                       label=f"tau{TAU}_k{KMIN}", tau=TAU, kmin=KMIN)
    env, pool = cfg["env"], cfg["pool"]
    y, grp, n = cfg["y"], cfg["grp"], cfg["n"]
    fd = strata["flip_distance"].to_numpy(float)[pool.rows]
    near = strata["hard_near_boundary"].to_numpy(bool)[pool.rows]

    # ==================================================================
    # C1 + C2：构成与单位成本
    # ==================================================================
    rows: list[dict] = []
    for arm in ARMS_C:
        for l in LS:
            pf, depth = R.p_final_for(cfg, arm, l)
            pred = (pf >= TAU).astype(int)
            rec = (y == 1) & (pred == 1)
            fp = (y == 0) & (pred == 1)
            n_rec_all = int(rec.sum())
            for stratum in GROUPS + ("ALL_POS", "POOL_NEG"):
                m, is_pos = masks(y, grp, stratum)
                if not m.any():
                    continue
                n_units = int(m.sum())
                n_rec = int(rec[m].sum()) if is_pos else 0
                n_fp = int(fp[m].sum()) if not is_pos else 0
                added = int(depth[m].sum())
                rec_mask = m & rec
                fd_rec = fd[rec_mask] if rec_mask.any() else np.array([np.nan])
                fd_not = fd[m & (~rec) & (y == 1)] if (m & (~rec) & (y == 1)).any() \
                    else np.array([np.nan])
                rows.append({
                    "block": "composition", "info_scope": L.INFO_SCOPE,
                    "arm": arm, "L": int(l), "stratum": stratum,
                    "N_units": n_units,
                    "positives": n_units if is_pos else 0,
                    "recovered": n_rec, "new_fp": n_fp,
                    "recall": V.safe_ratio(n_rec, n_units) if is_pos else np.nan,
                    "gate_recall": V.n_gate(n_units if is_pos else 0),
                    "gate_records": V.n_gate(n_units),
                    "added_items_group": added,
                    "items_per_recovered_group": V.safe_ratio(added, n_rec),
                    "fd_median_recovered": float(np.nanmedian(fd_rec)) if rec_mask.any()
                    else np.nan,
                    "fd_median_not_recovered": float(np.nanmedian(fd_not)),
                    "near_boundary_share_recovered": float(np.nanmean(near[rec_mask]))
                    if rec_mask.any() else np.nan,
                    "note": ("added_items_group=该子群实际被追加的题量合计；"
                             "items_per_recovered_group=题量/该子群挽回数（0 挽回为 NaN）；"
                             "POOL_NEG 行只用于误报参考"),
                })
            if l == LS[0]:
                pass
    # 构成占比（只对阳性子群，分母 = 该臂该 L 的挽回总数）
    comp = pd.DataFrame(rows)
    pos_only = comp["stratum"].isin(GROUPS)
    comp["share_of_all_recovered"] = np.nan
    for (arm, l), idx in comp.groupby(["arm", "L"]).groups.items():
        total = int(comp.loc[idx][comp.loc[idx, "stratum"] == "ALL_POS"]["recovered"].iloc[0])
        comp.loc[idx, "share_of_all_recovered"] = [
            V.safe_ratio(int(comp.loc[i, "recovered"]), total) if pos_only.loc[i] else np.nan
            for i in idx
        ]

    # ==================================================================
    # C3：反转（先越过阈值后又落回），从判阴快照出发继续 35 题
    # ==================================================================
    horizon = 35
    flip_rows: list[dict] = []
    for arm in (L.ARM_CONTINUE, L.ARM_FIXED, L.ARM_RISK):
        st = pool.state.copy()
        pp = np.full((n, horizon + 1), np.nan)
        pp[:, 0] = base_probe.predict_obs(env.observe(st))
        if arm == L.ARM_CONTINUE:
            pol = P.build(cfg["baseline"], ds=ds, probe=base_probe, seed=L.SEED)
            for k in range(horizon):
                obs = env.observe(st)
                env.step(st, np.asarray(pol.next_item(obs)).ravel())
                pp[:, k + 1] = base_probe.predict_obs(env.observe(st))
        elif arm == L.ARM_FIXED:
            for k in range(horizon):
                obs = env.observe(st)
                env.step(st, L.pick_first_unanswered_in_order(fixed_order, obs))
                pp[:, k + 1] = base_probe.predict_obs(env.observe(st))
        else:
            for k in range(horizon):
                obs = env.observe(st)
                item, _ = L.pick_by_value(base_probe, obs, mode="risk", risk_probe=hard_probe)
                env.step(st, item)
                pp[:, k + 1] = base_probe.predict_obs(env.observe(st))

        up = pp[:, 1:] >= TAU
        ever_up = up.any(axis=1)
        final_up = pp[:, horizon] >= TAU
        up_at_10 = pp[:, min(10, horizon)] >= TAU
        for stratum in GROUPS + ("ALL_POS", "POOL_NEG"):
            m, is_pos = masks(y, grp, stratum)
            if not m.any():
                continue
            n_units = int(m.sum())
            crossed = int((m & ever_up).sum())
            reversed_ = int((m & ever_up & (~final_up)).sum())
            if is_pos:
                rec_final = int((m & final_up).sum())
                rec10 = int((m & up_at_10).sum())
                rev10 = int((m & up_at_10 & (~final_up)).sum())
                n_fp_final = 0
            else:
                rec_final, rec10, rev10 = 0, 0, 0
                n_fp_final = int((m & final_up).sum())
            flip_rows.append({
                "block": "flipback", "info_scope": L.INFO_SCOPE,
                "arm": arm, "L": int(horizon), "stratum": stratum,
                "N_units": n_units,
                "positives": n_units if is_pos else 0,
                "recovered": rec_final, "new_fp": n_fp_final,
                "recall": V.safe_ratio(rec_final, n_units) if is_pos else np.nan,
                "gate_recall": V.n_gate(n_units if is_pos else 0),
                "gate_records": V.n_gate(n_units),
                "added_items_group": np.nan, "items_per_recovered_group": np.nan,
                "fd_median_recovered": np.nan, "fd_median_not_recovered": np.nan,
                "near_boundary_share_recovered": np.nan,
                "share_of_all_recovered": np.nan,
                "ever_crossed_up": crossed,
                "reversed_by_horizon": reversed_,
                "reversal_rate_given_crossed": V.safe_ratio(reversed_, crossed),
                "recovered_at_L10": rec10,
                "reversed_after_L10": rev10,
                "note": (f"从判阴快照按该臂机制继续 {horizon} 题；"
                         "reversed_by_horizon=曾越过阈值但最终落回的人数；"
                         "POOL_NEG 行的 recovered 无意义，new_fp 才是误报数"),
            })
        print(f"[flipback:{arm}] 阳性曾越过={int((ever_up & (y == 1)).sum())} "
              f"阳性最终判阳={int((final_up & (y == 1)).sum())} "
              f"反转={int((ever_up & (~final_up) & (y == 1)).sum())} "
              f"阴性误报={int((final_up & (y == 0)).sum())}（{time.time() - t0:.0f}s）")

    flip = pd.DataFrame(flip_rows)
    out = pd.concat([comp, flip], ignore_index=True)
    # 亚组骨架别名（OUTPUT_CONVENTIONS §3：group / N / positives / recall 必须齐）
    out["group"] = out["stratum"]
    out["N"] = out["N_units"]
    ordered = ["block", "info_scope", "arm", "L", "stratum", "group", "N", "N_units",
               "positives", "recovered", "new_fp", "share_of_all_recovered", "recall",
               "gate_recall", "gate_records", "added_items_group",
               "items_per_recovered_group", "fd_median_recovered", "fd_median_not_recovered",
               "near_boundary_share_recovered", "ever_crossed_up", "reversed_by_horizon",
               "reversal_rate_given_crossed", "recovered_at_L10", "reversed_after_L10", "note"]
    out = out.reindex(columns=ordered)
    out.to_csv(R.ROBUST_DIR / "c_robust_recovery_composition.csv", index=False,
               encoding="utf-8-sig")
    print(f"[ok] c_robust_recovery_composition.csv: {len(out)} 行")

    pd.DataFrame({"pool_n": [n], "pool_pos": [int(y.sum())]}).to_csv(
        C.assert_private_path(R.ROBUST_TRACE / "composition_meta.csv"), index=False)
    print(f"[完成] 用时 {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
