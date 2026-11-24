r"""t12 追加：复核 e02c 的 C6 公平版（`outputs/c/c_confound_c6_pairs.csv`）。

e02c 在收到 AUDIT_C 后新增了「同人数、同深度、同选题机制，只换"挑谁"的信号」的对照：
q 门槛改为在**每个基线自己的 calib 复核池**上取中位数（覆盖 50%），severity 门槛取同样人数。
本脚本用**我自己的 arm 实现**独立复算这张表的 8 格，核对：
  1. 两基线的 gate 值（0.512302 / 0.328038）与筛中人数（639 / 584）；
  2. 每人追加题量是否真的对齐（added_items_q == added_items_severity）；
  3. 挽回人数（64/96/118/144 vs 64/97/122/143；13/56/63/101 vs 13/56/64/106）；
  4. McNemar b/c 是否一致。

运行
----
    $env:PYTHONPATH = "exp01_intrinsic\src;exp02_hidden_stratification\src"
    $env:PYTHONIOENCODING = "utf-8"
    python exp02_hidden_stratification\scripts\x_c_verify_c6.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import c_lib as L  # noqa: E402
import x_c_audit as X  # noqa: E402  （复用我自己的 arm 实现）
from exp02 import config as C  # noqa: E402
from exp02 import data as D  # noqa: E402
from exp02 import env as E  # noqa: E402
from exp02 import evaluate as V  # noqa: E402

OUT = C.OUTPUT_DIR / "x_c"
TAU = L.STOP_TAU
BUDGETS = list(L.REVIEW_BUDGETS)
LMAX = max(BUDGETS)
T0 = time.time()


def log(m):
    print(f"[{time.time() - T0:6.1f}s] {m}", flush=True)


def main() -> int:
    ds = L.load_dataset()
    strata = D.build_strata(ds)
    base_probe = L.build_base_probe(ds)
    hard_probe = L.build_hard_probe(ds, strata)
    claimed = pd.read_csv(C.sub_dir("c") / "c_confound_c6_pairs.csv", encoding="utf-8-sig")
    rows = []
    for baseline in L.BASELINES:
        # ---- 1. 该基线自己的 calib 池 → q 中位数门槛 ----
        env_cal = E.SequentialEnv(ds, "train")
        cal_ids = env_cal.sample_ids(None, view="calib", seed=C.SPLIT_SEED)
        cal_pool, _ = L.build_pool(ds, env_cal, cal_ids, baseline, base_probe)
        q_cal = hard_probe.predict_obs(env_cal.observe(cal_pool.state))
        gate_my = float(np.quantile(q_cal, 1.0 - L.SELECTIVE_GATE_FRACTION))
        sub = claimed[claimed["baseline"] == baseline].iloc[0]
        log(f"[{baseline}] 我的 gate={gate_my:.6f} vs 报告 {sub['gate_value']:.6f}"
            f"（calib 池 n 我 {cal_pool.n} / 报告 {int(sub['calib_pool_n'])}）")

        # ---- 2. val 池 + 两个等人数掩码 ----
        pool = L.Pool.load(C.TRACE_DIR / "c_pool" /
                           f"pool_{C.REPORT_SPLIT}_{baseline}.npz", ds)
        y = ds.y[pool.rows].astype(int)
        env = E.SequentialEnv(ds, C.REPORT_SPLIT)
        obs0 = env.observe(pool.state)
        q0 = hard_probe.predict_obs(obs0)
        sev0 = L.observed_severity(obs0)
        mask_q = q0 >= gate_my
        mask_sev = L.topk_mask(sev0, int(mask_q.sum()))
        log(f"[{baseline}] 筛中人数 q={int(mask_q.sum())} / severity={int(mask_sev.sum())}"
            f"（报告 {int(sub['n_reviewed_q'])} / {int(sub['n_reviewed_severity'])}）")

        # ---- 3. 我的 arm 实现跑两臂 ----
        run_q = X.run_arm_mine(env, pool, base_probe, hard_probe, mask=mask_q, l_max=LMAX)
        run_sv = X.run_arm_mine(env, pool, base_probe, hard_probe, mask=mask_sev, l_max=LMAX)
        for l in BUDGETS:
            a = (y == 1) & (X.p_at(run_q, l) >= TAU)
            b = (y == 1) & (X.p_at(run_sv, l) >= TAU)
            mc = V.mcnemar_exact(np.ones(int((y == 1).sum()), int),
                                 a[y == 1].astype(int), b[y == 1].astype(int))
            crow = claimed[(claimed["baseline"] == baseline) & (claimed["L"] == l)].iloc[0]
            rows.append({
                "baseline": baseline, "L": l,
                "n_reviewed_mine": int(mask_q.sum()),
                "n_reviewed_claimed": int(crow["n_reviewed_q"]),
                "added_items_mine": int(run_q["depth"].sum()),
                "added_items_claimed": int(crow["added_items_q"]),
                "added_items_equal_between_arms": bool(
                    int(run_q["depth"].sum()) == int(run_sv["depth"].sum())),
                "recovered_q_mine": int(a.sum()), "recovered_q_claimed": int(crow["recovered_q"]),
                "recovered_sev_mine": int(b.sum()),
                "recovered_sev_claimed": int(crow["recovered_severity"]),
                "mcnemar_b_mine": mc["b"], "mcnemar_b_claimed": int(crow["mcnemar_b"]),
                "mcnemar_c_mine": mc["c"], "mcnemar_c_claimed": int(crow["mcnemar_c"]),
                "p_mine": mc["p_value"], "p_claimed": float(crow["p_value_recommended"]),
            })
            ok = (int(a.sum()) == int(crow["recovered_q"])
                  and int(b.sum()) == int(crow["recovered_severity"]))
            log(f"  L={l}: {int(a.sum())} vs {int(b.sum())}"
                f"（报告 {int(crow['recovered_q'])} vs {int(crow['recovered_severity'])}）"
                f" 题量 {int(run_q['depth'].sum())}/{int(run_sv['depth'].sum())}"
                f" 匹配={ok}")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "audit_c_verify_c6.csv", index=False, encoding="utf-8-sig")
    bad = df[(df["recovered_q_mine"] != df["recovered_q_claimed"])
             | (df["recovered_sev_mine"] != df["recovered_sev_claimed"])]
    print("\n逐格一致：", "是" if len(bad) == 0 else f"否（{len(bad)} 格不一致）")
    print(df[["baseline", "L", "n_reviewed_mine", "added_items_mine",
              "recovered_q_mine", "recovered_q_claimed", "recovered_sev_mine",
              "recovered_sev_claimed", "mcnemar_b_mine", "mcnemar_c_mine",
              "p_mine"]].to_string(index=False))
    return 0 if len(bad) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
