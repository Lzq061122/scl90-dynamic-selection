r"""t12 追加核对（第 3 轮）：**并列（tie）对 severity 门控的影响**。

背景：已答均分 `observed_severity` 是离散值（total/k），在 45% 覆盖的边界上大量并列
（fixed：261/1416 人同为 0.4000；dynamic：218/1323 人同为 0.4000）。因此
「top-k by 已答均分」在边界上**不唯一**：不同 tie-break 会选出不同的人，可能改变
severity 臂的挽回人数。本脚本用 20 次随机 tie-break 给出该臂挽回人数的**范围**，
检验 C6 公平版"8 格全不显著"的结论对 tie-break 是否稳健。

同时记录一个纯实现细节：`q` 门槛若按 6 位小数硬编码（0.512302）会漏掉 15 个并列者
（639 → 624 人），必须用 `np.quantile` 的全精度值——这也是 e02c 说的"15 人并列"。

    $env:PYTHONPATH = "exp01_intrinsic\src;exp02_hidden_stratification\src"
    python exp02_hidden_stratification\scripts\x_c_verify_ties.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import c_lib as L  # noqa: E402
import x_c_audit as X  # noqa: E402
from exp02 import config as C  # noqa: E402
from exp02 import data as D  # noqa: E402
from exp02 import env as E  # noqa: E402
from exp02 import evaluate as V  # noqa: E402

N_TIE = 20
OUT = C.OUTPUT_DIR / "x_c"


def main() -> int:
    ds = L.load_dataset()
    strata = D.build_strata(ds)
    bp = L.build_base_probe(ds)
    hp = L.build_hard_probe(ds, strata)
    rows = []
    for baseline in L.BASELINES:
        # 该基线自己的 calib 门槛（全精度）
        env_cal = E.SequentialEnv(ds, "train")
        cal_ids = env_cal.sample_ids(None, view="calib", seed=C.SPLIT_SEED)
        cal_pool, _ = L.build_pool(ds, env_cal, cal_ids, baseline, bp)
        q_cal = hp.predict_obs(env_cal.observe(cal_pool.state))
        gate = float(np.quantile(q_cal, 1.0 - L.SELECTIVE_GATE_FRACTION))

        pool = L.Pool.load(C.TRACE_DIR / "c_pool" /
                           f"pool_{C.REPORT_SPLIT}_{baseline}.npz", ds)
        y = ds.y[pool.rows].astype(int)
        env = E.SequentialEnv(ds, C.REPORT_SPLIT)
        obs = env.observe(pool.state)
        q0 = hp.predict_obs(obs)
        sev0 = L.observed_severity(obs)
        mk_q = q0 >= gate
        k = int(mk_q.sum())

        s = np.sort(sev0)[::-1]
        bnd = s[k - 1]
        above = sev0 > bnd
        block = np.where(sev0 == bnd)[0]
        need = k - int(above.sum())
        print(f"\n=== {baseline}: gate={gate!r}（6 位小数硬编码会漏 "
              f"{k - int((q0 >= round(gate, 6)).sum())} 个并列者）")
        print(f"  门控 k={k}（{100*k/pool.n:.1f}%）；severity 边界值 {bnd:.4f}，"
              f"严格高于边界 {int(above.sum())} 人，并列块 {block.size} 人，需从块内取 {need} 人")

        run_q = X.run_arm_mine(env, pool, bp, hp, mask=mk_q, l_max=10)
        counts = {l: [] for l in L.REVIEW_BUDGETS}
        rng = np.random.default_rng(20261224)
        for t in range(N_TIE):
            pick = rng.choice(block, size=need, replace=False)
            mk = above.copy()
            mk[pick] = True
            run = X.run_arm_mine(env, pool, bp, hp, mask=mk, l_max=10)
            for l in L.REVIEW_BUDGETS:
                counts[l].append(int(((y == 1) & (X.p_at(run, l) >= L.STOP_TAU)).sum()))
        for l in L.REVIEW_BUDGETS:
            a = (y == 1) & (X.p_at(run_q, l) >= L.STOP_TAU)
            rng_l = np.asarray(counts[l])
            ps = []
            for c in rng_l:
                # 近似：把次数差异当作"severity 比 q 少/多多少人"，用 b/c 近似不可行，
                # 这里只给 p 的保守区间（取 b/c 全落在最不利侧）
                pass
            rows.append({
                "baseline": baseline, "L": l, "n_reviewed": k, "n_tie_block": int(block.size),
                "q_recovered": int(a.sum()),
                "severity_recovered_mean": float(rng_l.mean()),
                "severity_recovered_min": int(rng_l.min()),
                "severity_recovered_max": int(rng_l.max()),
                "severity_recovered_sd": float(rng_l.std(ddof=1)),
                "delta_range_vs_q": f"{rng_l.min() - int(a.sum()):+d} ~ "
                                    f"{rng_l.max() - int(a.sum()):+d}",
                "note": "20 次随机 tie-break；若区间跨 0 且窄，则'不显著'的结论对并列稳健",
            })
            print(f"  L={l}: q {int(a.sum())} vs severity "
                  f"{rng_l.mean():.1f} [{rng_l.min()},{rng_l.max()}]"
                  f"（Δ {rng_l.min()-int(a.sum()):+d}~{rng_l.max()-int(a.sum()):+d}）")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "audit_c_verify_ties.csv", index=False, encoding="utf-8-sig")
    print(f"\n写出 {OUT / 'audit_c_verify_ties.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
