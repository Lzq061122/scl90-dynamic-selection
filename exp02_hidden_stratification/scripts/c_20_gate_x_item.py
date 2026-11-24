r"""EXP-02C 交互检验：C6 的"两阀不可区分"是否依赖**选题机制**。

背景
----
公平版 C6（`c_confound_c6_pairs.csv`）把选题机制固定成"困难加权贪心"，因此严格说
"`q` 阀 ≈ 严重度阀"是**条件于该选题机制**的。本脚本把**两臂的选题目标都换成 standard**
（基础探针 + 期望 |p−0.5| 下降），其余（同人数、同深度、同阈值 0.5、同候选池 20）不变，
看两类筛人阀是否仍然不可区分。

产出
----
`outputs/c/c_gate_x_item_pairs.csv`（每基线 × 选题机制 × 预算：两阀挽回人数/Δ/McNemar）

运行
----
    $env:PYTHONPATH = "exp01_intrinsic\src;exp02_hidden_stratification\src"
    python exp02_hidden_stratification/scripts/c_20_gate_x_item.py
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
import c_robust_lib as R  # noqa: E402

from exp02 import config as C  # noqa: E402
from exp02 import data as D  # noqa: E402
from exp02 import env as E  # noqa: E402
from exp02 import evaluate as V  # noqa: E402

BUDGETS = tuple(C.BUDGETS_L)
LMAX = max(BUDGETS)


def main() -> int:
    t0 = time.time()
    C.ensure_dirs()
    ds = L.load_dataset()
    strata = D.build_strata(ds)
    base_probe = L.build_base_probe(ds)
    hard_probe = L.build_hard_probe(ds, strata)
    fixed_order, _ = L.build_fixed_review_order(ds)
    out_dir = C.sub_dir("c")
    rows: list[dict] = []

    for baseline in L.BASELINES:
        env = E.SequentialEnv(ds, C.REPORT_SPLIT)
        pool = L.Pool.load(C.TRACE_DIR / "c_pool" / f"pool_val_{baseline}.npz", ds)
        post = env.post_hoc(pool.state)
        y = np.asarray(post["y"], dtype=int)
        pos = y == 1
        clusters = np.asarray(post["pattern_hash"], dtype=object)
        n = pool.n
        obs0 = env.observe(pool.state)
        q = hard_probe.predict_obs(obs0)
        gate, _ = R.calib_gate(ds, base_probe, hard_probe, baseline)
        mask_q = q >= gate
        sev = L.observed_severity(obs0)
        mask_sev = L.topk_mask(sev, int(mask_q.sum()))
        print(f"[{baseline}] 池 {n} 阳性 {int(pos.sum())} | gate={gate:.4f} "
              f"| 两阀人数 {int(mask_q.sum())}/{int(mask_sev.sum())}")

        # 两种选题机制 × 两个筛人阀
        runs: dict[tuple[str, str], np.ndarray] = {}
        for item_arm, tag in ((L.ARM_RISK, "risk"), (L.ARM_STANDARD, "standard")):
            for mask, gname in ((mask_q, "q_gate"), (mask_sev, "severity_gate")):
                run = L.run_arm(ds, env, pool, base_probe, hard_probe, item_arm,
                                l_max=LMAX, mask=mask)
                pmat = np.full((n, LMAX + 1), np.nan)
                for l in range(LMAX + 1):
                    d = np.minimum(run.depth, l)
                    pmat[:, l] = run.p[np.arange(n), d]
                runs[(tag, gname)] = pmat
                print(f"   [{tag}|{gname}] 深度上限={LMAX} 完成（{time.time() - t0:.0f}s）")

        for tag in ("risk", "standard"):
            for l in BUDGETS:
                pa = runs[(tag, "q_gate")][:, l]
                pb = runs[(tag, "severity_gate")][:, l]
                ra = pos & (pa >= L.STOP_TAU)
                rb = pos & (pb >= L.STOP_TAU)
                mc = V.mcnemar_exact(np.ones(int(pos.sum()), dtype=int),
                                     ra[pos].astype(int), rb[pos].astype(int))
                c = L.cluster_boot_rate_diff(clusters, ra, rb)
                rows.append({
                    "baseline": baseline, "info_scope": L.INFO_SCOPE, "L": int(l),
                    "item_selection": tag,
                    "n_reviewed_q": int(mask_q.sum()),
                    "n_reviewed_severity": int(mask_sev.sum()),
                    "depth_per_subject": int(l),
                    "recovered_q_gate": int(ra.sum()),
                    "recovered_severity_gate": int(rb.sum()),
                    "delta_recovered": int(ra.sum() - rb.sum()),
                    "delta_per_1000": c["diff_per_1000"], "point": c["diff_per_1000"],
                    "lo": c["lo"], "hi": c["hi"],
                    "delta_counts_lo": float(c["lo"]) * n / 1000.0,
                    "delta_counts_hi": float(c["hi"]) * n / 1000.0,
                    "point_unit": "per_1000", "point_counts": int(ra.sum() - rb.sum()),
                    "denominator_pool_n": n,
                    "mcnemar_b": mc["b"], "mcnemar_c": mc["c"],
                    "p_value_recommended": mc["p_value"], "p_value_test": "mcnemar_exact",
                    "gate_recall": V.n_gate(int(pos.sum())), "gate_records": V.n_gate(n),
                    "threshold_from_calib": L.STOP_TAU,
                    "threshold_selected_in_sample": False, "degenerate": False,
                    "note": ("交互检验：把两臂选题目标都换成 standard（基础探针 + |p-0.5| 下降），"
                             "筛人阀仍为 q 阀 vs 严重度阀（同人数/同深度/同阈值/同候选池）；"
                             "用于检验 C6 的等价性是否条件于选题机制"),
                })
                print(f"   {tag} L={l:2d}: q阀={int(ra.sum())} 严重度阀={int(rb.sum())} "
                      f"Δ={int(ra.sum()-rb.sum()):+d} p={mc['p_value']:.3g}")

    df = pd.DataFrame(rows)
    df["p_value_family"] = "本表 8 格（2 基线 × 4 预算）为同一检验族"
    df["q_value_bh"] = V.bh_fdr(df["p_value_recommended"].to_numpy(dtype=float))
    df.to_csv(out_dir / "c_gate_x_item_pairs.csv", index=False, encoding="utf-8-sig")
    L.check_table(df, "paired", "c_gate_x_item_pairs.csv")
    print(f"\n[完成] c_gate_x_item_pairs.csv {len(df)} 行；"
          f"最大 |Δ| = {int(df['delta_recovered'].abs().max())} 人；"
          f"最小 p = {df['p_value_recommended'].min():.3g}；用时 {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
