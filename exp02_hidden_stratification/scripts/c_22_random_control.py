r"""EXP-02C 补齐 RQ3 的关键对照：`risk_aware_review` vs `random_review`（规范 2.9 的"普通复核"臂）。

为什么需要
----------
规范 2.9 的臂表把 `random_review`（随机追加未答题）定义为"普通复核"。我此前的 RQ3 判据主要拿
`continue_original`（按原策略继续）与 `fixed_review`（统一复核题序）当对照，**从未直接比过
`risk_aware` vs `random_review`** —— 这是一处真实的证据缺口（r-audit 指出）。

本表还顺带给出 `fixed_review` vs `random_review`，用于说明"普通复核"的具体实现会怎样改变结论。

预算口径
--------
- `risk_aware_review`：全员、每人深度 L、困难加权贪心选题；
- `random_review`：全员、每人深度 L、随机选未答题；
→ **同人数、同深度、同总题量、同阈值**，唯一差别是"问哪一题"。

产出
----
`outputs/c/c_vs_random_pairs.csv`

运行
----
    $env:PYTHONPATH = "exp01_intrinsic\src;exp02_hidden_stratification\src"
    python exp02_hidden_stratification/scripts/c_22_random_control.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
sys.path.insert(0, HERE.parent)

import c_lib as L  # noqa: E402

from exp02 import config as C  # noqa: E402
from exp02 import data as D  # noqa: E402
from exp02 import env as E  # noqa: E402
from exp02 import evaluate as V  # noqa: E402

BUDGETS = tuple(C.BUDGETS_L)
PAIRS = ((L.ARM_RISK, "risk_aware"), (L.ARM_FIXED, "fixed_review"),
         (L.ARM_CONTINUE, "continue_original"))


def load(baseline: str, arm: str, l: int) -> tuple[np.ndarray, np.ndarray]:
    z = np.load(C.TRACE_DIR / "c_arms" / f"{baseline}__{arm}__L{l}.npz")
    return np.asarray(z["p_final"], float), np.asarray(z["depth"], np.int64)


def main() -> int:
    t0 = time.time()
    C.ensure_dirs()
    ds = L.load_dataset()
    out_dir = C.sub_dir("c")
    rows: list[dict] = []

    for baseline in L.BASELINES:
        pool = L.Pool.load(C.TRACE_DIR / "c_pool" / f"pool_val_{baseline}.npz", ds)
        env = E.SequentialEnv(ds, C.REPORT_SPLIT)
        post = env.post_hoc(pool.state)
        y = np.asarray(post["y"], dtype=int)
        pos = y == 1
        clusters = np.asarray(post["pattern_hash"], dtype=object)
        n = pool.n
        pr, dr = load(baseline, L.ARM_RANDOM, max(BUDGETS))
        for l in BUDGETS:
            p_rand, d_rand = load(baseline, L.ARM_RANDOM, l)
            r_rand = pos & (p_rand >= L.STOP_TAU)
            for arm, tag in PAIRS:
                p_a, d_a = load(baseline, arm, l)
                r_a = pos & (p_a >= L.STOP_TAU)
                mc = V.mcnemar_exact(np.ones(int(pos.sum()), dtype=int),
                                     r_a[pos].astype(int), r_rand[pos].astype(int))
                c = L.cluster_boot_rate_diff(clusters, r_a, r_rand)
                rows.append({
                    "baseline": baseline, "info_scope": L.INFO_SCOPE, "L": int(l),
                    "arm_a": arm, "arm_ref": L.ARM_RANDOM, "code": tag,
                    "n_reviewed_a": int((d_a > 0).sum()),
                    "n_reviewed_ref": int((d_rand > 0).sum()),
                    "depth_per_subject": int(l),
                    "added_items_a": int(d_a.sum()), "added_items_ref": int(d_rand.sum()),
                    "recovered_a": int(r_a.sum()), "recovered_ref": int(r_rand.sum()),
                    "delta_recovered": int(r_a.sum() - r_rand.sum()),
                    "point": c["diff_per_1000"], "lo": c["lo"], "hi": c["hi"],
                    "delta_per_1000": c["diff_per_1000"],
                    "delta_counts_lo": float(c["lo"]) * n / 1000.0,
                    "delta_counts_hi": float(c["hi"]) * n / 1000.0,
                    "point_unit": "per_1000", "point_counts": int(r_a.sum() - r_rand.sum()),
                    "denominator_pool_n": n,
                    "mcnemar_b": mc["b"], "mcnemar_c": mc["c"],
                    "p_value_recommended": mc["p_value"], "p_value_test": "mcnemar_exact",
                    "gate_recall": V.n_gate(int(pos.sum())), "gate_records": V.n_gate(n),
                    "threshold_from_calib": L.STOP_TAU,
                    "threshold_selected_in_sample": False, "degenerate": False,
                    "note": ("对照臂 = `random_review`（规范 2.9 的'普通复核'：全员、深度 L、随机选题）；"
                             "与本臂同人数/同深度/同总题量/同阈值，只差'问哪一题'"),
                })
                print(f"[{baseline}] L={l:2d} {tag:18s} {int(r_a.sum()):3d} vs random "
                      f"{int(r_rand.sum()):3d}  Δ={int(r_a.sum()-r_rand.sum()):+3d}  "
                      f"每千人 {c['diff_per_1000']:+6.1f}  p={mc['p_value']:.2e}")

    df = pd.DataFrame(rows)
    # 多重比较：按"基线 × L"分组各自 3 个对照臂为一个小族，同时给整体 24 格的 BH
    df["p_value_family"] = "本表全部 24 格（2 基线 × 4 预算 × 3 对照臂）为同一检验族"
    df["q_value_bh"] = V.bh_fdr(df["p_value_recommended"].to_numpy(dtype=float))
    df.to_csv(out_dir / "c_vs_random_pairs.csv", index=False, encoding="utf-8-sig")
    L.check_table(df, "paired", "c_vs_random_pairs.csv")
    print(f"\n[完成] c_vs_random_pairs.csv {len(df)} 行；"
          f"BH q<0.05 的格子 {int((df['q_value_bh'] < 0.05).sum())}/{len(df)}；"
          f"用时 {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
