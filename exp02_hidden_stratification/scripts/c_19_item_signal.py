r"""EXP-02C 关键对照 #6 的**第二个用途**：风险探针用于**选题**（"问什么"）而非筛人。

为什么单独出一张表
------------------
公平版 C6（`c_confound_c6_pairs.csv`）比的是**两种筛人信号**（q 阀 vs 已答均分阀），
它只能否掉"风险建模在**门控**上没有增量"，**不能**否掉"风险加权用于**选题**"。

选题用途的对照是 `risk_aware_review` vs `standard_greedy_review`：
- 同人数（都审全池）、同每人深度 L、同最终判定阈值、同候选池（20）；
- 唯一差别是**驱动选题的探针与目标函数**：
  - `risk_aware`：困难加权探针的**期望贝叶斯漏报代价**下降（C_FN=1.0 / C_FP=0.2）；
  - `standard_greedy`：基础探针的**期望风险（|p−0.5|）**下降。
- **可归因性有限**：两臂同时换了"探针"与"目标函数"，所以差异不能单独归给"困难加权"；
  若要把两者拆开，需要再加一个"加权探针 + standard 目标"的臂（本实验未做）。

产出
----
`outputs/c/c_item_signal_pairs.csv`（每基线 × 每预算一行：挽回/每千人/CI/McNemar/单位成本）

运行
----
    $env:PYTHONPATH = "exp01_intrinsic\src;exp02_hidden_stratification\src"
    python exp02_hidden_stratification/scripts/c_19_item_signal.py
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

from exp02 import config as C  # noqa: E402
from exp02 import data as D  # noqa: E402
from exp02 import env as E  # noqa: E402
from exp02 import evaluate as V  # noqa: E402

BUDGETS = tuple(C.BUDGETS_L)
ARM_A = L.ARM_RISK          # 选题用困难加权探针 + 贝叶斯漏报代价
ARM_B = L.ARM_STANDARD      # 选题用基础探针 + 期望 |p-0.5| 下降
ARM_STATIC = L.ARM_FIXED    # 静态复核题序（不作为"实时选题"的对照，但用于价值判断）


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
        for l in BUDGETS:
            pa, da = load(baseline, ARM_A, l)
            pb, db = load(baseline, ARM_B, l)
            ra = pos & (pa >= L.STOP_TAU)
            rb = pos & (pb >= L.STOP_TAU)
            mc = V.mcnemar_exact(np.ones(int(pos.sum()), dtype=int),
                                 ra[pos].astype(int), rb[pos].astype(int))
            c = L.cluster_boot_rate_diff(clusters, ra, rb)
            ps, _ = load(baseline, ARM_STATIC, l)
            rs = pos & (ps >= L.STOP_TAU)
            mc_s = V.mcnemar_exact(np.ones(int(pos.sum()), dtype=int),
                                   ra[pos].astype(int), rs[pos].astype(int))
            rows.append({
                "baseline": baseline, "info_scope": L.INFO_SCOPE, "L": int(l),
                "arm_a": ARM_A, "arm_b": ARM_B, "pair": "risk_item_vs_standard_item",
                "n_reviewed_a": int((da > 0).sum()), "n_reviewed_b": int((db > 0).sum()),
                "depth_per_subject": int(l),
                "added_items_a": int(da.sum()), "added_items_b": int(db.sum()),
                "recovered_a": int(ra.sum()), "recovered_b": int(rb.sum()),
                "delta_recovered": int(ra.sum() - rb.sum()),
                "point": c["diff_per_1000"], "lo": c["lo"], "hi": c["hi"],
                "delta_per_1000": c["diff_per_1000"],
                "delta_counts_lo": float(c["lo"]) * n / 1000.0,
                "delta_counts_hi": float(c["hi"]) * n / 1000.0,
                "denominator_pool_n": n,
                "point_unit": "per_1000",
                "point_counts": int(ra.sum() - rb.sum()),
                "mcnemar_b": mc["b"], "mcnemar_c": mc["c"],
                "p_value_recommended": mc["p_value"], "p_value_test": "mcnemar_exact",
                "recovered_static_ref": int(rs.sum()),
                "delta_vs_static": int(ra.sum() - rs.sum()),
                "p_vs_static": mc_s["p_value"],
                "gate_recall": V.n_gate(int(pos.sum())), "gate_records": V.n_gate(n),
                "threshold_from_calib": L.STOP_TAU, "threshold_selected_in_sample": False,
                "degenerate": False,
                "attribution_note": ("两臂同时换了探针（困难加权 vs 基础）与目标函数"
                                     "（贝叶斯漏报代价 vs |p-0.5| 下降），差异不可单独归因于加权"),
                "note": ("选题用途的对照（同人数/同深度/同阈值/同候选池）；"
                         "不能用来主张筛人信号有效，也不能被公平版 C6 的结论覆盖"),
            })
            print(f"[{baseline}] L={l:2d}: risk={int(ra.sum())} standard={int(rb.sum())} "
                  f"Δ={int(ra.sum()-rb.sum()):+d} p={mc['p_value']:.2e} "
                  f"(b/c={mc['b']}/{mc['c']}) | vs 静态复核 {int(rs.sum())} "
                  f"Δ={int(ra.sum()-rs.sum()):+d} p={mc_s['p_value']:.3g}")

    df = pd.DataFrame(rows)
    # 多重比较：本表 8 格（2 基线 × 4 预算）是**同一检验族**，按 BH-FDR 校正（规范 0.4 第 5 条）
    df["p_value_family"] = "本表 8 格（2 基线 × 4 预算）为同一检验族"
    df["q_value_bh"] = V.bh_fdr(df["p_value_recommended"].to_numpy(dtype=float))
    df["q_bh_lt_0.05"] = df["q_value_bh"] < 0.05
    df.to_csv(out_dir / "c_item_signal_pairs.csv", index=False, encoding="utf-8-sig")
    L.check_table(df, "paired", "c_item_signal_pairs.csv")
    print(df[["baseline", "L", "delta_recovered", "p_value_recommended",
              "q_value_bh", "q_bh_lt_0.05"]].to_string(index=False))
    print(f"\n[完成] c_item_signal_pairs.csv {len(df)} 行；"
          f"BH q<0.05 的格子 {int(df['q_bh_lt_0.05'].sum())}/8；用时 {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
