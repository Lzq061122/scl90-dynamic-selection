r"""EXP-02C 稳健性 A + B：判阴阈值（0.4/0.5/0.6）与早停规则（k>=5 / k>=8）。

同一套机制，只拧 `(tau, k_min)`。所有比较都在各自 config 的复核池内配对完成。

产出（`outputs/c_robust/`）
--------------------------
`c_robust_threshold.csv`   每个 tau × 每个臂 × 每个预算的挽回/误报/题量/配对差/McNemar
`c_robust_stoprule.csv`    更保守早停（k>=8）与其 (tau 更严) 组合，含 base 参照行
`c_robust_pools.csv`       各设定下的池规模、阳性数、停题分布、起点判阳人数

运行
----
    $env:PYTHONPATH = "exp01_intrinsic\src;exp02_hidden_stratification\src"
    python exp02_hidden_stratification\scripts\c_15_robust_ab.py [--reps 400]
"""

from __future__ import annotations

import argparse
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

CONFIGS_A = [("tau0.4_k5", 0.4, 5), ("tau0.5_k5", 0.5, 5), ("tau0.6_k5", 0.6, 5)]
CONFIGS_B = [("tau0.5_k8", 0.5, 8), ("tau0.4_k8", 0.4, 8)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=400)
    args = ap.parse_args()
    t0 = time.time()
    C.ensure_dirs()
    R.ensure_dirs()
    ds = L.load_dataset()
    strata = D.build_strata(ds)
    base_probe = L.build_base_probe(ds)
    hard_probe = L.build_hard_probe(ds, strata)
    fixed_order, _ = L.build_fixed_review_order(ds)

    frames: list[pd.DataFrame] = []
    pool_rows: list[dict] = []
    for label, tau, kmin in CONFIGS_A + CONFIGS_B:
        t1 = time.time()
        cfg = R.run_config(ds, strata, base_probe, hard_probe, fixed_order,
                           label=label, tau=tau, kmin=kmin)
        df = R.summarize_config(cfg, reps=args.reps)
        frames.append(df)
        pool = cfg["pool"]
        y = cfg["y"]
        # 起点判阳人数必须为 0（池 = 全部首次判阴者）
        cfg0 = float(np.max(np.abs(cfg["runs"][L.ARM_IMMEDIATE].p[:, 0] - pool.p_stop)))
        pool_rows.append({
            "config": label, "tau": tau, "kmin": kmin,
            "pool_n": cfg["n"], "pool_pos": int(y.sum()),
            "pool_neg": int((y == 0).sum()),
            "pool_share_of_val": cfg["n"] / 2156.0,
            "stop_step_median": float(np.median(pool.stop_step)),
            "stop_step_p90": float(np.quantile(pool.stop_step, 0.90)),
            "start_positive_pred": int(((pool.p_stop >= tau)).sum()),
            "max_abs_p0_diff": cfg0,
            "ece_start": float(L.Q.ece(pool.p_stop, y)) if hasattr(L, "Q") else float("nan"),
            "selective_gate": cfg["gate"], "calib_pool_n": cfg["cal_pool_n"],
            "n_selective": cfg["n_sel"], "n_severity": cfg["n_sev"],
            "hard_positive_in_pool": int(
                strata["hard_positive"].to_numpy(bool)[pool.rows].sum()),
            "hard_near_boundary_in_pool": int(
                strata["hard_near_boundary"].to_numpy(bool)[pool.rows].sum()),
            "info_scope": L.INFO_SCOPE,
        })
        print(f"[{label}] 池 n={cfg['n']} 阳性={int(y.sum())} "
              f"gate={cfg['gate']:.4f} 筛中={cfg['n_sel']}/{cfg['n_sev']} "
              f"用时={time.time() - t1:.1f}s")

    allr = pd.concat(frames, ignore_index=True)
    allr.to_csv(C.assert_private_path(R.ROBUST_TRACE / "all_configs.csv"),
                index=False, encoding="utf-8-sig")

    thr_tbl = allr[allr["kmin"] == 5].copy()
    thr_tbl.to_csv(R.ROBUST_DIR / "c_robust_threshold.csv", index=False, encoding="utf-8-sig")

    stop_tbl = pd.concat([
        allr[allr["kmin"] == 8],
        allr[allr["config"] == "tau0.5_k5"].assign(config="base_ref_tau0.5_k5"),
    ], ignore_index=True)
    stop_tbl.to_csv(R.ROBUST_DIR / "c_robust_stoprule.csv", index=False, encoding="utf-8-sig")

    pools = pd.DataFrame(pool_rows)
    pools.to_csv(R.ROBUST_DIR / "c_robust_pools.csv", index=False, encoding="utf-8-sig")

    # ---------------- 出表自检（OUTPUT_CONVENTIONS §4） ----------------
    L.check_table(thr_tbl, "paired", "c_robust_threshold.csv")
    L.check_table(stop_tbl, "paired", "c_robust_stoprule.csv")
    print(f"\n[完成] threshold {len(thr_tbl)} 行 / stoprule {len(stop_tbl)} 行 / "
          f"pools {len(pools)} 行；用时 {time.time() - t0:.1f}s")

    # 关键结论速览（只打印，结论写进 SUMMARY/RECOVERY_QUALITY）
    for label in thr_tbl["config"].unique():
        sub = thr_tbl[thr_tbl["config"] == label]
        sel = sub[sub["arm"] == L.ARM_SELECTIVE].set_index("L")["recovered"]
        sev = sub[sub["arm"] == L.ARM_SEVERITY].set_index("L")["recovered"]
        risk = sub[sub["arm"] == L.ARM_RISK].set_index("L")
        print(f"  {label}: selective-severity 逐 L 差 = "
              f"{(sel - sev).to_dict()}；risk_aware d/1000 = "
              f"{risk['d_recovered_per_1000'].round(1).to_dict()} "
              f"(p={risk['p_value_recommended'].map(lambda v: f'{v:.1e}').to_dict()})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
