r"""EXP-02C 步骤 1：冻结基线 + 早停 → 复核池（**所有**首次判阴者，一个不漏）。

产出
----
`outputs/c/c_review_pool.csv`     复核池的**聚合**构成（baseline × 组 × 停题档 × 真实标签）
`outputs/c/c_protocol.json`       预声明协议与探针/基线诊断（可复核，无逐人字段）
`outputs/_traces/c_pool/*.npz`    复核池快照（逐人，**不入库**）

纪律
----
1. 复核池 = 基线首次准备判阴的**全部**受测者（真阴性 + 被误判阴的阳性）。
   严禁按事后标签筛选：`y` 只在写聚合表与事后评价时读取。
2. 池内每人的完整当前状态以 `State` 快照保存，后续 8 个策略全部从它出发。
3. `selective_review` 的风险门槛在 **calib** 分区上标定（只取 q 的中位数，不看任何召回结果）。

运行
----
    $env:PYTHONPATH = "exp01_intrinsic\src;exp02_hidden_stratification\src"
    $env:PYTHONIOENCODING = "utf-8"
    python exp02_hidden_stratification\scripts\c_01_pool.py
"""

from __future__ import annotations

import json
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
from exp02 import probe as Q  # noqa: E402


def stop_bucket(k: int) -> str:
    if k <= 5:
        return "<=5"
    if k <= 7:
        return "6-7"
    if k <= 10:
        return "8-10"
    return ">10"


def main() -> int:
    t0 = time.time()
    C.ensure_dirs()
    ds = L.load_dataset()
    strata = D.build_strata(ds)
    out_dir = C.sub_dir("c")
    pool_dir = C.TRACE_DIR / "c_pool"
    pool_dir.mkdir(parents=True, exist_ok=True)

    print(f"[数据] n={len(ds)}  视图={D.view_counts(ds)}")
    print(f"[flip_distance] {D.flip_distance_status()['status']}")

    base_probe = L.build_base_probe(ds)
    hard_probe = L.build_hard_probe(ds, strata)
    print(f"[探针] base={base_probe.meta}")
    print(f"[探针] hard={hard_probe.meta}")
    fixed_order, fixed_prov = L.build_fixed_review_order(ds)
    print(f"[fixed_review] 训练集低分区 n={fixed_prov['n_stratum']} "
          f"阈值 total<={fixed_prov['total_threshold']:.0f} 首10题={fixed_prov['first10']}")

    # ---- 与 fixed_high_value 的重叠（透明报告，不是缺陷）----
    from exp02 import policies as P

    fhv = P.FixedHighValuePolicy.build(ds)
    overlap10 = len(set(fixed_order[:10].tolist()) & set(fhv.order()[:10].tolist()))

    # ---- 在 calib 上标定 selective 的风险门槛（只看 q 的分布，不看召回）----
    env_cal = E.SequentialEnv(ds, "train")
    cal_ids = env_cal.sample_ids(None, view="calib", seed=C.SPLIT_SEED)
    cal_pool, _ = L.build_pool(ds, env_cal, cal_ids, L.PRIMARY_BASELINE, base_probe)
    q_cal = hard_probe.predict_obs(env_cal.observe(cal_pool.state))
    gate = float(np.quantile(q_cal, 1.0 - L.SELECTIVE_GATE_FRACTION))
    print(f"[calib] 复核池 n={cal_pool.n}  gating 门槛 q>={gate:.4f}"
          f"（目标复核比例 {L.SELECTIVE_GATE_FRACTION:.0%}，q 中位数={np.median(q_cal):.4f}）")

    # ---- 正式：val 复核池（两个基线）----
    env = E.SequentialEnv(ds, C.REPORT_SPLIT)
    ids = env.sample_ids(None, seed=C.SPLIT_SEED)
    print(f"[val] 受测者 n={ids.size}")

    rows = []
    protocol_pools = {}
    for baseline in L.BASELINES:
        t1 = time.time()
        pool, res = L.build_pool(ds, env, ids, baseline, base_probe)
        path = pool.save(pool_dir / f"pool_{C.REPORT_SPLIT}_{baseline}.npz")
        post = env.post_hoc(pool.state)
        y = np.asarray(post["y"], dtype=int)
        grp = np.asarray(post["group"], dtype=object)
        hard = strata["hard_positive"].to_numpy(bool)[pool.rows]
        near = strata["hard_near_boundary"].to_numpy(bool)[pool.rows]
        print(f"[{baseline}] 池 n={pool.n} 阳性={int(y.sum())} 阴性={int((1 - y).sum())} "
              f"停题中位={np.median(pool.stop_step):.0f} 用时={time.time() - t1:.1f}s")

        buckets = np.asarray([stop_bucket(int(v)) for v in pool.stop_step], dtype=object)
        for g in C.GROUP_NAMES:
            m = grp == g
            if not m.any():
                continue
            for yv in (0, 1):
                mm = m & (y == yv)
                for b in ("<=5", "6-7", "8-10", ">10"):
                    mmm = mm & (buckets == b)
                    if not mmm.any():
                        continue
                    rows.append({
                        "baseline": baseline, "group": g, "y": yv, "stop_bucket": b,
                        "n": int(mmm.sum()),
                        "hard_positive": int(hard[mmm].sum()),
                        "hard_near_boundary": int(near[mmm].sum()),
                        "mean_p_stop": float(np.mean(pool.p_stop[mmm])),
                        "mean_stop_step": float(np.mean(pool.stop_step[mmm])),
                    })
        protocol_pools[baseline] = {
            "pool_n": pool.n,
            "pool_pos": int(y.sum()),
            "pool_neg": int((1 - y).sum()),
            "pool_share_of_universe": float(pool.n / ids.size),
            "stop_step_median": float(np.median(pool.stop_step)),
            "stop_step_p90": float(np.quantile(pool.stop_step, 0.9)),
            "stop_step_dist": {str(int(k)): int(v) for k, v in
                               zip(*np.unique(pool.stop_step, return_counts=True))},
            "hard_positive_in_pool": int(hard.sum()),
            "hard_near_boundary_in_pool": int(near.sum()),
            "group_counts": {g: int((grp == g).sum()) for g in C.GROUP_NAMES if (grp == g).any()},
            "universe_n": int(ids.size),
            "p_stop_vs_tau": {"min": float(pool.p_stop.min()), "max": float(pool.p_stop.max())},
        }

    pool_df = pd.DataFrame(rows).sort_values(["baseline", "group", "y", "stop_bucket"])
    pool_df.to_csv(out_dir / "c_review_pool.csv", index=False, encoding="utf-8-sig")

    # ---- 基线诊断（聚合，无逐人字段）----
    diag = {}
    for baseline in L.BASELINES:
        pool = L.Pool.load(pool_dir / f"pool_{C.REPORT_SPLIT}_{baseline}.npz", ds)
        post = env.post_hoc(pool.state)
        y = np.asarray(post["y"], dtype=int)
        # 池内"起点判定"性能（所有策略的公共起点）
        pred0 = (pool.p_stop >= L.STOP_TAU).astype(int)
        diag[baseline] = {
            "pool_n": pool.n,
            "start_positive_pred": int(pred0.sum()),
            "start_tp": int(((y == 1) & (pred0 == 1)).sum()),
            "start_fn": int(((y == 1) & (pred0 == 0)).sum()),
            "start_fp": int(((y == 0) & (pred0 == 1)).sum()),
            "note": "复核池全部是起点判阴者，故 start_positive_pred 应恒为 0",
        }
        # 概率校准（池内起点，覆盖"阈值 0.5 是否合理"）
        diag[baseline]["ece_start"] = float(Q.ece(pool.p_stop, y))
        diag[baseline]["brier_start"] = float(Q.brier(pool.p_stop, y))

    protocol = {
        "spec": "RESEARCH_SPEC_ROUND2.md 2.9",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "stop_rule": {"tau": L.STOP_TAU, "kmin": L.STOP_KMIN, "kmax": L.STOP_KMAX,
                      "description": "k>=kmin 且 p<tau 首次触发 → 准备判阴；上限 kmax"},
        "review_budgets": list(L.REVIEW_BUDGETS),
        "cost_weights": {"C_FN": L.C_FN, "C_FP": L.C_FP},
        "candidate_pool": L.CANDIDATE_POOL,
        "probe": {"base": base_probe.meta, "hard": hard_probe.meta,
                  "same_features": True, "same_C_reg": L.PROBE_C_REG,
                  "same_draws": L.PROBE_DRAWS,
                  "note": "两探针共用特征空间/正则/掩码方案/训练行，仅 sample_weight 不同（关键对照 #4）"},
        "fixed_review_order": fixed_prov,
        "fixed_review_overlap_top10_with_fixed_high_value": int(overlap10),
        "fixed_high_value_first10": [int(v) for v in fhv.order()[:10]],
        "selective_gate": {
            "fraction_target": L.SELECTIVE_GATE_FRACTION,
            "gate_q": gate,
            "calibrated_on": "calib",
            "calib_pool_n": cal_pool.n,
            "uses_outcomes": False,
            "rule": "在 calib 复核池上取困难加权探针概率 q 的（1-fraction）分位数作门槛，不看召回",
        },
        "practical_threshold": {
            "recovered_per_1000_min": L.PRACTICAL_RECOVERY_PER_1000,
            "new_fp_per_1000_max": L.PRACTICAL_NEW_FP_PER_1000,
            "denominator": "进入复核池者（每 1000 名复核池成员）",
            "declared_before_results": True,
        },
        "pools": protocol_pools,
        "baseline_diagnostics": diag,
        "privacy": "逐人快照只写 outputs/_traces/c_pool/（.gitignore 已排除）；本目录 CSV 全为聚合表",
    }
    (out_dir / "c_protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
    np.save(pool_dir / "gate.npy", np.array([gate]))
    np.save(pool_dir / "fixed_review_order.npy", fixed_order)
    print(f"\n[完成] 用时 {time.time() - t0:.1f}s；池表 {len(pool_df)} 行 → {out_dir / 'c_review_pool.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
