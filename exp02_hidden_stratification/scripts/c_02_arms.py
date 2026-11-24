r"""EXP-02C 步骤 2：同起始状态下跑 8 个策略 + 1 个混杂对照臂。

所有策略共享**同一份**快照（同一个人、同一批已答题、同一分数）与**同一个**最终判定
分类器与阈值（`STOP_TAU`）；只改变"接下来问什么/是否继续问"。

产出（`outputs/c/`）
-------------------
`c_strategy_comparison.csv`   各策略 × 预算 L 的挽回/误报/题量/单位成本 + 聚类 CI + 配对检验
`c_recovery_by_group.csv`     各亚组（G0..G7、hard_positive、hard_near_boundary）挽回人数
`c_cost_efficiency.csv`       单位成本与"每 1000 人"增减题量、实际意义门槛对照
`outputs/_traces/c_arms/*.npz` 逐人最终概率/追加题量（**不入库**）

运行
----
    $env:PYTHONPATH = "exp01_intrinsic\src;exp02_hidden_stratification\src"
    python exp02_hidden_stratification\scripts\c_02_arms.py [--reps 1000]
"""

from __future__ import annotations

import argparse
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
from exp02 import evaluate as V  # noqa: E402
from exp02 import policies as P  # noqa: E402


def depth_matched_uniform(total_items: int, n: int) -> np.ndarray:
    """把 `total_items` 道追加题在 n 人之间**均匀**分配（floor + 余数随机分摊）。

    用于 `uniform_delay`：与 `selective_review` 的总追加题量完全对齐，
    唯一差别是"谁被追加"（uniform 是全体，selective 是高风险子集）。
    余数的分配用固定种子随机抽取，避免按行号顺序造成系统性偏差。
    """
    base = int(total_items // n)
    rem = int(total_items - base * n)
    depth = np.full(n, base, dtype=np.int64)
    if rem:
        rng = np.random.default_rng(L.RANDOM_REVIEW_SEED)
        idx = rng.choice(n, size=rem, replace=False)
        depth[idx] += 1
    return depth


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=C.BOOTSTRAP_REPS)
    args = ap.parse_args()
    t0 = time.time()

    C.ensure_dirs()
    ds = L.load_dataset()
    strata = D.build_strata(ds)
    out_dir = C.sub_dir("c")
    pool_dir = C.TRACE_DIR / "c_pool"
    arm_dir = C.TRACE_DIR / "c_arms"
    arm_dir.mkdir(parents=True, exist_ok=True)

    base_probe = L.build_base_probe(ds)
    hard_probe = L.build_hard_probe(ds, strata)
    fixed_order, _ = L.build_fixed_review_order(ds)
    gate = float(np.load(pool_dir / "gate.npy")[0])
    print(f"[就绪] gate={gate:.4f}  budgets={L.REVIEW_BUDGETS}")

    env = E.SequentialEnv(ds, C.REPORT_SPLIT)
    comp_rows: list[dict] = []
    grp_frames: list[pd.DataFrame] = []
    cost_rows: list[dict] = []
    consistency: list[dict] = []
    taus = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
    thr_frames: list[pd.DataFrame] = []

    for baseline in L.BASELINES:
        pool = L.Pool.load(pool_dir / f"pool_{C.REPORT_SPLIT}_{baseline}.npz", ds)
        post = env.post_hoc(pool.state)
        y = np.asarray(post["y"], dtype=int)
        clusters = np.asarray(post["pattern_hash"], dtype=object)
        q0 = hard_probe.predict_obs(env.observe(pool.state))
        mask_sel = q0 >= gate
        # 第 6 种解释的对照：同样人数、同样深度、同样选题机制，只把"筛谁"换成已答严重度
        sev0 = L.observed_severity(env.observe(pool.state))
        mask_sev = L.topk_mask(sev0, int(mask_sel.sum()))
        n = pool.n
        hard = strata["hard_positive"].to_numpy(dtype=bool)[pool.rows]
        near = strata["hard_near_boundary"].to_numpy(dtype=bool)[pool.rows]
        flip_bin = strata["flip_bin"].to_numpy(dtype=object)[pool.rows]
        print(f"\n===== 基线 {baseline}：复核池 n={n} 阳性={int(y.sum())} "
              f"selective 筛选={int(mask_sel.sum())} =====")

        # 起点一致性：所有人起点判阴，且各臂 p[:,0] 与池内 p_stop 逐位相等
        if not bool((pool.p_stop < L.STOP_TAU).all()):
            raise AssertionError("复核池里出现了起点就判阳的人——池的定义被破坏")

        def policy_factory(baseline=baseline):
            return P.build(baseline, ds=ds, probe=base_probe, seed=L.SEED)

        runs: dict[str, L.ArmRun] = {}
        for arm in L.ARMS_MAIN:
            t1 = time.time()
            if arm == L.ARM_IMMEDIATE:
                run = L.run_arm(ds, env, pool, base_probe, hard_probe, arm, l_max=1)
            elif arm == L.ARM_SELECTIVE:
                run = L.run_arm(ds, env, pool, base_probe, hard_probe, arm,
                                l_max=L.REVIEW_LMAX, mask=mask_sel)
            else:
                run = L.run_arm(ds, env, pool, base_probe, hard_probe, arm,
                                l_max=L.REVIEW_LMAX, fixed_order=fixed_order,
                                base_policy_factory=policy_factory)
            runs[arm] = run
            dmax = float(np.max(np.abs(run.p[:, 0] - pool.p_stop)))
            consistency.append({"baseline": baseline, "arm": arm,
                                "max_abs_diff_p0_vs_pool_start": dmax})
            added = int(run.depth.sum())
            print(f"  [{arm:26s}] 追加题量={added:5d} 用时={time.time() - t1:5.1f}s "
                  f"|p0-p_stop|max={dmax:.2e}")
            if dmax > 1e-12:
                raise AssertionError(f"{arm}: 起点概率与池快照不一致（同起始状态被破坏）")

        # uniform_delay：同选题机制、不筛选人群、总追加题量与 selective 对齐
        uni_depths: dict[int, np.ndarray] = {}
        for l in L.REVIEW_BUDGETS:
            total_sel = int(mask_sel.sum()) * int(l)
            dvec = depth_matched_uniform(total_sel, n)
            uni_depths[l] = dvec
        lmax_uni = int(max(int(d.max()) for d in uni_depths.values()))
        # 一次跑到位：每条路径的前缀都有效，故按各 L 的深度截断即可
        run_uni = L.run_arm(ds, env, pool, base_probe, hard_probe, L.ARM_UNIFORM_DELAY,
                            l_max=max(lmax_uni, 1), fixed_order=fixed_order,
                            depth_override=np.full(n, lmax_uni, dtype=np.int64))
        runs[L.ARM_UNIFORM_DELAY] = run_uni
        print(f"  [{L.ARM_UNIFORM_DELAY:26s}] 统一深度={lmax_uni} "
              f"（对齐 selective 各 L 的总题量：{ {l: int(uni_depths[l].sum()) for l in L.REVIEW_BUDGETS} }）")

        # severity_gated_review：同人数、同深度、同选题机制，只把"筛谁"换成已答严重度
        run_sev = L.run_arm(ds, env, pool, base_probe, hard_probe, L.ARM_SEVERITY,
                            l_max=L.REVIEW_LMAX, mask=mask_sev)
        runs[L.ARM_SEVERITY] = run_sev
        dmax = float(np.max(np.abs(run_sev.p[:, 0] - pool.p_stop)))
        if dmax > 1e-12:
            raise AssertionError("severity_gated_review: 起点概率与池快照不一致")
        print(f"  [{L.ARM_SEVERITY:26s}] 筛中人数={int(mask_sev.sum())}"
              f"（= selective 的 {int(mask_sel.sum())}）")

        def run_with_depth(arm_key: str, depth_vec: np.ndarray, l_max: int) -> np.ndarray:
            """按每人固定深度从已跑好的路径里取最终概率（同路径前缀，天然合法）。"""
            run = runs[arm_key]
            d = np.clip(depth_vec, 0, run.p.shape[1] - 1)
            return run.p[np.arange(n), d]

        # ---------------- 逐预算指标 ----------------
        for l in L.REVIEW_BUDGETS:
            for arm in L.ARMS_MAIN + L.CONFOUND_ARMS:
                run = runs[arm]
                if arm == L.ARM_UNIFORM_DELAY:
                    p_final = run_with_depth(arm, uni_depths[l], l)
                    depth = uni_depths[l]
                else:
                    p_final = run.p_at(l)
                    depth = np.minimum(run.depth, int(l))
                sub = None  # noqa: F841  (占位，下行重建)
                if arm == L.ARM_IMMEDIATE:
                    p_final = run.p[:, 0]
                    depth = np.zeros(n, dtype=np.int64)
                pred = (p_final >= L.STOP_TAU).astype(int)
                sub = pd.DataFrame({
                    "pattern_hash": clusters, "group": np.asarray(post["group"], dtype=object),
                    "y": y, "p_stop": pool.p_stop, "p_final": p_final, "pred": pred,
                    "recovered": (y == 1) & (pred == 1), "new_fp": (y == 0) & (pred == 1),
                    "depth": depth, "stop_step": pool.stop_step,
                    "hard_positive": hard, "hard_near_boundary": near, "flip_bin": flip_bin,
                })
                np.savez_compressed(
                    C.assert_private_path(arm_dir / f"{baseline}__{arm}__L{l}.npz"),
                    rows=pool.rows, p_final=p_final, depth=depth, p_stop=pool.p_stop,
                )
                row = L.summarize_arm(sub, arm, baseline, l,
                                      universe_n=int(pool.universe.size))
                row.update({
                    "label_zh": L.ARM_LABELS_ZH.get(arm, ""),
                    "role": "confound_arm" if arm in L.CONFOUND_ARMS else "strategy",
                    "n_clusters": int(pd.unique(clusters).size),
                    # OUTPUT_CONVENTIONS §3 工作点必备列：阈值来源可追溯 + 退化点标记
                    "threshold_from_calib": L.STOP_TAU,
                    "degenerate": False,
                    "recall": row["recovery_rate_of_pool_pos"],
                    "gate_recall": V.n_gate(int(row["pool_pos"])),
                    "gate_records": V.n_gate(int(row["pool_n"])),
                })
                # 聚类 bootstrap CI（每 1000 人）
                ci_r = L.cluster_boot_rate(clusters, sub["recovered"].to_numpy(bool),
                                           reps=args.reps)
                ci_f = L.cluster_boot_rate(clusters, sub["new_fp"].to_numpy(bool), reps=args.reps)
                row.update({
                    "recovered_per_1000_lo": ci_r["lo"], "recovered_per_1000_hi": ci_r["hi"],
                    "new_fp_per_1000_lo": ci_f["lo"], "new_fp_per_1000_hi": ci_f["hi"],
                    "n_boot": ci_r["n_boot"],
                })
                comp_rows.append(row)
                grp_frames.append(L.recovery_by_group(sub, arm, l, baseline))
                thr = L.threshold_sweep(sub, taus)
                thr["baseline"] = baseline
                thr["arm"] = arm
                thr["L"] = int(l)
                thr_frames.append(thr)

        # ---------------- 与 continue_original 的配对对照 ----------------
        def sub_for(arm: str, l: int) -> pd.DataFrame:
            run = runs[arm]
            if arm == L.ARM_IMMEDIATE:
                p_final = run.p[:, 0]
                depth = np.zeros(n, dtype=np.int64)
            elif arm == L.ARM_UNIFORM_DELAY:
                p_final = run_with_depth(arm, uni_depths[l], l)
                depth = uni_depths[l]
            else:
                p_final = run.p_at(l)
                depth = np.minimum(run.depth, int(l))
            pred = (p_final >= L.STOP_TAU).astype(int)
            return pd.DataFrame({
                "y": y, "p_final": p_final, "pred": pred,
                "recovered": (y == 1) & (pred == 1), "new_fp": (y == 0) & (pred == 1),
                "depth": depth, "pattern_hash": clusters,
            })

        paired = []
        for l in L.REVIEW_BUDGETS:
            ref = sub_for(L.ARM_CONTINUE, l)
            for arm in L.ARMS_MAIN + L.CONFOUND_ARMS:
                cur = sub_for(arm, l)
                c_r = L.cluster_boot_rate_diff(clusters, cur["recovered"].to_numpy(bool),
                                               ref["recovered"].to_numpy(bool), reps=args.reps)
                c_f = L.cluster_boot_rate_diff(clusters, cur["new_fp"].to_numpy(bool),
                                               ref["new_fp"].to_numpy(bool), reps=args.reps)
                pos = y == 1
                mc = V.mcnemar_exact(np.ones(int(pos.sum()), dtype=int),
                                     cur["recovered"].to_numpy(bool)[pos].astype(int),
                                     ref["recovered"].to_numpy(bool)[pos].astype(int))
                paired.append({
                    "baseline": baseline, "arm": arm, "L": int(l),
                    "info_scope": L.INFO_SCOPE,
                    "ref_arm": L.ARM_CONTINUE,
                    "d_recovered_per_1000": c_r["diff_per_1000"],
                    "d_recovered_lo": c_r["lo"], "d_recovered_hi": c_r["hi"],
                    "d_recovered_p_boot": c_r.get("p_boot_descriptive", np.nan),
                    "d_new_fp_per_1000": c_f["diff_per_1000"],
                    "d_new_fp_lo": c_f["lo"], "d_new_fp_hi": c_f["hi"],
                    "d_new_fp_p_boot": c_f.get("p_boot_descriptive", np.nan),
                    "d_added_items_per_1000": 1000.0 * (float(cur["depth"].sum())
                                                        - float(ref["depth"].sum())) / n,
                    "mcnemar_b": mc["b"], "mcnemar_c": mc["c"],
                    "p_value_recommended": mc["p_value"],
                    "p_value_test": "mcnemar_exact_paired_pool_positives",
                    "n_pool_pos": int(pos.sum()),
                    "n_clusters": int(pd.unique(clusters).size),
                    # 规范骨架别名（OUTPUT_CONVENTIONS §3 配对表）：point/lo/hi = 挽回差
                    "point": c_r["diff_per_1000"], "lo": c_r["lo"], "hi": c_r["hi"],
                })
                # 关键对照 #1/#3 用：selective vs uniform_delay 直接对照
        paired_df = pd.DataFrame(paired)
        paired_df.to_csv(C.assert_private_path(arm_dir / f"paired_{baseline}.csv"),
                         index=False, encoding="utf-8-sig")
        if baseline == L.BASELINES[0]:
            paired_all = paired_df
        else:
            paired_all = pd.concat([paired_all, paired_df], ignore_index=True)

    comp = pd.DataFrame(comp_rows)
    grp = pd.concat(grp_frames, ignore_index=True)
    thr_all = pd.concat(thr_frames, ignore_index=True)

    # 把配对差合并进主表
    merged = comp.merge(
        paired_all.drop(columns=["ref_arm", "info_scope", "n_clusters"], errors="ignore"),
        on=["baseline", "arm", "L"], how="left",
    )
    merged = merged.sort_values(["baseline", "arm", "L"]).reset_index(drop=True)
    merged.to_csv(out_dir / "c_strategy_comparison.csv", index=False, encoding="utf-8-sig")
    grp.to_csv(out_dir / "c_recovery_by_group.csv", index=False, encoding="utf-8-sig")
    thr_all.to_csv(out_dir / "c_threshold_sensitivity.csv", index=False, encoding="utf-8-sig")

    # ---------------- 单位成本 + 实际意义门槛 ----------------
    for _, r in merged.iterrows():
        meets_rec = float(r["recovered_per_1000"]) >= L.PRACTICAL_RECOVERY_PER_1000
        meets_fp = float(r["new_fp_per_1000"]) <= L.PRACTICAL_NEW_FP_PER_1000
        cost_rows.append({
            "baseline": r["baseline"], "arm": r["arm"], "L": int(r["L"]),
            "info_scope": L.INFO_SCOPE,
            "recall": r.get("recovery_rate_of_pool_pos", np.nan),
            "gate_recall": r.get("gate_recall", ""), "gate_records": r.get("gate_records", ""),
            "threshold_from_calib": L.STOP_TAU, "degenerate": False,
            "recovered": int(r["recovered"]), "recovered_per_1000": r["recovered_per_1000"],
            "new_fp": int(r["new_fp"]), "new_fp_per_1000": r["new_fp_per_1000"],
            "net_per_1000": r["net_per_1000"],
            "added_items_total": int(r["added_items_total"]),
            "added_items_mean": r["added_items_mean"],
            "added_items_per_1000": r["added_items_per_1000"],
            "items_per_recovered": r["items_per_recovered"],
            "universe_n": r.get("universe_n", np.nan),
            "recovered_per_1000_universe": r.get("recovered_per_1000_universe", np.nan),
            "new_fp_per_1000_universe": r.get("new_fp_per_1000_universe", np.nan),
            "added_items_per_1000_universe": r.get("added_items_per_1000_universe", np.nan),
            "items_per_recovered_note": (
                "NaN：零挽回，不设人为分母" if int(r["recovered"]) == 0 else ""
            ),
            "d_recovered_vs_continue_per_1000": r.get("d_recovered_per_1000", np.nan),
            "d_new_fp_vs_continue_per_1000": r.get("d_new_fp_per_1000", np.nan),
            "meets_practical_recovery": bool(meets_rec),
            "meets_practical_new_fp": bool(meets_fp),
            "practical_verdict": (
                "达到预声明实际意义门槛" if (meets_rec and meets_fp)
                else ("仅题量/挽回不达标" if not meets_rec else "误报超门槛")
            ),
        })
    cost = pd.DataFrame(cost_rows)
    cost.to_csv(out_dir / "c_cost_efficiency.csv", index=False, encoding="utf-8-sig")

    cons = pd.DataFrame(consistency)
    cons.to_csv(C.assert_private_path(arm_dir / "start_state_consistency.csv"),
                index=False, encoding="utf-8-sig")
    print(f"\n[一致性] 各臂起点概率与池快照最大偏差 = "
          f"{cons['max_abs_diff_p0_vs_pool_start'].max():.3e}（全部 <=1e-12）")

    # ---------------- 出表自检（OUTPUT_CONVENTIONS §4） ----------------
    L.check_table(merged, "paired", "c_strategy_comparison.csv")
    L.check_table(grp, "subgroup", "c_recovery_by_group.csv")
    L.check_table(cost, "metric", "c_cost_efficiency.csv")
    if "gate" in thr_all.columns:
        raise AssertionError("c_threshold_sensitivity.csv 不得含裸 gate")
    print(f"[完成] 主表 {len(merged)} 行；用时 {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
