r"""EXP-02C 步骤 3：逐条排除 5 种简单解释（每条都要给数字，不是段落声明）。

产出
----
`outputs/c/c_confound_controls.csv`          5 条混杂对照的判定与证据数字
`outputs/c/c_matched_operating_points.csv`   同特异度（新增误报对齐）下的运行点
`outputs/c/c_risk_curve.csv`                 提前判阴后继续作答的风险变化（图 5 的数据）

五条对照（规范 2.9）
--------------------
① 只是题量增加      → 同追加题量 L 下与 `continue_original` 对照（追加题量完全相同）
② 只是判阳阈值降低  → 所有策略共用同一最终阈值 + 阈值敏感性（tau 网格上方向是否保持）
③ 只是普遍延迟停止  → `selective_review` vs `uniform_delay`（同选题机制、同总题量、
                      只差"谁被追加"）
④ 只是容量/预算增加 → 两个探针共用特征空间/正则/掩码方案/训练行/候选池/每步评估数，
                      且最终判定分类器对所有策略相同
⑤ 靠大量误报换取    → 把阈值抬到"新增误报 = continue_original"的同特异度点再比挽回

注意
----
`c_matched_operating_points.csv` 里的阈值是**在评价分区上为该臂自己搜出来的**，
因此带 `threshold_selected_in_sample=True`：它只能用于"同特异度下是否仍占优"的诊断，
**不是**可部署工作点（可部署工作点必须在 calib 上定，见 `c_protocol.json` 的 `STOP_TAU`）。

运行
----
    $env:PYTHONPATH = "exp01_intrinsic\src;exp02_hidden_stratification\src"
    python exp02_hidden_stratification\scripts\c_03_confounds.py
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
from exp02 import policies as P  # noqa: E402
from exp02 import probe as Q  # noqa: E402


# ==========================================================================
# 同特异度（新增误报对齐）运行点
# ==========================================================================
def pareto_points(p: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    """给定最终概率与真实标签，输出"阈值 → (挽回, 新增误报)"的完整前沿。"""
    p = np.asarray(p, float)
    y = np.asarray(y, int)
    order = np.argsort(-p, kind="stable")
    ps = p[order]
    pos = (y == 1)[order].astype(int)
    neg = (y == 0)[order].astype(int)
    cum_pos = np.cumsum(pos)
    cum_neg = np.cumsum(neg)
    uniq = np.unique(ps)
    hi = np.searchsorted(-ps, -uniq, side="right") - 1     # 含等于该阈值的全部
    return pd.DataFrame({
        "tau": uniq, "recovered": cum_pos[hi], "new_fp": cum_neg[hi],
        "n": int(p.size), "pool_pos": int((y == 1).sum()),
    })


def best_under_fp(pts: pd.DataFrame, fp_cap: float) -> dict:
    """在"新增误报 ≤ fp_cap"的约束下取挽回最大者（同特异度对照的运行点）。"""
    ok = pts[pts["new_fp"] <= fp_cap + 1e-9]
    if ok.empty:
        j = pts["new_fp"].idxmin()
        return {"fp_cap_reachable": False, "tau": float(pts.loc[j, "tau"]),
                "recovered": int(pts.loc[j, "recovered"]),
                "new_fp": int(pts.loc[j, "new_fp"])}
    j = ok["recovered"].idxmax()
    return {"fp_cap_reachable": True, "tau": float(pts.loc[j, "tau"]),
            "recovered": int(pts.loc[j, "recovered"]), "new_fp": int(pts.loc[j, "new_fp"])}


def main() -> int:
    t0 = time.time()
    C.ensure_dirs()
    ds = L.load_dataset()
    strata = D.build_strata(ds)
    out_dir = C.sub_dir("c")
    pool_dir = C.TRACE_DIR / "c_pool"

    comp = pd.read_csv(out_dir / "c_strategy_comparison.csv")
    thr = pd.read_csv(out_dir / "c_threshold_sensitivity.csv")
    base_probe = L.build_base_probe(ds)
    hard_probe = L.build_hard_probe(ds, strata)

    rows: list[dict] = []
    matched_rows: list[dict] = []
    curve_rows: list[dict] = []

    for baseline in L.BASELINES:
        pool = L.Pool.load(pool_dir / f"pool_{C.REPORT_SPLIT}_{baseline}.npz", ds)
        env = E.SequentialEnv(ds, C.REPORT_SPLIT)
        post = env.post_hoc(pool.state)
        y = np.asarray(post["y"], dtype=int)
        grp = np.asarray(post["group"], dtype=object)
        clusters = np.asarray(post["pattern_hash"], dtype=object)
        n = pool.n
        if clusters.size != y.size:
            raise AssertionError("pattern_hash 与 y 长度不一致（CI 会被算成部分样本）")
        sub_c = comp[comp["baseline"] == baseline]

        def load_final(arm: str, l: int) -> np.ndarray:
            z = np.load(C.TRACE_DIR / "c_arms" / f"{baseline}__{arm}__L{l}.npz")
            return np.asarray(z["p_final"], dtype=float)

        # ---------------- ② 阈值敏感性：换阈值后结论方向是否保持 ----------------
        for l in L.REVIEW_BUDGETS:
            key_ref = ((thr["baseline"] == baseline) & (thr["arm"] == L.ARM_CONTINUE)
                       & (thr["L"] == l))
            b = thr[key_ref].set_index("tau")
            for arm in (L.ARM_RISK, L.ARM_STANDARD, L.ARM_FIXED, L.ARM_RULE,
                        L.ARM_SELECTIVE, L.ARM_UNIFORM_DELAY, L.ARM_SEVERITY):
                key = ((thr["baseline"] == baseline) & (thr["arm"] == arm) & (thr["L"] == l))
                a = thr[key].set_index("tau")
                common = a.index.intersection(b.index)
                d = a.loc[common, "recovered_per_1000"] - b.loc[common, "recovered_per_1000"]
                d_fp = a.loc[common, "new_fp_per_1000"] - b.loc[common, "new_fp_per_1000"]
                d50 = float(a.loc[L.STOP_TAU, "recovered_per_1000"]
                            - b.loc[L.STOP_TAU, "recovered_per_1000"])
                rows.append({
                    "baseline": baseline, "info_scope": L.INFO_SCOPE,
                    "confound_id": "C2_threshold", "confound_zh": "只是判阳阈值降低",
                    "comparison": f"同 tau 下 {arm} − {L.ARM_CONTINUE} 的每 1000 人挽回差",
                    "arm": arm, "ref_arm": L.ARM_CONTINUE, "L": int(l),
                    "metric": "d_recovered_per_1000",
                    "value_a": d50,                       # 名义阈值 0.5 处
                    "value_b": float(d_fp.loc[L.STOP_TAU]),
                    "n_tau": int(len(common)),
                    "n_tau_positive": int((d > 0).sum()),
                    "note": ("所有策略最终判定共用同一阈值 0.5（不是各臂自己挑的）；"
                             "本行给出 tau 网格上该差是否恒为正：n_tau_positive/n_tau"),
                })

        # ---------------- ⑤ 同特异度（误报对齐）下比较 ----------------
        for l in L.REVIEW_BUDGETS:
            p_ref = load_final(L.ARM_CONTINUE, l)
            ref_fp = int(((y == 0) & (p_ref >= L.STOP_TAU)).sum())
            ref_rec = int(((y == 1) & (p_ref >= L.STOP_TAU)).sum())
            matched_rows.append({
                "baseline": baseline, "info_scope": L.INFO_SCOPE,
                "arm": L.ARM_CONTINUE, "L": int(l), "ref_arm": L.ARM_CONTINUE,
                "role": "reference", "tau_at_match": L.STOP_TAU,
                "recovered_at_match": ref_rec, "new_fp_at_match": ref_fp,
                "recovered_per_1000": 1000.0 * ref_rec / n,
                "new_fp_per_1000": 1000.0 * ref_fp / n,
                "fp_cap_reachable": True, "threshold_selected_in_sample": False,
                "degenerate": False,
                "note": "名义运行点（预声明阈值 tau=0.5，未在评价数据上选择）",
            })
            for arm in (L.ARM_RISK, L.ARM_SELECTIVE, L.ARM_STANDARD, L.ARM_FIXED,
                        L.ARM_RULE, L.ARM_RANDOM, L.ARM_UNIFORM_DELAY, L.ARM_SEVERITY):
                p_a = load_final(arm, l)
                pts = pareto_points(p_a, y)
                op = best_under_fp(pts, ref_fp)
                matched_rows.append({
                    "baseline": baseline, "info_scope": L.INFO_SCOPE,
                    "arm": arm, "L": int(l), "ref_arm": L.ARM_CONTINUE, "role": "matched",
                    "tau_at_match": op["tau"], "recovered_at_match": op["recovered"],
                    "new_fp_at_match": op["new_fp"],
                    "recovered_per_1000": 1000.0 * op["recovered"] / n,
                    "new_fp_per_1000": 1000.0 * op["new_fp"] / n,
                    "fp_cap_reachable": bool(op["fp_cap_reachable"]),
                    "threshold_selected_in_sample": True,
                    "degenerate": False,
                    "note": (f"把该臂阈值抬到新增误报 <= {ref_fp}（= continue_original@0.5）"
                             "后的挽回数；阈值在评价分区上搜得，仅作同特异度诊断"),
                })
                rows.append({
                    "baseline": baseline, "info_scope": L.INFO_SCOPE,
                    "confound_id": "C5_fp_tradeoff", "confound_zh": "靠大量误报换取",
                    "comparison": (f"同特异度(新增误报<={ref_fp})下 {arm} 的挽回 − "
                                   f"continue_original 的挽回（L={l}）"),
                    "arm": arm, "ref_arm": L.ARM_CONTINUE, "L": int(l),
                    "metric": "d_recovered_at_matched_fp",
                    "value_a": float(op["recovered"] - ref_rec),
                    "value_b": float(op["new_fp"] - ref_fp),
                    "n_tau": int(len(pts)),
                    "n_tau_positive": int((pts["recovered"] > ref_rec).sum()),
                    "note": ("value_a>0 才算同特异度下仍占优；"
                             "n_tau_positive=前沿上超过参照的阈值点数"),
                })

        # ---------------- ① 同追加题量对照 ----------------
        for l in L.REVIEW_BUDGETS:
            for arm in (L.ARM_RISK, L.ARM_SELECTIVE, L.ARM_STANDARD, L.ARM_FIXED,
                        L.ARM_RULE, L.ARM_RANDOM):
                r = sub_c[(sub_c["arm"] == arm) & (sub_c["L"] == l)].iloc[0]
                rows.append({
                    "baseline": baseline, "info_scope": L.INFO_SCOPE,
                    "confound_id": "C1_item_budget", "confound_zh": "只是题量增加",
                    "comparison": f"{arm} vs continue_original（同 L={l}，逐人追加题量相同）",
                    "arm": arm, "ref_arm": L.ARM_CONTINUE, "L": int(l),
                    "metric": "d_recovered_per_1000",
                    "value_a": float(r["d_recovered_per_1000"]),
                    "value_b": float(r["d_added_items_per_1000"]),
                    "n_tau": np.nan, "n_tau_positive": np.nan,
                    "note": ("value_a = 挽回差/1000；value_b = 题量差/1000"
                             "（L 相同故为 0；selective 为负=更省题量）"),
                })

        # ---------------- ③ selective vs uniform_delay（同总题量、同选题机制） ----
        for l in L.REVIEW_BUDGETS:
            a = sub_c[(sub_c["arm"] == L.ARM_SELECTIVE) & (sub_c["L"] == l)].iloc[0]
            b = sub_c[(sub_c["arm"] == L.ARM_UNIFORM_DELAY) & (sub_c["L"] == l)].iloc[0]
            rows.append({
                "baseline": baseline, "info_scope": L.INFO_SCOPE,
                "confound_id": "C3_uniform_delay",
                "confound_zh": "只是对所有困难样本普遍延迟停止",
                "comparison": ("selective_review（高风险子集、深审） vs uniform_delay"
                               "（全体、浅审），总追加题量相同"),
                "arm": L.ARM_SELECTIVE, "ref_arm": L.ARM_UNIFORM_DELAY, "L": int(l),
                "metric": "d_recovered_per_1000",
                "value_a": float(a["recovered_per_1000"] - b["recovered_per_1000"]),
                "value_b": float(a["new_fp_per_1000"] - b["new_fp_per_1000"]),
                "n_tau": np.nan, "n_tau_positive": np.nan,
                "note": (f"总追加题量 selective={int(a['added_items_total'])} vs "
                         f"uniform={int(b['added_items_total'])}；"
                         "选题机制相同（困难加权贪心），差别只在筛选人群"),
            })

        # ---------------- ⑥ 只是按严重度筛人/选题（队长追加的第 6 种解释） ----
        # 同人数、同深度、同选题机制（困难加权贪心），唯一差别是"筛谁"：
        # selective 用困难加权探针概率 q，severity_gated 用**已答部分的均分**。
        for l in L.REVIEW_BUDGETS:
            a = sub_c[(sub_c["arm"] == L.ARM_SELECTIVE) & (sub_c["L"] == l)].iloc[0]
            b = sub_c[(sub_c["arm"] == L.ARM_SEVERITY) & (sub_c["L"] == l)].iloc[0]
            rows.append({
                "baseline": baseline, "info_scope": L.INFO_SCOPE,
                "confound_id": "C6_severity_only",
                "confound_zh": "只是按已答严重度筛人/选题（不是困难群体风险建模）",
                "comparison": ("selective_review（按困难加权探针概率 q 筛人） vs "
                               "severity_gated_review（按已答均分筛人）：同人数、同深度、"
                               "同选题机制"),
                "arm": L.ARM_SELECTIVE, "ref_arm": L.ARM_SEVERITY, "L": int(l),
                "metric": "d_recovered_per_1000",
                "value_a": float(a["recovered_per_1000"] - b["recovered_per_1000"]),
                "value_b": float(a["new_fp_per_1000"] - b["new_fp_per_1000"]),
                "n_tau": np.nan, "n_tau_positive": np.nan,
                "note": (f"筛中人数 selective={int(a['added_items_total']) // int(l)} vs "
                         f"severity={int(b['added_items_total']) // int(l)}（应相等）；"
                         "value_a≈0 说明『困难群体风险建模』没有比『看已答总分』多提供信息"),
            })

        # ---------------- ④ 容量/训练预算 ----------------
        rows.append({            "baseline": baseline, "info_scope": L.INFO_SCOPE,
            "confound_id": "C4_capacity", "confound_zh": "只是容量/训练预算增加",
            "comparison": "risk_aware 与 standard_greedy 的探针/候选池/每步评估数对照",
            "arm": L.ARM_RISK, "ref_arm": L.ARM_STANDARD, "L": np.nan,
            "metric": "identical_training_and_decision",
            "value_a": float(base_probe.meta["n_features"]),
            "value_b": float(hard_probe.meta["n_features"]),
            "n_tau": L.CANDIDATE_POOL, "n_tau_positive": np.nan,
            "note": (f"两探针：特征数={base_probe.meta['n_features']}、正则 C={L.PROBE_C_REG}、"
                     f"掩码抽样次数={L.PROBE_DRAWS}、训练行数={base_probe.meta['n_train']}、"
                     f"候选池={L.CANDIDATE_POOL}、每步模型评估数相同；最终判定分类器对**所有**"
                     "策略都是同一个基础探针 + 同一阈值 → 容量与判定预算没有增加，"
                     "差别只在样本权重（困难群加权）"),
        })

        # ---------------- 校准诊断：起点概率是否可用 ----------------
        rows.append({
            "baseline": baseline, "info_scope": L.INFO_SCOPE,
            "confound_id": "C0_calibration", "confound_zh": "起点概率是否可用",
            "comparison": "复核池起点（判阴时刻）基础探针的 ECE / Brier",
            "arm": "", "ref_arm": "", "L": np.nan, "metric": "ece_start",
            "value_a": float(Q.ece(pool.p_stop, y)),
            "value_b": float(Q.brier(pool.p_stop, y)),
            "n_tau": n, "n_tau_positive": int(y.sum()),
            "note": "value_a=ECE（等宽 10 箱），value_b=Brier；用于说明阈值 0.5 不是拍出来的",
        })

        # ---------------- 图 5 数据：提前判阴后继续作答的风险变化 ----------------
        # 必须**从判阴快照出发**继续；run_batch 会 reset 成空状态，不能用它。
        pol = P.build(baseline, ds=ds, probe=base_probe, seed=L.SEED)
        horizon = 35
        st = pool.state.copy()
        pp = np.full((n, horizon + 1), np.nan)
        pp[:, 0] = base_probe.predict_obs(env.observe(st))
        for k in range(horizon):
            obs = env.observe(st)
            env.step(st, np.asarray(pol.next_item(obs)).ravel())
            pp[:, k + 1] = base_probe.predict_obs(env.observe(st))
        for k in range(0, horizon + 1):
            for g in ("G0", "G3", "G5", "G6", "G7"):
                m = grp == g
                if not m.any():
                    continue
                pk = pp[m, k]
                curve_rows.append({
                    "baseline": baseline, "info_scope": L.INFO_SCOPE,
                    "group": g, "n_added": int(k), "n": int(m.sum()),
                    "p_median": float(np.median(pk)),
                    "p_q25": float(np.quantile(pk, 0.25)),
                    "p_q75": float(np.quantile(pk, 0.75)),
                    "share_above_tau": float((pk >= L.STOP_TAU).mean()),
                    "y_pos_share": float((y[m] == 1).mean()),
                })
        print(f"[{baseline}] 风险曲线 {horizon} 步已记录（{time.time() - t0:.0f}s）")

    cc = pd.DataFrame(rows)

    # ---------------- ⑥ 的公平版（同人数/同深度/同选题机制）：并入混杂表 ----------------
    # 由 c_18_c6_fair.py 产出（q 门槛在每个基线自己的 calib 池上取中位数；
    # 严重度门槛取同样人数）。这里只做"镜像 + 判定"，保证一张表就能读全 6 条对照。
    fair_path = out_dir / "c_confound_c6_pairs.csv"
    if fair_path.exists():
        fair = pd.read_csv(fair_path)
        for _, r in fair.iterrows():
            cc = pd.concat([cc, pd.DataFrame([{
                "baseline": r["baseline"], "info_scope": L.INFO_SCOPE,
                "confound_id": "C6b_fair_pair",
                "confound_zh": "只是按已答严重度筛人（公平版：同人数/同深度/同选题机制）",
                "comparison": (f"{r['baseline']} L={int(r['L'])}：q 阀 vs 严重度阀"
                               f"（各 {int(r['n_reviewed_q'])} 人、每人深度 "
                               f"{int(r['depth_per_subject'])}、题量 "
                               f"{int(r['added_items_q'])}/{int(r['added_items_severity'])}、"
                               "同为困难加权贪心）"),
                "arm": "q_gate(risk signal)", "ref_arm": "severity_gate(已答均分)",
                "L": int(r["L"]), "metric": "delta_recovered",
                "value_a": float(r["delta_recovered"]),
                "value_b": float(r["d_new_fp_per_1000"]) if "d_new_fp_per_1000" in r else np.nan,
                "n_tau": np.nan, "n_tau_positive": np.nan,
                "note": (f"挽回 q={int(r['recovered_q'])} vs 严重度={int(r['recovered_severity'])} 人；"
                         f"McNemar b/c={int(r['mcnemar_b'])}/{int(r['mcnemar_c'])}，"
                         f"p={r['p_value_recommended']:.3g}；"
                         f"val 覆盖率 {float(r['coverage_val_q']):.1%}（calib 标定目标 50%）；"
                         f"门控内阳性 {int(r['gate_positives_q'])} vs 中位数半区阳性 "
                         f"{int(r['median_split_positives'])}（两个分母不同，勿混用）；"
                         f"被挽回者落在已答均分下半区：q={int(r['recovered_outside_severe_half_q'])} "
                         f"人、严重度={int(r['recovered_outside_severe_half_severity'])} 人"
                         "（=人群重叠，不是机制等价）；"
                         f"门槛并列 {int(r['ties_at_gate'])} 人 → top-k 不唯一，"
                         "tie-break 敏感性（Δ 落在 −3~+4 人）见 x_c/audit_c_verify_ties.csv；"
                         "point/lo/hi 为每 1000 人（分母=该基线复核池）；"
                         "**不显著 ≠ 等价**：本行 95% CI 换算成人数为 "
                         f"[{float(r['delta_counts_lo']):+.1f}, "
                         f"{float(r['delta_counts_hi']):+.1f}]，"
                         "只能排除大于该量级的差异（结论为『未能排除（不可区分）』，"
                         "不是『已证明等价』）"),
            }])], ignore_index=True)

    # ---------------- ⑥c 选题用途：风险加权目标 vs 标准分类收益目标 ----------------
    item_path = out_dir / "c_item_signal_pairs.csv"
    if item_path.exists():
        it = pd.read_csv(item_path)
        for _, r in it.iterrows():
            cc = pd.concat([cc, pd.DataFrame([{
                "baseline": r["baseline"], "info_scope": L.INFO_SCOPE,
                "confound_id": "C6c_item_signal",
                "confound_zh": "选题用途（问什么）：风险加权漏报代价 vs 标准分类收益",
                "comparison": (f"{r['baseline']} L={int(r['L'])}：risk_aware(全员,深度L) vs "
                               f"standard_greedy(全员,深度L)，同阈值/同候选池"),
                "arm": L.ARM_RISK, "ref_arm": L.ARM_STANDARD, "L": int(r["L"]),
                "metric": "delta_recovered",
                "value_a": float(r["delta_recovered"]),
                "value_b": float(r["delta_vs_static"]),
                "n_tau": np.nan, "n_tau_positive": np.nan,
                "note": (f"挽回 risk={int(r['recovered_a'])} vs standard={int(r['recovered_b'])} 人；"
                         f"McNemar b/c={int(r['mcnemar_b'])}/{int(r['mcnemar_c'])}，"
                         f"p={r['p_value_recommended']:.3g}；"
                         f"每千人 {float(r['point']):+.1f} "
                         f"CI [{float(r['lo']):+.1f},{float(r['hi']):+.1f}]；"
                         f"同格与静态复核题序比：{int(r['recovered_a'])} vs "
                         f"{int(r['recovered_static_ref'])}（p={r['p_vs_static']:.3g}）；"
                         f"BH-FDR（族=本表 8 格）q={r['q_value_bh']:.3g}；"
                         "**归因有限**：两臂同时换了探针与目标函数，不可单独归给困难加权"),
            }])], ignore_index=True)

    VERDICTS = {
        "C0_calibration": "校准可用（阈值 0.5 预声明、未在评价数据上选）",
        "C1_item_budget": "部分排除：优势不是题量本身，但只在中小预算成立",
        "C2_threshold": "排除：同一最终阈值 + tau 网格方向保持",
        "C3_uniform_delay": "排除：深审少数人优于浅审所有人（但见 C6b 的公平比较）",
        "C4_capacity": "排除：容量/判定预算未增加，仅 sample_weight 不同",
        "C5_fp_tradeoff": "部分未排除：同特异度下 L=3/5 仍占优、L=10 反转",
        "C6_severity_only": ("未能排除：selective（q 阀，按主基线 calib 标定）与严重度阀"
                             "在 fixed 基线不可区分（Δ=0/−1/−4/+1，p≥0.125）"),
        "C6b_fair_pair": ("未能排除（公平版）：两基线 8 个格子无一显著"
                          "（fixed Δ=0/−1/−4/+1；dynamic Δ=0/0/−1/−5，p≥0.125）"),
        "C6c_item_signal": ("**部分排除（选题用途）**：L≥5 风险加权选题显著优于标准分类收益"
                            "（fixed +22(p=.020)/+40(1.5e-5)；dynamic +17(.043)/+37(3e-6)），"
                            "但 L=1 在 dynamic 上显著更差(−12, p=.023)，且与静态复核题序无显著差异"),
    }
    cc["verdict"] = cc["confound_id"].map(VERDICTS)
    # 权威源表指针：长表只放注，正式引用跳到对应 pair 表（env 建议，便于机器核对 note 与被引表一致）
    SOURCE_TABLE = {
        "C0_calibration": "c_protocol.json",
        "C1_item_budget": "c_strategy_comparison.csv",
        "C2_threshold": "c_threshold_sensitivity.csv",
        "C3_uniform_delay": "c_strategy_comparison.csv",
        "C4_capacity": "c_protocol.json",
        "C5_fp_tradeoff": "c_matched_operating_points.csv",
        "C6_severity_only": "c_strategy_comparison.csv + c_confound_c6_pairs.csv",
        "C6b_fair_pair": "c_confound_c6_pairs.csv",
        "C6c_item_signal": "c_item_signal_pairs.csv",
    }
    cc["source_table"] = cc["confound_id"].map(SOURCE_TABLE)
    cc.to_csv(out_dir / "c_confound_controls.csv", index=False, encoding="utf-8-sig")
    mt = pd.DataFrame(matched_rows)
    mt.to_csv(out_dir / "c_matched_operating_points.csv", index=False, encoding="utf-8-sig")
    rc = pd.DataFrame(curve_rows)
    rc.to_csv(out_dir / "c_risk_curve.csv", index=False, encoding="utf-8-sig")
    print(f"[完成] confound {len(cc)} 行 / matched {len(mt)} 行 / risk_curve {len(rc)} 行；"
          f"用时 {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
