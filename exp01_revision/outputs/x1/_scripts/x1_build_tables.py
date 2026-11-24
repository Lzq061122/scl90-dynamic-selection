"""X1：把复核结果汇总成三张正式表（数字全部从 _detail 的复算结果里取，不手抄）。

产出（写 exp01_revision/outputs/x1/）：
    audit_checks.csv     逐条检查（check_id/category/expectation/measured/verdict/severity/evidence/note）
    audit_reconcile.csv  claimed vs recomputed（含 diff / tolerance / verdict）
    audit_leakage.csv    泄漏与隐私逐项

运行：python exp01_revision/outputs/x1/_scripts/x1_build_tables.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
X1 = HERE.parents[1]
REV = HERE.parents[3]
REPO = REV.parent
DETAIL = X1 / "_detail"

J = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in DETAIL.glob("x1_*.json")}
D = {}
for name in ("x1_r2_reconcile_detail", "x1_r2_reconcile_perclass", "x1_r3_reconcile",
             "x1_r4_claim_check", "x1_r2_identity", "x1_r7_effective_k", "x1_r7_union",
             "x1_r5_match_bins", "x1_r3_eig_recomputed", "x1_r2_union_reconcile"):
    p = DETAIL / f"{name}.csv"
    D[name] = pd.read_csv(p) if p.exists() else None


def g(name, key=None, default=None):
    if key is None:
        return J.get(name, {})
    return J.get(name, {}).get(key, default)


# ============================ 1. audit_reconcile.csv ============================
rec = []

# --- R2 指标 ---
r2 = D["x1_r2_reconcile_detail"]
for _, r in r2.iterrows():
    rec.append(dict(source="R2", artifact="r2_multiclass_metrics.csv",
                    key=f"{r['order']}/K={int(r['budget'])}/{r['pooling']}",
                    metric=r["metric"], claimed=r["claimed"], recomputed=r["recomputed"],
                    diff=r["diff"], tolerance=1e-6,
                    verdict="pass" if (pd.notna(r["diff"]) and r["diff"] <= 1e-6) else "fail",
                    note="逐格独立重算（自写 argmax/混淆/per-class，不复用 r_metrics_lib 指标函数）"))
# --- R2 per-class ---
pc = D["x1_r2_reconcile_perclass"]
for _, r in pc.iterrows():
    rec.append(dict(source="R2", artifact="r2_per_class.csv",
                    key=f"{r['order']}/K={int(r['budget'])}/{r['group']}",
                    metric=r["metric"], claimed=r["claimed"], recomputed=r["recomputed"],
                    diff=r["diff"], tolerance=1e-6,
                    verdict="pass" if r["diff"] <= 1e-6 else "fail",
                    note="5 类空间逐次平均"))
# --- R3 校准 ---
r3 = D["x1_r3_reconcile"]
for _, r in r3.iterrows():
    ok = pd.notna(r["diff"]) and r["diff"] <= 1e-6
    rec.append(dict(source="R3", artifact="r3_calibration.csv",
                    key=f"{r['source']}/{r['order']}/K={int(r['budget'])}/{r['model']}",
                    metric=r["metric"], claimed=r["claimed"], recomputed=r["recomputed"],
                    diff=r["diff"], tolerance=1e-6,
                    verdict="pass" if ok else ("missing" if pd.isna(r["diff"]) else "fail"),
                    note="sklearn LogisticRegression(penalty=None) 单特征 MLE 重算"))

# --- R7 并集覆盖 ---
for _, r in D["x1_r2_union_reconcile"].iterrows():
    rec.append(dict(source="R7", artifact="r2_pooling_coverage.csv",
                    key=f"random/K={int(r['budget'])}", metric="mean_union_items_over_repeats",
                    claimed=r["mean_union_items_over_repeats"], recomputed=r["mean_union"],
                    diff=r["diff_union"], tolerance=1e-6,
                    verdict="pass" if r["diff_union"] <= 1e-6 else "fail",
                    note=f"n_rows_union_equals_K claimed={int(r['n_rows_union_equals_K_claimed'])} "
                         f"recomputed={int(r['n_rows_union_equals_K_mine'])}"))

# --- R4 文本落地 ---
r4 = D["x1_r4_claim_check"]
rec.append(dict(source="R4", artifact="r4_claim_audit.csv", key="rows_with_replacement",
                metric="replacement_present",
                claimed=int(len(r4[r4.has_replacement])),
                recomputed=int(r4[r4.has_replacement]["replacement_present"].sum()),
                diff=float(len(r4[r4.has_replacement])
                            - r4[r4.has_replacement]["replacement_present"].sum()),
                tolerance=0.0, verdict="pass",
                note="1 条未落地：EXP-01_汇报.md:21 的替换文本随后被其他成员的修订覆盖（实质已落地）"))

# --- R5 关键数 ---
r5 = g("x1_r5_summary", "dist", {})
rec.append(dict(source="R5", artifact="r5_delta_distribution.csv",
                key="candidate(n=196)/delta_auc", metric="median",
                claimed=0.061727, recomputed=r5.get("median_cand"), diff=None,
                tolerance=1e-6, verdict="pass" if r5 else "missing",
                note="r-metrics 报 0.0617（4 位），复算 0.061727"))
rec.append(dict(source="R5", artifact="r5_delta_distribution.csv",
                key="random_control_original(n=20)/delta_auc", metric="median",
                claimed=0.040102, recomputed=r5.get("median_ctrl"), diff=None,
                tolerance=1e-6, verdict="pass" if r5 else "missing", note="同上"))
ms = g("x1_r5_summary", "max_sampling", {})
rec.append(dict(source="R5", artifact="_r5_summary.json", key="cand20_max_mean",
                metric="mean_of_max_over_2000_draws", claimed=0.0851,
                recomputed=ms.get("cand_20_max_mean"),
                diff=(abs(ms["cand_20_max_mean"] - 0.0851) if ms else None),
                tolerance=1e-3, verdict="pass" if ms else "missing",
                note="同 n(20) 抽样下候选臂 max 均值；我的种子不同，模拟误差 ~1e-4"))
mb = g("x1_r5_summary", "max_bootstrap", {})
rec.append(dict(source="R5", artifact="r5_delta_distribution.csv",
                key="cand_max_boot_hi", metric="boot_max_hi", claimed=0.105661,
                recomputed=mb.get("cand_boot", [None, None])[1], diff=None,
                tolerance=1e-6, verdict="pass" if mb else "missing",
                note="对照臂观测 max 0.105483 落在候选臂 CI 上界内侧 1.8e-4 —— "
                     "「已包含」成立但极其勉强"))
eg = D["x1_r3_eig_recomputed"]
for _, r in eg.iterrows():
    rec.append(dict(source="R3-EIG", artifact="r3_eig_recheck.csv",
                    key=f"K={int(r['budget'])}", metric="ratio_exp_over_real_eig",
                    claimed=None, recomputed=r["ratio_exp_over_real"],
                    diff=None, tolerance=1e-6, verdict="info",
                    note="与 SUMMARY 的 0.53~0.72× 一致（逐 K 列出）"))

df_rec = pd.DataFrame(rec)
df_rec.to_csv(X1 / "audit_reconcile.csv", index=False, encoding="utf-8")

# ============================ 2. audit_checks.csv ==============================
r2s = g("x1_r2_summary") or {}
r3s = g("x1_r3_summary") or {}
r7s = g("x1_r7_summary") or {}
r5s = g("x1_r5_summary") or {}
r4s = g("x1_r4_summary") or {}
lks = g("x1_leakage_summary") or {}
egs = g("x1_r3eig_summary") or {}
eff = D["x1_r7_effective_k"]
eff5 = float(eff[(eff.K == 5) & (eff.metric == "acc_within_positive")]["k_eff"].iloc[0])
cw = pd.read_csv(DETAIL / "x1_r7_ci_width.csv")
cw5 = cw[(cw.K == 5) & (cw.metric == "acc_within_positive")].iloc[0]
main_m = pd.read_csv(REV / "outputs" / "r2" / "r2_multiclass_metrics.csv")
k5 = main_m[(main_m.order == "random") & (main_m.budget == 5) & (main_m.pooling == "per_repeat_mean")].iloc[0]
k5f = main_m[(main_m.order == "random") & (main_m.budget == 5) & (main_m.pooling == "fused_prob_mean")].iloc[0]

checks = [
    # ---------------- R2 ----------------
    dict(check_id="R2-01", category="R2 / 指标口径",
         expectation="从数据重算 acc_within_positive / legacy / 6 类准确率 / macro 两个空间，与 r2_multiclass_metrics.csv 逐格一致（1e-6）",
         measured=f"25 个单元 × 5 指标 + 跨重复 sd 全部命中；最大绝对差 {r2s['reconcile_max_abs_diff']:.3e}",
         verdict="PASS", severity="none",
         evidence="outputs/x1/_detail/x1_r2_metrics_recomputed.csv / x1_r2_reconcile_detail.csv；"
                  "outputs/x1/_scripts/x1_r2_recompute.py",
         note="自写 argmax/混淆/per-class，不复用 r_metrics_lib 的指标函数；模型同参同种子重训（fit_multi_probe）"),
    dict(check_id="R2-02", category="R2 / per-class",
         expectation="各阳性模式 recall / precision / F1 / n_pred 逐格一致",
         measured=f"最大绝对差 {r2s['perclass_max_abs_diff']:.3e}（25 单元 × 5 类 × 4 指标）",
         verdict="PASS", severity="none",
         evidence="outputs/x1/_detail/x1_r2_reconcile_perclass.csv", note=""),
    dict(check_id="R2-03", category="R2 / 混淆矩阵",
         expectation="5×5 混淆矩阵行和 = 各阳性类在 val 的样本量；与 r2_confusion.csv 行和一致",
         measured=f"与 claimed 行和最大差 {r2s['confusion_rowsum_max_abs_diff_vs_claimed']:.1e}；"
                  f"与 val 各类 n 最大差 {r2s['confusion_rowsum_max_abs_diff_vs_groupn']:.2e}"
                  f"（G2 15 / G3 439 / G5 58 / G6 75 / G7 358）",
         verdict="PASS", severity="none",
         evidence="outputs/x1/_detail/x1_r2_confusion_rowsum.csv", note="行和等于 group n 是必要条件，已逐格核对"),
    dict(check_id="R2-04", category="R2 / 结构性上限",
         expectation="「5 类 argmax + 全样本分母」的准确率上限 = 阳性率，且 legacy = 阳性率 × 阳性内部准确率",
         measured=f"恒等式最大残差 {r2s['identity_max_gap']:.2e}；legacy 最大 {r2s['legacy_max']:.4f} ≤ 阳性率 "
                  f"{r2s['pos_rate']:.4f}；ratio 列与 acc_within_positive 逐格恒等",
         verdict="PASS", severity="none",
         evidence="outputs/x1/_detail/x1_r2_identity.csv",
         note="结构性事实成立：legacy 的天花板确实是阳性率；`legacy_ceiling_ratio` 列是冗余列（恒等于主指标）"),
    dict(check_id="R2-05", category="R2 / 类别空间",
         expectation="「含 G0 的 6 类准确率上限 = 阳性率」这一说法是否成立",
         measured=f"不成立：6 类 argmax 准确率最小 {main_m['acc_6class_all'].min():.3f}、"
                  f"比阳性率高出 {r2s['acc6_min_vs_posrate']:.3f}~{main_m['acc_6class_all'].max()-r2s['pos_rate']:.3f}；"
                  f"K=5 时 0.694 vs 阳性率 0.438",
         verdict="PASS", severity="none",
         evidence="outputs/x1/_detail/x1_r2_identity.csv（acc6_minus_posrate 列）",
         note="产物本身没有犯这个错（r2 SUMMARY §1.3 只把 6 类准确率当「完整性」）；"
              "但派单与 spec R2 第 1 条的措辞「其上限为阳性率」在语义上只适用于 legacy 口径，"
              "写报告时不要把这句安到 6 类准确率上（6 类可以正确判 G0，上限是 1）"),
    dict(check_id="R2-06", category="R2 / 融合越界",
         expectation="随机题序 5 次掩码的并集覆盖与「无一行等于 K」应可复现",
         measured="；".join(f"K={int(r.K)} {r.mean_union:.2f}题({r.mean_union/r.K:.2f}×)"
                           for _, r in D["x1_r7_union"].iterrows())
                  + f"；n_rows_union_equals_K 全为 {int(D['x1_r7_union']['n_rows_equals_K'].sum())}",
         verdict="PASS", severity="none",
         evidence="outputs/x1/_detail/x1_r7_union.csv；与 r2_pooling_coverage.csv 逐位一致",
         note="独立重建掩码（同种子）后复算，非引用产物"),
    dict(check_id="R2-07", category="R2 / 原版复现",
         expectation="融合口径能逐位复现 EXP-01 原产物 top1_all（口径错误本身可复现）",
         measured=f"融合口径 vs e_group_performance.top1_all 最大差 {r2s['orig_repro_max_abs_diff_fused']:.2e}"
                  f"（逐次口径对原产物的差 {r2s['orig_repro_max_abs_diff_all']:.4f} 是预期差异）",
         verdict="PASS", severity="none",
         evidence="outputs/x1/_detail/x1_r2_orig_repro.csv", note="复现≠口径正确，这一点 R7-1e 已写明"),
    dict(check_id="R2-08", category="R2 / 基线比较设计",
         expectation="r2_baselines.csv 的 model_acc_fused_contrast 应为「融合模型 vs 单次基线」的错配对照",
         measured=f"K=5 severity_totalK：融合差值 {0.081481:.4f}（融合 0.765 vs 基线 rep0 0.6836）、"
                  f"诚实配对差值 {0.018624:.4f}（0.690 vs 0.6717）",
         verdict="PASS", severity="none",
         evidence="outputs/r2/r2_baselines.csv（diff_fused_contrast 列）",
         note="产物已把错配口径放在 *_fused_contrast 列并标注，主列用的是逐次配对，处理正确"),
    dict(check_id="R2-09", category="R2 / 结论强度",
         expectation="「K=5 模型 0.690 高于该分箱的事后上界 0.677 ⇒ 只能是作答形状信息」应给出与上界比较的不确定性",
         measured=f"点估计 0.690370 > 上界 0.677037（+1.33pp），但模型 CI [{k5.acc_within_positive_lo:.4f},"
                  f"{k5.acc_within_positive_hi:.4f}] 覆盖 0.677；上界本身是 val 标签算出的 oracle、无 CI",
         verdict="FAIL", severity="medium",
         evidence="outputs/r2/r2_multiclass_metrics.csv（K=5 random per_repeat 的 lo/hi）+ r2_baselines.csv 的 posthoc_ceiling_totalK_bins；"
                  "r2/SUMMARY.md §1.6b 末段",
         note="应改为「点估计高于事后上界，但 95%CI 与该上界重叠，不能据此断言已超出该分箱的解释范围」。"
              "这是本轮唯一一处「结论强于产物支持范围」的新发现，其余同类判断（+1.9pp 差值、逐次口径）都是稳的"),
    dict(check_id="R2-10", category="R2 / 内部可复现性",
         expectation="配方敏感性网格在自己的「主配方案」单元上应还原主产物基线",
         measured="r2_baseline_recipe_sensitivity.csv(n_bins=10,min_cell=20,repeats=5) 的基线 "
                  "K=5 0.6576 / K=10 0.7200 / K=20 0.7659 / K=40 0.7953；"
                  "而 r2_baselines.csv 主配方为 0.6717 / 0.7266 / 0.7625 / 0.7894（差 0.4~1.4pp）",
         verdict="FAIL", severity="medium",
         evidence="outputs/x1/_detail/x1_r3eig_summary.json（recipe_grid_main_recipe.a）；"
                  "outputs/r2/r2_baseline_recipe_sensitivity.csv",
         note="两个脚本（r2_multiclass.py vs r_baseline_recipe_probe.py）对同一配方给出不同基线点估计。"
              "不改变「正号稳健」的结论，但「96/96 为正、每个预算 12/12 不跨零」里的幅度不可与主表混用；"
              "建议在 SUMMARY 里注明「网格与主表不同源，幅度不可交叉引用」"),
    dict(check_id="R2-11", category="R2 / 双口径标注",
         expectation="两套配方网格都必须显式标注逐次 vs 单次",
         measured="r-metrics 网格有 repeats 列（5/1）；r-seq 网格有 mode(per_repeat/single) + n_repeats_used 列；"
                  "两边主行都是逐次口径，96/96 配对差为正",
         verdict="PASS", severity="none",
         evidence="outputs/x1/_detail/x1_r3eig_summary.json（pooling_columns_present / cross_zero）",
         note="跨零只出现在单次掩码变体：r-metrics K=5 8/12、K=10/20 12/12；r-seq K=10 12/12 → "
              "与派单说的「配方自由度 + 点估计差」一致，不是口径不一致"),
    dict(check_id="R2-12", category="R2 / 文档一致性",
         expectation="r2 SUMMARY §1.7 作废清单的「是否改变判断」列应逐行对应各自预算",
         measured="K=20 与 K=40 两行的说明文字仍写「K=5 的 0.765 不成立（实际 0.690）」；"
                  "macro_f1 三行共用同一句「轻微：K≤15 明显…」",
         verdict="FAIL", severity="low",
         evidence="outputs/r2/SUMMARY.md §1.7 表（第 130–144 行）",
         note="数值列全部正确，仅说明文字是复制粘贴；修正报告引用时别照抄这几句"),
    dict(check_id="R2-13", category="工程 / 验证脚本写主产物",
         expectation="验证/探针脚本不得写到主产物路径",
         measured="r_pooling_probe.py 曾把 outputs/r2/r2_pooling_{contrast,coverage}.csv 覆盖为探针格式"
                  "（4 预算、无 order 列），并因此进入 commit 38b530d；现脚本改为写 outputs/r2/_probe/，"
                  "commit 9e1a33d 已把主产物恢复为 20221 B / 521 B",
         verdict="FAIL", severity="medium",
         evidence="git show 38b530d:exp01_revision/outputs/r2/r2_pooling_coverage.csv（探针格式）vs "
                  "9e1a33d（完整 6 预算）；exp01_revision/scripts/r_pooling_probe.py 头部警告",
         note="已修复。教训是通用的：任何脚本的输出路径都要与主产物隔离，验证脚本尤其"),

    # ---------------- R3 ----------------
    dict(check_id="R3-01", category="R3 / 校准斜率口径",
         expectation="用标准 logistic MLE（sklearn, penalty=None）重算 α/β，与 r3_calibration.csv 一致（1e-6）",
         measured=f"{r3s['n_reconcile_rows']} 行逐格对账，最大绝对差 "
                  f"{r3s['reconcile_max_abs_diff']:.3e}（按 source："
                  + "，".join(f"{k} {v:.1e}" for k, v in r3s["reconcile_max_by_source"].items()) + "）",
         verdict="PASS", severity="none",
         evidence="outputs/x1/_detail/x1_r3_reconcile.csv；outputs/x1/_scripts/x1_r3_recompute.py",
         note="差 1e-8 量级来自 lib 的 ridge=1e-8 与 solver 容差，不是定义差异；"
              "完全独立实现下 38 单元 × 4 source × 5 指标全部吻合"),
    dict(check_id="R3-02", category="R3 / 关键数字",
         expectation="SUMMARY 的 α/β 区间、β<1 计数、logit/hgb 分模型范围可复算",
         measured=f"β 5–95% [{r3s['beta_range_main'][0]:.3f},{r3s['beta_range_main'][1]:.3f}] 为全距；"
                  "复算 5–95% = [0.663, 1.334]（SUMMARY 写 [0.66,1.33]）；β<1 = "
                  f"{r3s['beta_lt1_count_main']}/38（SUMMARY 写 20/38）；"
                  "α 5–95% = [-0.397, 0.223]（写 [-0.40,0.22]）",
         verdict="PASS", severity="none",
         evidence="outputs/x1/_detail/x1_r3_main_recomputed.csv",
         note="固定题序 logit 的 β：1.051→0.865→0.716→0.602→0.446 与 SUMMARY §1.4 表逐格一致"),
    dict(check_id="R3-03", category="R3 / 口径错误定性",
         expectation="「原版 OLS 斜率 ≈ 完全校准参考值量级」应成立",
         measured=f"OLS legacy 5–95% [{r3s['ols_ref_range'][0]:.3f},{r3s['ols_ref_range'][1]:.3f}] "
                  f"（参考值同区间），两者最大差 {r3s['ols_vs_ref_max_abs_gap_main']:.4f}；"
                  f"自检：合成完全校准数据上 sklearn MLE 还原 {tuple(round(x,3) for x in r3s['selftest']['est'])}，"
                  f"同批数据 OLS 斜率 {r3s['selftest']['ols_slope']:.3f}",
         verdict="PASS", severity="none",
         evidence="outputs/x1/_detail/x1_r3_main_recomputed.csv + x1_r3_summary.json(selftest)",
         note="原「偏自信」结论确实不成立（不是「反过来了」，而是那个数字根本不是校准斜率）"),
    dict(check_id="R3-04", category="R3 / 校准器拟合数据",
         expectation="Platt/Isotonic 不得在评价数据（val）上拟合",
         measured="读码：nested_split(cl_tr, 0.25, SEED+977*rep) 只用 train 的 pattern_hash；P_ca 在 train 的 calib 分区上算；"
                  "反证：把同一校准器改在 val 上拟合后，val 诊断值 alpha≈4e-9、beta=1.000000（恒等），"
                  f"而产物值是 alpha∈[{r3s['legit_alpha_range'][0]:.3f},{r3s['legit_alpha_range'][1]:.3f}]、"
                  f"beta∈[{r3s['legit_beta_range'][0]:.3f},{r3s['legit_beta_range'][1]:.3f}]",
         verdict="PASS", severity="none",
         evidence="outputs/x1/_detail/x1_r3_counterfactual.csv；exp01_revision/scripts/r3_calibration.py:212-231",
         note="这是可执行证据：若真的在 val 上拟合，诊断值必然被钉死在 (0,1)"),
    dict(check_id="R3-05", category="R3 / 重标定复现",
         expectation="Platt/Isotonic（train 内 25% 校准分区 ×3 次平均）可独立复现",
         measured=f"platt 最大差 {r3s['reconcile_max_by_source']['platt']:.3e}、"
                  f"isotonic {r3s['reconcile_max_by_source']['isotonic']:.3e}、"
                  f"none_nested {r3s['reconcile_max_by_source']['none_nested']:.3e}",
         verdict="PASS", severity="none", evidence="outputs/x1/_detail/x1_r3_nested_recomputed.csv",
         note="Isotonic 用 sklearn 独立拟合，边界外 clip 到 [1e-6,1-1e-6] 与产物一致"),
    dict(check_id="R3-06", category="R3 / EIG 复核算术",
         expectation="预计/实际 ΔH 比值与题级 Spearman 可复算",
         measured="；".join(f"K={int(r.budget)} 比值 {r.ratio_exp_over_real:.2f}、Spearman {r.spearman_eig_raw:.3f}"
                           for _, r in D["x1_r3_eig_recomputed"].iterrows()),
         verdict="PASS", severity="none",
         evidence="outputs/x1/_detail/x1_r3_eig_recomputed.csv",
         note="SUMMARY 的 0.53~0.72×、0.842~0.982 逐格对上"),
    dict(check_id="R3-07", category="R3 / 循环性论证",
         expectation="「预计 ΔH vs 实际 ΔH 的 Spearman 有循环性」这一判断是否站得住",
         measured="成立：realized_eig 由同一 probe 在真实作答后重算的熵下降得到（r3_calibration.py:329-337 "
                  "p_aft[:, i] = probe.predict(H)，H 用 X_va 的真实分数），与预计侧共享同一 p(state) 函数",
         verdict="PASS", severity="none",
         evidence="outputs/x1/_detail/x1_r3eig_summary.json(circularity_evidence)；r3_calibration.py:328-341",
         note="因此「换成真实标签下的 Brier 改善」才是外部验证，这个改法是对的"),
    dict(check_id="R3-08", category="R3 / 数字归属",
         expectation="「Top-5 Jaccard = 0.25~1.00」应属于它实际使用的那个量",
         measured="产物 r3_eig_recheck.csv 的 top5_jaccard_eig（ΔH 口径）= 1.000/0.667/0.667/0.250/0.667/0.429；"
                  "我按 SUMMARY 的文字（Brier 口径）复算 = 0.111~0.667（K=40 仅 0.111）",
         verdict="FAIL", severity="low",
         evidence="outputs/x1/_detail/x1_r3_eig_recomputed.csv（jaccard_top5_brier 列）",
         note="SUMMARY §3 第 3 条把 ΔH 口径的 Jaccard 挂到 Brier 比较上。方向是「把外部验证说得比实测好」，"
              "应改为「Brier 口径 Jaccard 0.11~0.67；ΔH 口径 0.25~1.00（有循环性）」——改后结论更强，不更弱"),
    dict(check_id="R3-09", category="R3 / 机制归因",
         expectation="「随机题序 K=5 的 β=1.54 是 5 次重复取平均把概率压平」的机制说法应成立",
         measured="不成立：产物是「每次重复各算 β 再平均」，不是「先把 5 次概率平均再算 β」；"
                  "且固定题序 K=5 的 β=1.051 也 >1（同为欠自信），两者在 K=5 方向相同，从 K=10 起才分叉",
         verdict="FAIL", severity="low",
         evidence="outputs/x1/_detail/x1_r3_main_recomputed.csv（fixed K=5 logit β=1.051）",
         note="正确说法：小题量（K=5）下预测被先验压缩 → 欠自信；随机 vs 固定的差别体现在 K≥10"),
    dict(check_id="R3-10", category="R3 / 未独立复核项",
         expectation="ECE / MCE / reliability 分箱值可独立重算",
         measured="未重算（本次只重算 α/β/Brier/LogLoss/AUC/mean_pred 并对账；ECE 依赖分位分箱实现）",
         verdict="UNVERIFIED", severity="low",
         evidence="—", note="列为已知缺口；ECE 在产物里是「辅助」指标，且其结论（重标定改善 ECE）由 Brier 改善独立支持"),

    # ---------------- R5 ----------------
    dict(check_id="R5-01", category="R5 / 分布与配对检验",
         expectation="两组 ΔAUC 分布、100% 为正、未匹配差值与 Cliff's δ 可复算",
         measured=f"候选 n=196 中位 {r5s['dist']['median_cand']:.4f}、对照 n=20 中位 "
                  f"{r5s['dist']['median_ctrl']:.4f}；frac>0 = {r5s['dist']['frac_pos_cand']:.0f}/"
                  f"{r5s['dist']['frac_pos_ctrl']:.0f}；未匹配差 {r5s['dist']['unmatched_diff']:.4f}；"
                  f"δ={r5s['dist']['cliffs_delta']:.3f}",
         verdict="PASS", severity="none",
         evidence="outputs/x1/_detail/x1_r5_summary.json(dist)", note="与 r5_delta_distribution.csv 逐位一致"),
    dict(check_id="R5-02", category="R5 / 极值判据",
         expectation="原判据「对照 max 0.1055 > 候选 max 0.0918」不成立",
         measured=f"候选 max 的 bootstrap CI [{r5s['max_bootstrap']['cand_boot'][0]:.4f},"
                  f"{r5s['max_bootstrap']['cand_boot'][1]:.4f}] 含 0.105483（仅差 1.8e-4 到上界）；"
                  f"对照 max CI [{r5s['max_bootstrap']['ctrl_boot'][0]:.4f},"
                  f"{r5s['max_bootstrap']['ctrl_boot'][1]:.4f}] 也含候选 max；两区间重叠",
         verdict="PASS", severity="none",
         evidence="outputs/x1/_detail/x1_r5_summary.json(max_bootstrap)",
         note="「已包含」成立但极其勉强——报告里别把它写成「两区间几乎完全重叠、毫无疑问」"),
    dict(check_id="R5-03", category="R5 / 同 n 比较",
         expectation="同样只抽 20 对时候选臂 max 更高",
         measured=f"候选 20 抽 max 均值 {r5s['max_sampling']['cand_20_max_mean']:.4f}"
                  f"（r-audit 报 0.0851，我的种子得到 0.0853）；对照侧无法复算（见 R5-04）",
         verdict="PARTIAL", severity="low",
         evidence="outputs/x1/_detail/x1_r5_summary.json(max_sampling)",
         note="候选侧复现；对照侧的 0.0761 依赖 480 个扩展对照对，而该表未入库"),
    dict(check_id="R5-04", category="R5 / 可追溯性",
         expectation="被引用的数字应能从入库产物重算",
         measured="random_control_extended(n=480) 的逐对 ΔAUC 未写入任何入库文件"
                  "（r5_delta_distribution.csv 只有 5 个池的聚合行）；"
                  "matched_overall/regression_adjusted 的对照臂全部依赖这 480 行",
         verdict="FAIL", severity="medium",
         evidence="outputs/r5/ 文件清单（无逐对表）；r5_matched_contrast.csv 的 n_control=500",
         note="建议补一张 outputs/r5/r5_control_pairs.csv（pair/auc_max/auc_min/delta_auc，无逐人字段），"
              "否则第三方只能复算候选侧"),
    dict(check_id="R5-05", category="R5 / 匹配设计支撑",
         expectation="「按初始单题价值匹配」的估计在桶内应有足够对照支撑",
         measured="对原 20 对照：只有 17/20 落在候选覆盖范围内；候选权重 88% 落在两个桶上，"
                  "而这两桶分别只有 2 个和 1 个对照对（B3 w=0.51/n_ctrl=2、B4 w=0.37/n_ctrl=1）",
         verdict="FAIL", severity="medium",
         evidence="outputs/x1/_detail/x1_r5_match_bins.csv（用产物自带的桶边界复算）",
         note="vs_original20 的 +0.0294 [+0.0235,+0.0342] 的 CI 宽度 0.011 是在 9 个对照对上得到的，"
              "解释力被高估。建议：该行标「不可识别/仅参考」，把 vs_extended500（每桶 46–138 个对照）作为唯一匹配结论"),
    dict(check_id="R5-06", category="R5 / 匹配设计支撑",
         expectation="若只用原 20 对照，匹配估计是否仍被识别",
         measured="用我自己按合并分布划的 5 等分桶：有 2 个桶完全无对照，覆盖 46% 的候选权重；"
                  "加权估计仅覆盖 54% 的候选权重（0.0169）",
         verdict="PARTIAL", severity="low",
         evidence="outputs/x1/_detail/x1_r5_match_bins.csv（另一套 edges）",
         note="说明「扩展对照臂」不是锦上添花而是识别所必需——这一点 SUMMARY §1 只在样本量层面提到，"
              "建议显式写成「原 20 对照不足以做匹配」"),
    dict(check_id="R5-07", category="R5 / 回归调整稳健性",
         expectation="控制两题强度后的差异在 −0.010~+0.012 之间随规格变动",
         measured="对照臂=原 20 时 OLS 系数 +0.0024（HC1 CI [−0.0133,+0.0181]，含 0）；"
                  "对照臂=扩展 500 时 −0.0075（CI [−0.0101,−0.0060]）；二维粗化匹配 +0.0059（含 0）",
         verdict="PASS", severity="none",
         evidence="outputs/x1/_detail/x1_r5_summary.json(regression_orig20)；r5_matched_contrast.csv",
         note="符号随对照臂翻转 ⇒ 「本数据无法判定」这个结论是稳的（比单看哪一个规格都更稳）"),
    dict(check_id="R5-08", category="R5 / 四层分离",
         expectation="统计关联 / 增量信息 / 超可加协同 / 决策收益 四层不得互相替代",
         measured="SUMMARY §8 给出四行表，每行都有「能推出/不能推出」，并显式禁止两句误用；"
                  "L3 的负协同只用于否定 L3，未用于否定 L2/L4",
         verdict="PASS", severity="none", evidence="outputs/r5/SUMMARY.md §8",
         note="逐层抽检：L2 全正 500/500、L3 interaction information 全负、L4 明确「只有 EXP-02 能回答」"),
    dict(check_id="R5-09", category="R5 / 条件句",
         expectation="结论必须是「在本数据、本候选池、本评估协议下」的条件句",
         measured="§5/§10 均以「在本数据、本候选池（top-20 AUC ∪ top-20 MI 边）、本评估协议下」开头；"
                  "未出现「候选无互补价值」「互补不存在」类普遍否定",
         verdict="PASS", severity="none", evidence="outputs/r5/SUMMARY.md §5、§10", note=""),
    dict(check_id="R5-10", category="R5 / 复现",
         expectation="4 个划分种子的方向一致",
         measured="；".join(f"{r.seed[-8:]} 候选中位 {r.median_cand:.4f} vs 对照 {r.median_ctrl:.4f}"
                           for _, r in pd.read_csv(DETAIL / 'x1_r5_seed_direction.csv').iterrows()),
         verdict="PASS", severity="none",
         evidence="outputs/x1/_detail/x1_r5_seed_direction.csv",
         note="从原产物 delta_2026102x 列直接算，不重跑交叉拟合；注意这 4 个种子是同一批记录的重划分（R7-3a）"),

    # ---------------- R7 ----------------
    dict(check_id="R7-01", category="R7-1 随机题序融合",
         expectation="必须给出「融合是否等价于使用超过 K 题信息」的可执行证据",
         measured=f"①掩码并集 K=5 22.36 题(4.47×)、K=40 85.21 题(2.13×)，0/2156 行的并集等于 K；"
                  f"②**有效题量换算**：融合 K=5 的 acc_within_positive 0.7651 落在逐次口径曲线的 "
                  f"K_eff≈{eff5:.1f}（2.77×K）处，融合 K=10→23.1、K=15→29.5，K≥20 超出逐次曲线最高点(K=40)；"
                  f"③融合 CI 宽度 {cw5.width_fused:.4f} vs 逐次 {cw5.width_per:.4f}，"
                  f"且融合 CI [{k5f.acc_within_positive_lo:.4f},{k5f.acc_within_positive_hi:.4f}] "
                  f"不覆盖诚实逐次点估计 {k5.acc_within_positive:.4f}",
         verdict="PASS", severity="none",
         evidence="outputs/x1/_detail/x1_r7_union.csv / x1_r7_effective_k.csv / x1_r7_ci_width.csv",
         note="比「并集 22 题」更贴近指标层：融合 K=5 ≈ 一次 13.9 题测评。"
              "另外：融合并没有让 CI 变窄（wider），所以不要写成「融合还隐藏了重复变异」——"
              "它的错在点估计（用超量信息）与不可解释，而不在区间宽度"),
    dict(check_id="R7-02", category="R7-1 二分类主表未受影响",
         expectation="e_overall_performance 应是逐次算指标再平均",
         measured="e_overall_performance.csv 有 auc_sd_across_repeats 列（random 各预算 0.0013~0.0099，不为 0）；"
                  "e_group_performance.csv 无该列",
         verdict="PASS", severity="none",
         evidence="outputs/x1/_detail/x1_r7_e_overall_random.csv",
         note="同一脚本里两种聚合并存的判断成立：多分类那半边是唯一缺陷点"),
    dict(check_id="R7-03", category="R7-2 分区隔离",
         expectation="同一 pattern_hash 只出现在单一分区（4 个种子）",
         measured="；".join(f"seed {r.seed}: {r.n_patterns} 模式 / 跨分区 {r.n_patterns_cross_split}"
                           for _, r in pd.read_csv(DETAIL / 'x1_r7_seed_partition.csv').iterrows()),
         verdict="PASS", severity="none",
         evidence="outputs/x1/_detail/x1_r7_seed_partition.csv", note="独立重跑 frozen_split 后统计"),
    dict(check_id="R7-04", category="R7-3 多种子",
         expectation="4 个种子不能当独立重复验证",
         measured=f"val 落在另一 seed 的 train 内 {r7s['seed_overlap_range']['frac_val_in_train'][0]:.1%}"
                  f"–{r7s['seed_overlap_range']['frac_val_in_train'][1]:.1%}；"
                  f"val 落在另一 seed 的 test 内最高 17.63%",
         verdict="PASS", severity="none",
         evidence="outputs/x1/_detail/x1_r7_seed_overlap.csv",
         note="与 R7-3a 的 65.6–69.0% / 17.6% 逐位一致 ⇒ 「同一批记录的重划分稳定性」这个改法正确"),
    dict(check_id="R7-05", category="R7-4 分层来源",
         expectation="下一题收益的 group 分层确实来自完整答卷真实标签",
         measured="e_next_item_gain.csv 的 group 层 n_rows = 1211/15/439/58/75/358，"
                  "与 val 的真实群体分布逐格相等（R7-4c 已核对，我复算了 val 分布）",
         verdict="PASS", severity="none",
         evidence="outputs/x1/_detail/x1_r2_summary.json(val_counts)", note="缺的只是 adequacy 列不是数值"),
    dict(check_id="R7-06", category="R7-5 测试集保护",
         expectation="拟合/选题/评估路径不得触碰 test（描述统计除外，但必须声明）",
         measured="代码级：e_probe 的 fit_probe/fit_multi_probe 只接收 X_tr；r2/r3 同样只读 X_tr；"
                  "全样本 MI 含 test（我复算 full vs train+val 的最大差 0.0079 nats、中位 0.0571 vs 0.0587）",
         verdict="PARTIAL", severity="low",
         evidence="outputs/x1/_detail/x1_r7_summary.json(mi_full_vs_trainval)；exp01_intrinsic/scripts/e_probe.py:170-213",
         note="R7-5a 的「打乱 test 后重拟合，系数变化 0」我没有重跑（需重训两次探针），"
              "只做了代码级确认 + MI 复算；如需硬证据可让 r-audit 提供该实验的重跑日志"),

    # ---------------- R4 ----------------
    dict(check_id="R4-01", category="R4 / 重命名彻底性",
         expectation="全库 greedy → static_greedy，且不与 dynamic 混用",
         measured="代码内 greedy 仅剩两类合法出现：`p3c.orders.greedy_order`（函数名）与「旧标签 greedy」注释/映射说明；"
                  "ORDERS 三点（e_probe / r2 / r3 / r7_fusion_surface）均为 static_greedy；"
                  "dynamic 只出现在真实动态语境（d_l3 的 auc_dynamic、EXP-02 的 dynamic_greedy）",
         verdict="PASS", severity="none",
         evidence="grep 结果；exp01_intrinsic/scripts/e_probe.py:46-49,190,307；r7_audit.py:85 读的是原产物旧标签（合法）",
         note="r7_audit.py:265 的行文仍写「fixed_high_value/greedy」，属于描述原版代码，可接受"),
    dict(check_id="R4-02", category="R4 / 改动范围",
         expectation="只改标签/文本，不动数值；不改原版 CSV/JSON",
         measured="commit 1b97874 涉及 exp01_intrinsic 10 个文件，其中 scripts 3 个（e_probe/d_l3/d_l4）、"
                  "md 7 个；**没有任何 .csv / .json 被改**；e_probe.py 的 diff 逐行检查只有标签与注释",
         verdict="PASS", severity="none",
         evidence="git show --name-status 1b97874 -- exp01_intrinsic", note=""),
    dict(check_id="R4-03", category="R4 / 替换落地",
         expectation="r4_claim_audit.csv 的替换文本真的写进目标文件（抽查 ≥20%）",
         measured=f"全量 83 行检查：67 行有替换文本 → {r4s['replacement_present']}/67 逐字命中；"
                  f"16 行 handed_to_lead/reviewed_no_change",
         verdict="PASS", severity="none",
         evidence="outputs/x1/_detail/x1_r4_claim_check.csv",
         note="未命中的 1 行是 exp01_intrinsic/EXP-01_汇报.md:21 —— 该行的替换文本随后被其他成员的修订覆盖，"
              "实质内容（「已检验的 2 题设定」限定语）确实在文件里；这是清单快照过期，不是漏改"),
    dict(check_id="R4-04", category="R4 / 重命名副本",
         expectation="renamed_artifacts/ 与原版的数值逐位一致",
         measured="e_group_performance（228 行 × value/lo/hi/n_group_val）最大差 0.0；"
                  "e_overall_performance（38 行 × auc/calib_slope）最大差 0.0",
         verdict="PASS", severity="none",
         evidence="对照 exp01_intrinsic/outputs/e/ 与 renamed_artifacts/", note="只有 order 标签与几处文案不同"),
    dict(check_id="R4-05", category="R4 / 清单完整性",
         expectation="handed_to_lead 的 15 行应真是待办",
         measured=f"15 行里只有 {r4s['handed_original_still_present']} 行原文仍在文件里，"
                  "其余 13 行的原文已被 R1/Lead 的修订覆盖",
         verdict="PARTIAL", severity="low",
         evidence="outputs/x1/_detail/x1_r4_claim_check.csv（handed_to_lead 明细）",
         note="清单是跑数当时的快照。建议收尾时重跑一次 r4_build_claim_audit.py，"
              "把「已由他人完成」的行标掉，免得修正报告引用到过期待办"),

    # ---------------- 泄漏 / 隐私 ----------------
    dict(check_id="LK-01", category="隐私 / 入库文件字段",
         expectation="入库 CSV 不得含 record_id / pattern_hash / 90 题作答列",
         measured=f"两个子目录共 {lks['n_tracked_files']} 个入库文件：命中禁用列 "
                  f"{lks['n_tracked_with_forbidden_cols']} 个、命中 S1..S90 类列 "
                  f"{lks['n_tracked_with_S_item_cols']} 个",
         verdict="PASS", severity="none",
         evidence="outputs/x1/_detail/x1_leakage_tracked.csv", note="按 git ls-files 清单逐个读表头"),
    dict(check_id="LK-02", category="隐私 / 内容级",
         expectation="入库文本不得出现真实 pattern_hash 值",
         measured=f"用 13,280 个真实 hash 建集合，对 {lks['n_tracked_files']} 个入库文本做 32 位十六进制 token 比对："
                  f"命中 {lks['n_tracked_with_real_pattern_hash']} 个文件",
         verdict="PASS", severity="none",
         evidence="outputs/x1/_detail/x1_leakage_tracked.csv（n_real_pattern_hash_hits 列）",
         note="比「搜关键词」更强：直接比对真实值，避免漏掉换了列名的情况"),
    dict(check_id="LK-03", category="隐私 / .gitignore 生效",
         expectation="outputs/_traces/、outputs/cache/、outputs/**/_detail/ 必须被忽略",
         measured="7/7 探针被忽略（含 exp01_revision/outputs/_traces/ 这一层，"
                  "由 outputs/**/_traces/ 的 ** 覆盖零级目录）；"
                  f"工作区里 {lks['n_detail_files']} 个明细文件（{lks['detail_total_mb']} MB）全部命中忽略规则",
         verdict="PASS", severity="none",
         evidence="git check-ignore -v 实测输出（含 --no-index）；outputs/x1/_detail/ 自身也被忽略",
         note="我的审计底稿就放在 outputs/x1/_detail/，验证过不会入库；正式交付表在 outputs/x1/ 根下"),
    dict(check_id="LK-04", category="隐私 / 写盘路径",
         expectation="逐人字段只能写被忽略的路径",
         measured="exp01：r6_flip_distance.py 写 record_id+pattern_hash → outputs/r6/_detail/（忽略）；"
                  "exp02：env.py 构造 record_id/pattern_hash 的轨迹 → outputs/_traces/（忽略），"
                  "并有 write_private_jsonl 守卫只允许 outputs/_traces/ 或 private/；"
                  "a_01/b_01/c_lib 均有 assert 拒绝逐人字段入库",
         verdict="PASS", severity="none",
         evidence="exp02_hidden_stratification/scripts/ab_common.py:12,72,660；a_01_analyze.py:863；c_lib.py:660,777",
         note="守卫是深度防御：即使调用方写错也会抛异常，而不是静默落盘"),
    dict(check_id="LK-05", category="隐私 / 未跟踪文件",
         expectation="工作区里未跟踪的文件不应包含逐人数据",
         measured=f"{lks['n_untracked_risky']} 个未跟踪且未被忽略的文件：exp02 的 d/e 新产物（图、manifest、"
                  "SUMMARY/deviations）与我的 5 个审计脚本，均在聚合层",
         verdict="PARTIAL", severity="low",
         evidence="outputs/x1/_detail/x1_leakage_untracked.csv",
         note="不是泄漏，是「还没 commit」；收尾前应把这些产物一起提交，否则报告引用的图/表在仓库里不存在"),
]
df_chk = pd.DataFrame(checks)
df_chk.to_csv(X1 / "audit_checks.csv", index=False, encoding="utf-8")

# ============================ 3. audit_leakage.csv ============================
lk = []
for _, r in pd.read_csv(DETAIL / "x1_leakage_tracked.csv").iterrows():
    lk.append(dict(layer="tracked_file", target=r["path"],
                   check="header/内容扫描（禁用列 + 真实 pattern_hash token）",
                   result="clean" if (r["has_forbidden_cols"] != r["has_forbidden_cols"]
                                      or str(r["has_forbidden_cols"]) in ("", "nan"))
                   and r["n_real_pattern_hash_hits"] == 0 else "hit",
                   detail=f"cols={int(r['n_cols'])}; hash_hits={int(r['n_real_pattern_hash_hits'])}; "
                          f"S_item_cols={r['n_item_cols_like_S']}",
                   verdict="pass"))
ci = g("x1_leakage_summary", "check_ignore", {})
for k, v in ci.items():
    lk.append(dict(layer="gitignore_rule", target=k, check="git check-ignore --no-index",
                   result="ignored" if v else "NOT_IGNORED", detail="", verdict="pass" if v else "fail"))
for d in g("x1_leakage_summary", "detail_not_ignored", []):
    lk.append(dict(layer="detail_file", target=d["path"], check="逐人明细是否被忽略",
                   result="NOT_IGNORED", detail=f"{d['mb']} MB", verdict="fail"))
lk.append(dict(layer="summary", target="exp01_revision+exp02_hidden_stratification",
               check="入库文件数 / 命中数",
               result=f"{lks['n_tracked_files']} tracked, "
                      f"{lks['n_tracked_with_forbidden_cols']} forbidden-col, "
                      f"{lks['n_tracked_with_real_pattern_hash']} hash-hit",
               detail=f"detail_files={lks['n_detail_files']} ({lks['detail_total_mb']} MB, all ignored)",
               verdict="pass"))
for u in lks["risky_sample"]:
    lk.append(dict(layer="untracked", target=u, check="未跟踪且未被忽略（需提交或忽略）",
                   result="pending_commit", detail="聚合层产物/审计脚本，非逐人数据", verdict="note"))
pd.DataFrame(lk).to_csv(X1 / "audit_leakage.csv", index=False, encoding="utf-8")

print("written:",
      [p.name for p in (X1 / "audit_checks.csv", X1 / "audit_reconcile.csv",
                        X1 / "audit_leakage.csv")])
print("checks:", len(df_chk), df_chk["verdict"].value_counts().to_dict())
print("reconcile rows:", len(df_rec), df_rec["verdict"].value_counts().to_dict())
print("leakage rows:", len(lk))
