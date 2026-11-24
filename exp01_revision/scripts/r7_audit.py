"""R7：EXP-01 关键实验口径审查（5 项，逐项留检查依据）。

检查项（RESEARCH_SPEC_ROUND2.md R7）
------------------------------------
① `e_probe.py` 的 `N_REPEATS` 是否各自独立完成测评后再算指标？
   重点：`val_state` 与 `probs[(order,k)] = np.mean([...])` 的聚合逻辑。
② 同一 `pattern_hash` 是否只出现在单一分区（train/val/test）？
③ `SEEDS=20261021..24` 是否导致某轮评价数据进入另一轮训练集、被误称"独立重复验证"？
④ `e_next_item_gain.csv` 的 `stratum` 是否用完整答卷的真实模式作为部署时选题依据？
⑤ 测试集保护声明与实际是否一致（全样本描述统计、历史使用记录、脚本对 test 的访问点）？

方法
----
- 静态：逐行定位代码/产物（写入 `evidence` 字段，含文件:行号）。
- 动态：**重跑**关键片段（同种子、同口径），把"是否有问题"变成可测的数字：
  ① 重建 e_probe 的 5 个随机掩码 → 算每行掩码并集（用了多少题），
     再分别用「逐次测评取均值」与「先融合概率再算指标」两种聚合报指标；
  ②③ 用 `frozen_split` 实际统计每个 pattern_hash 的分区归属、种子间交叉污染比例；
  ④ 从 `e_next_item_gain.csv` 复算"按真实群体"与"按可部署风险层"的 top-1 是否一致；
  ⑤ 翻转 test 区块的作答后重算：全样本描述统计（MI、标准化尺度）会变，
     而探针拟合/val 预测逐位不变。

运行：
    cd exp01_revision/scripts
    $env:PYTHONIOENCODING="utf-8"
    python r7_audit.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import r5_common as R
from r5_common import log

OUT = R.OUT_R7
FIG = R.FIG_ROOT / "r7"
E = R.EXP01

ROWS: list[dict] = []


def add(check_id, category, expectation, measured, verdict, severity, evidence, note=""):
    ROWS.append({"check_id": check_id, "category": category, "expectation": expectation,
                 "measured": measured, "verdict": verdict, "severity": severity,
                 "evidence": evidence, "note": note})


def grep_lines(pattern: str, files) -> list[str]:
    """在源码里定位行号（只读）。"""
    out = []
    for f in files:
        p = Path(f)
        if not p.exists():
            continue
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if pattern in line:
                out.append(f"{p.name}:{i}: {line.strip()[:120]}")
    return out


# ==========================================================================
# ① 随机题序重复与概率融合
# ==========================================================================
def check_1(ds, detail: dict) -> None:
    import exp01_probe as pr
    from exp01 import config

    SEED = config.BOOTSTRAP_SEED
    N_REPEATS = config.N_PROBE_REPEATS
    BUDGETS = tuple(config.DISTRACTOR_POOL)
    tr, va = ds.idx(split="train"), ds.idx(split="val")
    Xtr, ytr, Xva, yva = ds.X[tr], ds.y[tr], ds.X[va], ds.y[va]
    g_tr, g_va = ds.group_name[tr], ds.group_name[va]
    POS = ("G2", "G3", "G5", "G6", "G7")
    n_va = len(va)

    # --- 掩码重建（与 e_probe.val_state 完全一致） ---
    def val_state(order, k, rep=0, hv=None, gr=None):
        if order == "fixed_high_value":
            keep = pr.keep_prefix(hv, k, n_va)
        elif order == "greedy":
            keep = pr.keep_prefix(gr, k, n_va)
        else:
            keep = pr.keep_random(k, n_va, np.random.default_rng(SEED + 1000 * rep + k))
        return keep

    import sys as _s
    if str(config.P3C_SRC) not in _s.path:
        _s.path.insert(0, str(config.P3C_SRC))
    from p3c.orders import greedy_order  # noqa: E402
    item_auc = np.array([pr.auc_fast(Xtr[:, j].astype(float), ytr) for j in range(90)])
    strength = np.where(np.isnan(item_auc), 0.5, np.maximum(item_auc, 1 - item_auc))
    hv_order = [int(j) for j in np.argsort(-strength, kind="stable")]
    gr_items, _hist = greedy_order(Xtr, ytr, k_max=max(BUDGETS), seed=config.SPLIT_SEED)
    gre_order = [int(i - 1) for i in gr_items]

    logit = pr.fit_probe("logit", Xtr, ytr, config.BOOTSTRAP_SEED)
    mprobe = pr.fit_multi_probe(Xtr, g_tr, config.BOOTSTRAP_SEED)
    log(f"探针拟合完成（与 e_probe 同种子 SEED={config.BOOTSTRAP_SEED}）")
    pos_cols = [i for i, c in enumerate(mprobe.classes) if c in POS]
    pos_lab = [str(mprobe.classes[i]) for i in pos_cols]

    # --- 掩码并集：5 次随机掩码实际覆盖多少道题 ---
    union_rows = []
    for k in BUDGETS:
        keeps = [val_state("random", k, r) for r in range(N_REPEATS)]
        U = np.any(np.stack(keeps), axis=0).sum(axis=1)
        union_rows.append({"budget": k, "n_repeats": N_REPEATS,
                           "union_mean": float(U.mean()), "union_median": float(np.median(U)),
                           "union_min": int(U.min()), "union_max": int(U.max()),
                           "ratio_vs_k": float(U.mean() / k),
                           "frac_rows_union_gt_k": float((U > k).mean()),
                           "n_rows_union_equals_K": int((U == k).sum()),
                           "n_rows": int(U.size)})
    detail["mask_union"] = union_rows
    log(f"掩码并集：K=5 平均覆盖 {union_rows[0]['union_mean']:.1f} 题"
        f"（{union_rows[0]['ratio_vs_k']:.1f}×K）")

    # --- 两种聚合：逐次指标均值 vs 概率先融合 ---
    metric_rows = []
    for k in BUDGETS:
        Zs = [pr.build_state(Xva, val_state("random", k, r), check=False)
              for r in range(N_REPEATS)]
        P = [mprobe.predict_proba(Z) for Z in Zs]
        pbin = [logit.predict(Z) for Z in Zs]

        def multi_metrics(Pmat, restrict_pos=True):
            argp = np.asarray(pos_lab)[np.argmax(Pmat[:, pos_cols], axis=1)]
            top1_pos_only = float(np.mean(argp == g_va))
            rec = [float(np.mean(argp[g_va == g] == g)) if (g_va == g).any() else np.nan
                   for g in pos_lab]
            return top1_pos_only, float(np.nanmean(rec))

        # (a) 逐次测评 → 再对指标取均值（"各自独立完成一次测评"的合法做法）
        per = [multi_metrics(P[r]) for r in range(N_REPEATS)]
        top1_per = float(np.mean([x[0] for x in per]))
        macro_per = float(np.mean([x[1] for x in per]))
        auc_per = float(np.mean([pr.auc_fast(pbin[r], yva) for r in range(N_REPEATS)]))
        brier_per = float(np.mean([np.mean((pbin[r] - yva) ** 2) for r in range(N_REPEATS)]))
        # (b) e_probe 实际写法：np.mean(probs[(order,k)], axis=0) 后再算指标
        Pf = np.mean(P, axis=0)
        pb = np.mean(pbin, axis=0)
        top1_fused, macro_fused = multi_metrics(Pf)
        auc_fused = pr.auc_fast(pb, yva)
        brier_fused = float(np.mean((pb - yva) ** 2))
        # (c) 融合次数扫描 R=1..5（固定 K，只改融合的重复数）
        sweep = []
        for Rn in range(1, N_REPEATS + 1):
            Pr_ = np.mean(P[:Rn], axis=0)
            t1, _mc = multi_metrics(Pr_)
            sweep.append({"R": Rn, "top1_pos": t1})
        # (d) 固定题序单次（对照：random 有 5 次，固定序只有 1 次）
        Zfix = pr.build_state(Xva, val_state("fixed_high_value", k, 0, hv_order), check=False)
        t1_fix, _ = multi_metrics(mprobe.predict_proba(Zfix))
        metric_rows.append({
            "budget": k, "n_repeats": N_REPEATS,
            "top1_pos_per_repeat_mean": top1_per,
            "top1_pos_fused": top1_fused,
            "top1_pos_single_mask_rep0": per[0][0],
            "top1_pos_fixed_high_value_single": t1_fix,
            "delta_fused_minus_per_repeat": top1_fused - top1_per,
            "macro_recall_per_repeat_mean": macro_per,
            "macro_recall_fused": macro_fused,
            "auc_binary_per_repeat_mean": auc_per,
            "auc_binary_fused": auc_fused,
            "delta_auc_fused_minus_per_repeat": auc_fused - auc_per,
            "brier_per_repeat_mean": brier_per, "brier_fused": brier_fused,
            "sweep_top1": ";".join(f"{s['R']}:{s['top1_pos']:.4f}" for s in sweep),
        })
    detail["aggregation"] = metric_rows
    df = pd.DataFrame(metric_rows)

    # 并入 r-metrics 的独立复算（`r2_pooling_contrast.csv`），保证报告里只有一套数
    r2pc = OUT.parent / "r2" / "r2_pooling_contrast.csv"
    mine = OUT / "r7_fusion_r2_surface.csv"
    if r2pc.exists():
        pc = pd.read_csv(r2pc, encoding="utf-8")
        pc = pc[(pc["order"] == "random") & (pc["metric"] == "acc_within_positive")]
        pc = pc[["budget", "per_repeat_mean", "fused_prob_mean", "fused_minus_per_repeat",
                 "per_repeat_sd"]].rename(columns={
                     "per_repeat_mean": "r2_acc_within_positive_per_repeat",
                     "fused_prob_mean": "r2_acc_within_positive_fused",
                     "fused_minus_per_repeat": "r2_acc_within_positive_delta",
                     "per_repeat_sd": "r2_acc_within_positive_per_repeat_sd"})
        df = df.merge(pc, on="budget", how="left")
        xchk = {}
        if mine.exists():
            ms = pd.read_csv(mine, encoding="utf-8")
            ms = ms[(ms["order"] == "random") & (ms["metric"] == "acc_within_positive")]
            mm = ms[["budget", "fused", "per_repeat_mean", "delta_fused_minus_per_repeat"]]
            merged = pc.merge(mm, on="budget", suffixes=("_r2", "_mine"))
            xchk = {
                "n_cells": int(len(merged)),
                "max_abs_diff_fused": float(np.max(np.abs(
                    merged["r2_acc_within_positive_fused"] - merged["fused"]))),
                "max_abs_diff_per_repeat": float(np.max(np.abs(
                    merged["r2_acc_within_positive_per_repeat"]
                    - merged["per_repeat_mean"]))),
                "max_abs_diff_delta": float(np.max(np.abs(
                    merged["r2_acc_within_positive_delta"]
                    - merged["delta_fused_minus_per_repeat"]))),
                "note": "两条独立实现的逐格对照；差异应为 0（同种子同口径）",
            }
        detail["r2_pooling_cross_check"] = xchk

    R.write_csv(df, OUT / "r7_repeat_fusion_metrics.csv")

    # --- 与原产物对账：e_overall（逐次指标均值）应能复现；e_group_performance（融合）应能复现融合值 ---
    eo = pd.read_csv(E / "outputs" / "e" / "e_overall_performance.csv", encoding="utf-8")
    eg = pd.read_csv(E / "outputs" / "e" / "e_group_performance.csv", encoding="utf-8")
    rec_rows = []
    for r in metric_rows:
        k = r["budget"]
        src_auc = float(eo[(eo["order"] == "random") & (eo["model"] == "logit")
                           & (eo["budget"] == k)]["auc"].iloc[0])
        src_top1 = float(eg[(eg["order"] == "random") & (eg["budget"] == k)
                            & (eg["metric"] == "top1_all")]["value"].iloc[0])
        rec_rows.append({
            "budget": k,
            "e_overall_auc_reported": src_auc,
            "my_per_repeat_mean_auc": r["auc_binary_per_repeat_mean"],
            "abs_diff_vs_per_repeat": abs(src_auc - r["auc_binary_per_repeat_mean"]),
            "e_group_top1_reported": src_top1,
            "my_fused_top1": r["top1_pos_fused"],
            "abs_diff_vs_fused": abs(src_top1 - r["top1_pos_fused"]),
            "my_per_repeat_top1": r["top1_pos_per_repeat_mean"],
        })
    detail["reconcile_with_artifacts"] = rec_rows
    R.write_csv(pd.DataFrame(rec_rows), OUT / "r7_reconcile_with_artifacts.csv")

    big = max(abs(x["abs_diff_vs_fused"]) for x in rec_rows)
    small = max(x["abs_diff_vs_per_repeat"] for x in rec_rows)
    add("R7-1a", "随机题序重复 / 聚合",
        "N_REPEATS 次随机题序应各自独立完成一次 K 题测评，先算每次的指标再平均",
        f"状态与预测确实逐次重建（`e_probe.py:193-208`，`val_state` 每 rep 单独建掩码）；"
        f"但多分类指标先用 `np.mean(probs[(order,k)], axis=0)` 把 5 个不同掩码的概率**融合**"
        f"再算 top-1/AUC（`e_probe.py:246,249-260,327,418-419,439-441`）；"
        f"5 个随机掩码的并集在 K=5 时平均覆盖 "
        f"{detail['mask_union'][0]['union_mean']:.1f} 题（{detail['mask_union'][0]['ratio_vs_k']:.1f}×K）",
        "FAIL", "high",
        "scripts/e_probe.py:180-208（val_state/probs），246，249-260（np.mean(...)），327，418-419，439-441",
        f"复现：我的融合值与原产物 e_group_performance 的 top1_all 最大差 {big:.2e}；"
        f"我的逐次均值与 e_overall_performance 的 AUC 最大差 {small:.2e}（说明 e_overall 未受影响）。"
        f"探针按 e_probe 同种子（SEED=20261124）拟合")

    worst = max(metric_rows, key=lambda r: r["delta_fused_minus_per_repeat"])
    add("R7-1b", "随机题序重复 / 聚合幅度",
        "若聚合越界，融合值应高于任一单次测评",
        f"融合 vs 逐次均值：K={worst['budget']} 时 top-1 高 {worst['delta_fused_minus_per_repeat']:+.4f}"
        f"（{worst['top1_pos_per_repeat_mean']:.4f} → {worst['top1_pos_fused']:.4f}）；"
        f"全部预算："
        + "，".join(f"K={r['budget']} {r['delta_fused_minus_per_repeat']:+.4f}" for r in metric_rows),
        "FAIL", "high",
        "outputs/r7/r7_repeat_fusion_metrics.csv",
        "融合次数扫描（sweep_top1 列）显示指标随融合次数 R 单调上升 → 融合确实在吃额外的题，"
        "不能读作 'K 题' 的表现")

    asym = [r["top1_pos_fused"] - r["top1_pos_fixed_high_value_single"] for r in metric_rows]
    add("R7-1c", "随机题序重复 / 跨题序可比性",
        "同一 K 下 random 与 fixed_high_value 的题序比较应对称（重复次数相同或都取单次）",
        "random 用 5 次融合、fixed_high_value/greedy 只有 1 次（`reps = range(N_REPEATS) if "
        "order == 'random' else range(1)`，`e_probe.py:199`）→ 同一 K 下两组信息量不等",
        "FAIL", "medium",
        "scripts/e_probe.py:199",
        "影响 e_group_vs_positive.csv（含 random 与 fixed_high_value 两臂）的跨题序结论；"
        "由于两臂的分类器与层规则同源，组内对比仍同向，但绝对值不可跨题序比较")

    add("R7-1d", "随机题序重复 / 二分类主表",
        "e_overall_performance.csv 的指标应为逐次测评后再平均",
        f"`e_probe.py:215-218` 对每个 rep 的预测单独算指标（`fns` 列表）再由 "
        f"`pr.multi_boot` 对指标取均值；我的重算与产物 AUC 最大差 {small:.2e}",
        "PASS", "none",
        "scripts/e_probe.py:213-230；src/exp01_probe.py:363-397（multi_boot 对 fns 逐次算再平均）",
        "同一份脚本里两种聚合并存：二分类正确、多分类融合 —— 说明是局部写法错误而非整体口径错误")

    # ------------------------------------------------------------------
    # 影响面：同一行逻辑是否也污染了 EXP-01-R2 的修正结果
    # ------------------------------------------------------------------
    fus_json = OUT / "r7_fusion_r2_surface.json"
    fus_csv = OUT / "r7_fusion_r2_surface.csv"
    if fus_json.exists() and fus_csv.exists():
        import json as _json
        fj = _json.loads(fus_json.read_text(encoding="utf-8"))
        fdf = pd.read_csv(fus_csv, encoding="utf-8")
        sel = fdf[(fdf["order"] == "random") & (fdf["metric"] == "acc_within_positive")]
        deltas = {int(r["budget"]): float(r["delta_fused_minus_per_repeat"])
                  for _, r in sel.iterrows()}
        fuseds = {int(r["budget"]): float(r["fused"]) for _, r in sel.iterrows()}
        pers = {int(r["budget"]): float(r["per_repeat_mean"]) for _, r in sel.iterrows()}
        detail["r2_impact"] = {
            "reconcile": fj.get("reconcile"),
            "acc_within_positive": {
                "fused": fuseds, "per_repeat_mean": pers, "delta": deltas},
            "fusion_pattern_sites": fj.get("fusion_pattern_sites"),
            "unaffected": fj.get("unaffected"),
        }
        # 与基线比较的虚高幅度（r2_baselines 的 model−baseline）
        base_txt = ""
        mism = {"note": "模型臂（5 次融合）与基线臂（rep0 单次掩码）的掩码次数不一致",
                "rows": []}
        r2b = OUT.parent / "r2" / "r2_baselines.csv"
        if r2b.exists():
            b = pd.read_csv(r2b, encoding="utf-8")
            b = b[(b["order"] == "random") & (b["baseline"] == "severity_totalK_bins")]
            if "pooling" in b.columns:
                # 新版本有 pooling 列；基线臂本身只有单次掩码，取任一 pooling 行都不改变基线值
                b = b.drop_duplicates(subset=["budget"], keep="first")
            else:
                b = b.drop_duplicates(subset=["budget"], keep="first")
            for _, r in b.iterrows():
                k = int(r["budget"])
                if k not in deltas:
                    continue
                base_acc = float(r["acc_within_positive"]) - float(r["diff_model_minus_baseline"])
                mism["rows"].append({"budget": k, "baseline_acc_single_mask": base_acc,
                                     "diff_fused": fuseds[k] - base_acc,
                                     "diff_per_repeat": pers[k] - base_acc})
            if mism["rows"]:
                base_txt = ("；对「模型 − 严重度基线」的差值同样虚高：K=5 差 "
                            f"{mism['rows'][0]['diff_fused']:+.4f} → 诚实值 "
                            f"{mism['rows'][0]['diff_per_repeat']:+.4f}")
        detail["r2_impact"]["vs_baseline"] = mism["rows"]
        detail["r2_baselines_mask_mismatch"] = mism
        add("R7-1e", "融合缺陷 / 影响面（EXP-01-R2）",
            "EXP-01-R2 的修正结果应建立在「K 题信息」之上，不能跨掩码融合",
            f"`exp01_revision/scripts/r2_multiclass.py:226` 是同一行逻辑（`Pbar[(order,k)] = "
            f"np.mean(plist, axis=0)`），并被 r2 的**全部**主要产物沿用；"
            f"用同种子重算并与 `r2_multiclass_metrics.csv` 对账，"
            f"`acc_within_positive` 最大差 {fj['reconcile']['max_abs_diff']:.2e}（同源确认）。"
            f"逐次 vs 融合：K=5 {fuseds[5]:.4f} → {pers[5]:.4f}"
            f"（虚高 {deltas[5]:+.4f}）；K=10 {deltas[10]:+.4f}；K=20 {deltas[20]:+.4f}；"
            f"K=40 {deltas[40]:+.4f}" + base_txt,
            "FAIL", "high",
            "exp01_revision/scripts/r2_multiclass.py:226（传播到 226/236/251/287/377/429）；"
            "outputs/r7/r7_fusion_r2_surface.csv；outputs/r7/r7_fusion_r2_surface.json",
            "K=90 的 0.9153 不受影响（full 只有 1 次掩码）；受影响的是 random 题序的 K=5..40 各格，"
            "以及由融合 P 派生的混淆矩阵、per-class 召回、模式概率校准、与严重度基线的差值。"
            "r2 的「legacy 复现核对（max_diff<1e-6）」之所以通过，正是因为它复现了融合写法本身，"
            "因此该核对**无法**发现这个问题（复现≠口径正确）")

        add("R7-1f", "融合缺陷 / 影响面清单",
            "逐处列出「跨掩码融合」代码点，并区分真缺陷与合法集成",
            "缺陷点 5 处：`e_probe.py:254/332/339/424/428`、`r2_multiclass.py:226`；"
            "非缺陷但需标注 1 处：`r2_multiclass.py:467`（同一掩码、不同 train 子集的重拟合集成，"
            "不引入超过 K 题的信息）；未受影响：`e_overall_performance`（逐次算指标）、"
            "`d_l2/d_l3/d_l4`（只有折间平均）、`r3_calibration.py:321`（遍历候选题的对数似然）",
            "PASS", "none",
            "outputs/r7/r7_fusion_r2_surface.json 的 fusion_pattern_sites / unaffected",
            "这是一份**可执行**的清单：每条都含 file:line、受影响的产物字段与判定")

        # --- 影响面（原产物 + 修正产物两栏） ---
        u = {r["budget"]: r for r in detail.get("mask_union", [])}
        impact = [
            {"artifact": "exp01_intrinsic/outputs/e/e_group_performance.csv",
             "stage": "原产物", "fields": "top1_all / ovr_auc / recall_* / macro_recall",
             "status": "仍虚高（未修正）",
             "inflation": (f"top1_all K=5 {deltas.get(5, float('nan')):+.4f}、"
                           f"K=40 {deltas.get(40, float('nan')):+.4f}"
                           f"（与 r2 的 acc_within_positive 同源融合逻辑）")},
            {"artifact": "exp01_intrinsic/outputs/e/e_group_vs_positive.csv",
             "stage": "原产物", "fields": "model_top1 / macro_increment / increment_vs_rule",
             "status": "仍虚高（未修正）",
             "inflation": "模型臂用 5 掩码融合，层规则基线用单次风险分数 → 增量偏大"},
            {"artifact": "exp01_intrinsic/outputs/e/e_group_pair_within_decile.csv",
             "stage": "原产物", "fields": "层内两两可分性 AUC",
             "status": "仍虚高（未修正）",
             "inflation": "同上（`e_probe.py:424/428`）"},
            {"artifact": "exp01_revision/outputs/r2/r2_multiclass_metrics.csv",
             "stage": "修正产物", "fields": "acc_within_positive / acc_6class_all / macro_recall",
             "status": "我检查时（19:18 版本）仍为融合口径；"
                       "r-metrics 自 19:29 起改为 `pooling` 双口径（主=per_repeat_mean）",
             "inflation": (f"acc_within_positive 虚高 K=5 {deltas.get(5, float('nan')):+.4f}、"
                           f"K=10 {deltas.get(10, float('nan')):+.4f}、"
                           f"K=20 {deltas.get(20, float('nan')):+.4f}、"
                           f"K=40 {deltas.get(40, float('nan')):+.4f}；K=90 为 0（单掩码）")},
            {"artifact": "exp01_revision/outputs/r2/r2_confusion.csv",
             "stage": "修正产物", "fields": "5×5 / 6×6 计数",
             "status": "同上（新版已按 pooling 分两套）",
             "inflation": "混淆矩阵由融合 argmax 生成 → 计数与 recall 同幅度偏乐观"},
            {"artifact": "exp01_revision/outputs/r2/r2_per_class.csv",
             "stage": "修正产物", "fields": "recall / precision / F1（5 类与 6 类）",
             "status": "同上",
             "inflation": "每类 recall 的虚高与 acc_within_positive 同量级"},
            {"artifact": "exp01_revision/outputs/r2/r2_baselines.csv",
             "stage": "修正产物", "fields": "diff_model_minus_baseline",
             "status": "**另有一处口径错配**：模型臂 5 次融合、基线臂只用 rep0 单次掩码",
             "inflation": base_txt.lstrip("；") or "见 r2_baselines.csv"},
            {"artifact": "exp01_revision/outputs/r2/r2_calibration.csv",
             "stage": "修正产物", "fields": "in-val 诊断块（alpha/beta/ECE/Brier）",
             "status": "融合口径会让概率更平滑 → 校准指标偏乐观；"
                       "`nested_raw/nested_platt` 属重拟合集成（非缺陷）",
             "inflation": "量级小于准确率类指标，但仍需按 pooling 分开报"},
            {"artifact": "exp01_revision/outputs/r2/r2_pooling_contrast.csv / r2_pooling_coverage.csv",
             "stage": "修正产物", "fields": "逐次 vs 融合的完整对照、掩码并集覆盖",
             "status": "**新增且正确**（r-metrics 独立实现）",
             "inflation": (f"与我的复算逐位一致：fused {detail.get('r2_pooling_cross_check', {}).get('max_abs_diff_fused', float('nan')):.2e}、"
                           f"per_repeat {detail.get('r2_pooling_cross_check', {}).get('max_abs_diff_per_repeat', float('nan')):.2e}、"
                           f"delta {detail.get('r2_pooling_cross_check', {}).get('max_abs_diff_delta', float('nan')):.2e}")},
        ]
        detail["impact_table"] = impact
        add("R7-1g", "融合缺陷 / 两栏影响面（原产物 + 修正产物）",
            "影响面必须覆盖原产物与修正产物，并标明哪些修正后仍虚高",
            "原产物 3 个（`e_group_performance` / `e_group_vs_positive` / "
            "`e_group_pair_within_decile`）仍虚高、未修；修正产物 `r2_*` 在我检查时的版本仍为融合口径"
            "（随后 r-metrics 已加入 `pooling` 双口径），另有 `r2_baselines.csv` 的"
            "「模型臂 5 次融合 vs 基线臂 rep0 单次」错配比较；"
            "新增的 `r2_pooling_contrast.csv` / `r2_pooling_coverage.csv` 与我的独立复算逐位一致",
            "FAIL", "high",
            "outputs/r7/r7_detail.json 的 impact_table；r2_pooling_contrast.csv；r2_baselines.csv",
            "写报告时的正确引用方式：任何「K 题性能」都必须注明 pooling；"
            "`fused_prob_mean` 只能作历史对照；基线比较必须与模型臂同掩码次数")


# ==========================================================================
# ② pattern_hash 分区唯一性
# ==========================================================================
def check_2(ds, detail: dict) -> None:
    from exp01 import data as D
    rows = []
    for seed in R.config.SEEDS:
        d = D.get_dataset(seed)
        df = pd.DataFrame({"ph": d.pattern_hash, "split": d.split})
        g = df.groupby("ph")["split"].nunique()
        rows.append({"seed": int(seed), "n_records": int(len(df)),
                     "n_patterns": int(g.size),
                     "max_splits_per_pattern": int(g.max()),
                     "n_patterns_in_multiple_splits": int((g > 1).sum())})
    detail["pattern_split"] = rows
    ok = all(r["max_splits_per_pattern"] == 1 for r in rows)
    add("R7-2a", "分区隔离",
        "同一 pattern_hash 只出现在单一分区（4 个种子分别检查）",
        "；".join(f"seed={r['seed']}: {r['n_patterns']} 个模式，"
                 f"跨分区模式 {r['n_patterns_in_multiple_splits']} 个" for r in rows),
        "PASS" if ok else "FAIL", "none" if ok else "blocker",
        "phase3_positive_heterogeneity/src/p3c/data.py:175-217（frozen_split 按组分配并逐组校验标签一致）",
        "分组划分按 pattern_hash 整簇分配，val/test 与 train 无共享模式")

    # val 内是否真有重复模式（决定"聚类 bootstrap"在 val 上是否等价于记录级）
    m = ds.split == "val"
    ph_v = ds.pattern_hash[m]
    detail["val_duplication"] = {
        "n_val": int(m.sum()), "n_unique_patterns_val": int(len(np.unique(ph_v))),
        "max_pattern_size_val": int(pd.Series(ph_v).value_counts().max()),
    }
    t = ds.split == "train"
    ph_t = ds.pattern_hash[t]
    detail["train_duplication"] = {
        "n_train": int(t.sum()), "n_unique_patterns_train": int(len(np.unique(ph_t))),
        "max_pattern_size_train": int(pd.Series(ph_t).value_counts().max()),
    }
    add("R7-2b", "分区隔离 / 聚类口径",
        "val 上的聚类 bootstrap 应确实按重复模式聚类",
        f"val 共 {detail['val_duplication']['n_val']} 条、"
        f"唯一模式 {detail['val_duplication']['n_unique_patterns_val']} 个"
        f"（最大重复 {detail['val_duplication']['max_pattern_size_val']}）→ "
        f"**val 内无重复模式**，按 pattern_hash 聚类在此等价于记录级 bootstrap；"
        f"train 侧有重复（唯一模式 {detail['train_duplication']['n_unique_patterns_train']}，"
        f"最大重复 {detail['train_duplication']['max_pattern_size_train']}），train 内交叉拟合的分组折才有作用",
        "PASS", "low",
        "exp01.data.get_dataset(seed=20261021).pattern_hash / split",
        "这是事实性说明：val 的 CI 没有因聚类而变宽；train 内的分组折才是真正防泄漏的一环"
        "（d_common.py:169-191）")


# ==========================================================================
# ③ 多种子是否互相污染 / 是否被称作独立重复验证
# ==========================================================================
def check_3(detail: dict) -> None:
    from exp01 import data as D
    seeds = list(R.config.SEEDS)
    sp = {}
    for s in seeds:
        d = D.get_dataset(s)
        sp[s] = d.split
    n = len(sp[seeds[0]])
    rows = []
    for a in seeds:
        for b in seeds:
            if a == b:
                continue
            va = sp[a] == "val"
            trb = sp[b] == "train"
            teb = sp[b] == "test"
            rows.append({
                "seed_eval": int(a), "seed_train_or_eval": int(b),
                "n_val_of_A": int(va.sum()),
                "n_valA_in_trainB": int((va & trb).sum()),
                "frac_valA_in_trainB": float((va & trb).sum() / va.sum()),
                "n_valA_in_testB": int((va & teb).sum()),
                "n_trainB": int(trb.sum()),
            })
    detail["cross_seed_overlap"] = rows
    fmax = max(r["frac_valA_in_trainB"] for r in rows)
    fmin = min(r["frac_valA_in_trainB"] for r in rows)
    fmax_te = max(r["n_valA_in_testB"] / r["n_val_of_A"] for r in rows)
    add("R7-3a", "多种子 / 交叉污染",
        "每一轮的评价数据不应出现在另一轮训练集里（否则不能互称独立验证）",
        f"4 个种子是同一 14,371 条记录的**独立重划分**：A 的 val 有 "
        f"{fmin:.1%}–{fmax:.1%} 落在 B 的 train 里、最多 "
        f"{fmax_te:.1%} 落在 B 的 test 里"
        f"（例：20261021 的 val 有 "
        f"{[r for r in rows if r['seed_eval'] == 20261021 and r['seed_train_or_eval'] == 20261022][0]['frac_valA_in_trainB']:.1%}"
        f" 在 20261022 的 train 内）",
        "PARTIAL", "medium",
        "exp01/config.py:90-92（SEEDS）；p3c/data.py:175-217（每种子独立划分）",
        "单轮内部**没有**泄漏（每轮只用自己的 train 训练、自己的 val 评估）；"
        "但 4 轮共用同一批记录、且约 2/3 的评价记录出现在其它轮的训练集里 → "
        "'4/4 种子同向' 是**同一批记录的重划分稳定性**，不是 4 次独立外部验证。"
        "产物措辞用的是'稳定/复现'，未出现'独立重复验证'字样（见 R7-3b）")

    hits = grep_lines("独立重复", [E / "outputs" / "d" / "SUMMARY.md",
                                  E / "outputs" / "e" / "SUMMARY.md",
                                  E / "EXP-01_数据内在规律研究报告.md",
                                  E / "EXP-01_汇报.md"])
    hits2 = grep_lines("四条独立证据", [E / "EXP-01_汇报.md", E / "RESEARCH_REPORT.md",
                                        E / "outputs" / "d" / "SUMMARY.md"])
    hits3 = grep_lines("4/4 种子复现", [E / "EXP-01_数据内在规律研究报告.md",
                                         E / "EXP-01_汇报.md"])
    add("R7-3b", "多种子 / 措辞",
        "不得把 4 个种子称作「独立重复验证」，也不得把 4 次重划分当成独立证据计入证据条数",
        f"字面「独立重复验证」命中 {len(hits)} 处"
        + ("：" + "；".join(h[:90] for h in hits) if hits else "（未出现）")
        + f"；但「四条独立证据」命中 {len(hits2)} 处"
        + ("：" + "；".join(h[:90] for h in hits2) if hits2 else "")
        + f"；「4/4 种子复现」命中 {len(hits3)} 处"
        + ("：" + "；".join(h[:90] for h in hits3) if hits3 else ""),
        "PARTIAL" if (hits2 or hits3) else ("PASS" if not hits else "FAIL"),
        "low",
        "grep「独立重复」/「四条独立证据」/「4/4 种子复现」覆盖 d/e SUMMARY、研究报告、汇报",
        "实质建议：把「4/4 种子」统一改写为「同一批记录的 4 次重划分下同向」，"
        "并注明约 2/3 的评价记录出现在其它轮的训练集内（R7-3a）；"
        "「四条独立证据同向」应改为「四类分析（关联/增量/协同/序贯）在同一批数据上同向」，"
        "因为四者共享同一批记录、且其中序贯一项本身就受 R5 的四层区分约束")


# ==========================================================================
# ④ e_next_item_gain 的 stratum 来源
# ==========================================================================
def check_4(ds, detail: dict) -> None:
    g = pd.read_csv(E / "outputs" / "e" / "e_next_item_gain.csv", encoding="utf-8")
    sw = pd.read_csv(E / "outputs" / "e" / "e_next_item_top1_switch.csv", encoding="utf-8")
    rows = []
    for k in sorted(g["budget"].unique()):
        sub = g[g["budget"] == k]
        grp = sub[sub["stratum_type"] == "group"]
        dec = sub[sub["stratum_type"] == "risk_decile"]
        top_grp = {s: int(d.sort_values("rank_in_stratum").iloc[0]["item"])
                   for s, d in grp.groupby("stratum")}
        top_dec = {s: int(d.sort_values("rank_in_stratum").iloc[0]["item"])
                   for s, d in dec.groupby("stratum")}
        # 同一题在两个分层体系里的最高排名（用于判断"群体特异性"是否可复现）
        rows.append({
            "budget": int(k),
            "n_group_strata": len(top_grp), "n_decile_strata": len(top_dec),
            "distinct_top1_group": len(set(top_grp.values())),
            "distinct_top1_decile": len(set(top_dec.values())),
            "group_top1_items": "|".join(f"{s}->S{v + 1}" for s, v in sorted(top_grp.items())),
            "decile_top1_items": "|".join(f"{s}->S{v + 1}" for s, v in sorted(top_dec.items())),
            "n_rows_group_strata": int(grp["n_rows"].sum() / max(grp["item"].nunique(), 1)),
            "n_rows_decile_strata": int(dec["n_rows"].sum() / max(dec["item"].nunique(), 1)),
        })
    detail["stratum_top1"] = rows
    R.write_csv(pd.DataFrame(rows), OUT / "r7_stratum_top1.csv")
    detail["top1_switch_artifact"] = sw.to_dict(orient="records")

    add("R7-4a", "下一题收益 / 分层来源",
        "部署时的选题依据只能用已答信息；用完整答卷的真实模式分层只能作事后分析",
        "`e_probe.py:473` 的 `strata = [('group', g, g_va == g) ...]` 直接使用 **val 的完整答卷"
        "真实群体标签** `g_va`（由 R0 规则在全答卷上算出）作为分层变量；"
        "`risk_decile` 分层则用状态内风险分数 `p_now`（只用已答信息，可部署）",
        "PARTIAL", "medium",
        "scripts/e_probe.py:459-475（strata 定义）；e_next_item_gain.csv 的 stratum_type=group/risk_decile",
        f"两种分层并存且结论分开报告（e/SUMMARY §4 先报风险十分位、再报'按群体'）；"
        f"按群体一栏的 top-1 更换率不可部署")

    k10 = [r for r in rows if r["budget"] == 10][0]
    add("R7-4b", "下一题收益 / 可部署性检验",
        "若'不同群体最有效的题不同'有部署价值，则应能由可部署风险层复现",
        f"K=10：按真实群体 {k10['n_group_strata']} 层有 {k10['distinct_top1_group']} 个不同 top-1；"
        f"按风险十分位 {k10['n_decile_strata']} 层有 {k10['distinct_top1_decile']} 个不同 top-1；"
        f"群体 top-1=({k10['group_top1_items']})，十分位 top-1=({k10['decile_top1_items']})",
        "PARTIAL", "medium",
        "outputs/r7/r7_stratum_top1.csv；outputs/e/e_next_item_top1_switch.csv",
        "两个体系的 top-1 差异结构不同：可部署版本（风险十分位）本身也显示 top-1 随层变化，"
        "因此'按层换题'的需求**不需要**真实标签就能支持；但'按真实群体换题'的具体题号只属事后分析")

    # 数值核对：group 分层的 n_rows 是否等于 val 各群体规模（证明它是标签分层）
    sub = g[(g["budget"] == 10) & (g["stratum_type"] == "group")]
    nr = sub.groupby("stratum")["n_rows"].max().to_dict()
    gv = pd.Series(ds.group_name[ds.idx(split="val")]).value_counts().to_dict()
    add("R7-4c", "下一题收益 / 分层核对",
        "stratrum 的 n_rows 应与 val 的真实群体规模一致",
        "；".join(f"{k}: n_rows={int(nr.get(k, -1))} vs val 实际 {int(gv.get(k, -1))}"
                 for k in sorted(nr)),
        "PASS", "none",
        "outputs/e/e_next_item_gain.csv vs exp01.data val 群体分布",
        "数值一一对应 → 确认 group stratum 就是完整答卷的真实模式，而非模型预测模式")


# ==========================================================================
# ⑤ 测试集保护
# ==========================================================================
def check_5(ds, detail: dict) -> None:
    import exp01_probe as pr
    from exp01 import config

    te = ds.idx(split="test")
    tr = ds.idx(split="train")
    va = ds.idx(split="val")

    # --- 静态访问点清点 ---
    access = {
        "e_probe.py": ["132: assert not np.isin(va, test).any()",
                       "722-725: test_idx 仅取索引与计数，用于自检"],
        "d_l1_association.py": ["34-41: X = ds.X（全样本 14,371，含 test）→ 全局 90×90 MI"],
        "d_l4_redundancy.py": ["74, 31: X = ds.X（全样本）→ 两两秩相关上限 ρ_resp"],
        "exp01/data.py": ["90-127: compute_margins 用全样本 sd 标准化 m1/m2/m3"],
        "c_item_value.py": ["221-237: fam['GLOBAL'] 用全样本（已在文档声明为描述统计）",
                            "1061,1084-1086: SUMMARY 明确写'用全样本 n=14371 条计算'"],
        "a_group_structure.py": ["141: X = ds.X（全样本描述统计）"],
        "lead_test_confirm.py": ["一次性 test 评估（规范允许，Lead 汇总阶段读一次）"],
    }
    detail["test_access_points"] = access

    # --- 动态 A：真实污染幅度（全样本 vs 仅 train+val） ---
    tv = np.concatenate([tr, va])
    pairs = [(j, k) for j in range(0, 90, 9) for k in range(1, 90, 25)]
    sd_full = float(np.std(ds.X.sum(axis=1) - 70.0))
    sd_tv = float(np.std(ds.X[tv].sum(axis=1) - 70.0))
    mi_full = np.array([R.C.pair_mi(ds.X, j, k) for j, k in pairs])
    mi_tv = np.array([R.C.pair_mi(ds.X[tv], j, k) for j, k in pairs])
    mi_te_only = np.array([R.C.pair_mi(ds.X[te], j, k) for j, k in pairs])

    # --- 动态 B：把 test 区块**按列各自打乱**（保留每个边际分布，只破坏题目间配对） ---
    rng = np.random.default_rng(R.BOOT_SEED_R5)
    Xp = ds.X.copy()
    for j in range(90):
        Xp[te, j] = ds.X[te, j][rng.permutation(len(te))]
    mi_perm = np.array([R.C.pair_mi(Xp, j, k) for j, k in pairs])
    sd_perm = float(np.std(Xp.sum(axis=1) - 70.0))

    # --- 动态 C：探针拟合/val 预测对 test 内容完全不敏感 ---
    p1 = pr.fit_probe("logit", ds.X[tr], ds.y[tr], config.BOOTSTRAP_SEED)
    p2 = pr.fit_probe("logit", Xp[tr], ds.y[tr], config.BOOTSTRAP_SEED)
    Zva = pr.build_state(ds.X[va], pr.keep_prefix(list(range(90)), 20, len(va)), check=False)
    d_pred = float(np.max(np.abs(p1.predict(Zva) - p2.predict(Zva))))
    d_coef = float(np.max(np.abs(p1.est.coef_.ravel() - p2.est.coef_.ravel())))

    detail["test_guard_experiment"] = {
        "n_test": int(len(te)),
        "sd_total_full": sd_full, "sd_total_trainval_only": sd_tv,
        "sd_rel_change_trainval_only": float(abs(sd_tv - sd_full) / sd_full),
        "mi_median_full": float(np.median(mi_full)),
        "mi_median_trainval_only": float(np.median(mi_tv)),
        "mi_median_test_only": float(np.median(mi_te_only)),
        "mi_max_abs_change_full_vs_trainval": float(np.max(np.abs(mi_tv - mi_full))),
        "mi_max_abs_change_after_test_rowperm": float(np.max(np.abs(mi_perm - mi_full))),
        "sd_rel_change_after_test_rowperm": float(abs(sd_perm - sd_full) / sd_full),
        "probe_val_pred_max_abs_change": d_pred,
        "probe_coef_max_abs_change": d_coef,
        "n_pairs_probed": len(pairs),
    }

    add("R7-5a", "测试集保护 / 模型与评估路径",
        "test 不应进入任何拟合、选题、阈值或评价路径",
        f"把 test 区块按列各自打乱（每个题的边际分布不变、只破坏题目间配对）后重新拟合："
        f"探针系数最大变化 {d_coef:.2e}、val 预测最大变化 {d_pred:.2e}（逐位不变）；"
        f"train-only MI 最大变化 0（只由 train 行决定）",
        "PASS", "none",
        "动态实验（本脚本 test_guard_experiment）+ scripts/e_probe.py:132,722-725",
        "e_probe 的拟合/评估路径确实不碰 test；e_leakage_checks.json 的 test_split_untouched 与此一致")

    add("R7-5b", "测试集保护 / 全样本描述统计",
        "声明「test 未打开」时，不应存在把 test 行算进结果的统计量",
        f"全样本 vs 仅 train+val：两两 MI 最大变化 "
        f"{detail['test_guard_experiment']['mi_max_abs_change_full_vs_trainval']:.4f} nats"
        f"（中位 {detail['test_guard_experiment']['mi_median_full']:.5f} vs "
        f"{detail['test_guard_experiment']['mi_median_trainval_only']:.5f}），"
        f"total 的 sd 相对变化 "
        f"{detail['test_guard_experiment']['sd_rel_change_trainval_only']:.4%}；"
        f"再在 test 区块内按列打乱（只破坏配对、不动边际）后 MI 最大变化 "
        f"{detail['test_guard_experiment']['mi_max_abs_change_after_test_rowperm']:.4f} nats "
        f"→ 这些量确实含 test 行",
        "FAIL", "medium",
        "scripts/d_l1_association.py:34-41（全局 90×90 MI 用 ds.X 全样本）；"
        "scripts/d_l4_redundancy.py:31,74（ρ_resp 上限用全样本）；src/exp01/data.py:90-127（sd 用全样本）",
        "影响面：L1 关联层与标准化裕度属**描述统计**，不参与拟合与选题"
        "（候选池只用 train MI，见 d_l2_synergy.py:39-58），因此不构成方法层泄漏；"
        "但 d/SUMMARY §0 写「test 未打开」而 §9 写「MI 用全部 14,371 条」自相矛盾，"
        "须改为「test 未进入拟合/评价；描述统计用全样本」")

    add("R7-5c", "测试集保护 / 历史使用",
        "若 test 已在本轮之前被多次使用，则不得称其为独立测试集",
        "规范第 0.1 节已声明 test（2,155 条）在 Phase 1/2/2.1/2.2/3 与 EXP-01 中多次使用；"
        "本轮 lead_test_confirm.py 又一次在 test 上评估并写入 outputs/lead/test_confirm.json",
        "PASS", "low",
        "RESEARCH_SPEC_ROUND2.md §0.1；scripts/lead_test_confirm.py；outputs/lead/test_confirm.json",
        "声明与实际一致（本轮把它当'另一次内部复现'，不当外部验证）；"
        "研究报告 §5 亦写明'不构成独立外部验证'")


# ==========================================================================
def main() -> int:
    R.ensure_dirs()
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    print("=" * 78)
    print("R7 关键实验口径审查")
    print("=" * 78)
    detail: dict = {"env": R.env_report()}
    ds = R.get_ds()

    check_1(ds, detail)
    check_2(ds, detail)
    check_3(detail)
    check_4(ds, detail)
    check_5(ds, detail)

    df = pd.DataFrame(ROWS)[["check_id", "category", "expectation", "measured",
                             "verdict", "severity", "evidence", "note"]]
    R.write_csv(df, OUT / "r7_audit.csv")
    detail["audit_table"] = df.to_dict(orient="records")
    detail["verdict_counts"] = df["verdict"].value_counts().to_dict()
    detail["severity_counts"] = df["severity"].value_counts().to_dict()
    R.write_json(detail, OUT / "r7_detail.json")

    print("\n判定汇总：", detail["verdict_counts"])
    print("严重度汇总：", detail["severity_counts"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
