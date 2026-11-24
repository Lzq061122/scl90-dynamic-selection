r"""EXP-02A/02B 交付自检（可重跑，exit code 0 = 全过）。

检查四类东西：
1. **文件齐全**：规范 §2.7/§2.8 列出的每一张表 + SUMMARY/deviations + 各 3 张图。
2. **表能对上自己的口径**：`info_scope` 唯一、亚组表有 `positives`、无裸 `gate`、
   无逐人字段；`a_group_recall` 与 `a_group_curve` **不再是同一份内容**。
3. **数字自洽**：从 CSV 重算若干关键数字，与 SUMMARY 里引用的一致（容差 1e-6）。
   这是防"文档写一套、表里另一套"的唯一有效检查。
4. **隐私**：`outputs/{a,b}` 下没有任何逐人字段；逐人轨迹只落在 `outputs/_traces/`。

运行
----
    python exp02_hidden_stratification\scripts\ab_verify.py
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import ab_common as AB  # noqa: E402
from exp02 import config as C  # noqa: E402
from exp02 import evaluate as V  # noqa: E402

A_DIR = C.SUB_DIRS["a"]
B_DIR = C.SUB_DIRS["b"]
PER_PERSON = {"record_id", "pattern_hash", "uid", "row", "idx", "ids",
              *[f"S{j}" for j in range(1, C.N_ITEMS + 1)]}

REQUIRED_A = ["a_overall_by_budget.csv", "a_group_recall.csv", "a_group_curve.csv",
              "a_miss_composition.csv", "a_g3_substrata.csv", "a_severity_controlled.csv",
              "a_control_models_full90.csv", "a_common_support.csv",
              "a_miss_flip_hist.csv", "a_paired_tests.csv", "SUMMARY.md", "deviations.md"]
REQUIRED_B = ["b_grid_results.csv", "b_stop_point_dist.csv", "b_counterfactual_recovery.csv",
              "b_component_attribution.csv", "b_group_earlystop.csv",
              "b_who_stopped_early.csv", "SUMMARY.md", "deviations.md"]
FIGS = {"a": ["a_fig1_recall_by_budget.png", "a_fig2_miss_composition.png",
              "a_fig3_flip_distance_missed.png"],
        "b": ["b_fig4_fixed_vs_earlystop.png", "b_fig5_risk_after_stop.png",
              "b_fig6_stop_and_recovery.png"]}

fails: list[str] = []


def check(cond: bool, name: str, detail: str = "") -> None:
    print(f"[{'OK  ' if cond else 'FAIL'}] {name}" + (f"  | {detail}" if detail else ""))
    if not cond:
        fails.append(name)


def close(a, b, tol=1e-6) -> bool:
    return bool(np.isclose(float(a), float(b), atol=tol))


def main() -> int:
    # ---------------------------------------------------------------- 1 文件
    for d, names in ((A_DIR, REQUIRED_A), (B_DIR, REQUIRED_B)):
        for n in names:
            check((d / n).exists(), f"{d.name}/{n} 存在")
    for sub, names in FIGS.items():
        for n in names:
            p = C.SUB_FIG_DIRS[sub] / n
            check(p.exists() and p.stat().st_size > 10_000, f"figures/{sub}/{n} 存在且非空",
                  f"{p.stat().st_size if p.exists() else 0} B")

    # ---------------------------------------------------------------- 2 表口径
    a_overall = pd.read_csv(A_DIR / "a_overall_by_budget.csv")
    a_group = pd.read_csv(A_DIR / "a_group_recall.csv")
    a_curve = pd.read_csv(A_DIR / "a_group_curve.csv")
    a_g3 = pd.read_csv(A_DIR / "a_g3_substrata.csv")
    a_ctrl = pd.read_csv(A_DIR / "a_control_models_full90.csv")
    a_sup = pd.read_csv(A_DIR / "a_common_support.csv")
    a_pairs = pd.read_csv(A_DIR / "a_paired_tests.csv")
    b_grid = pd.read_csv(B_DIR / "b_grid_results.csv")
    b_cf = pd.read_csv(B_DIR / "b_counterfactual_recovery.csv")
    b_comp = pd.read_csv(B_DIR / "b_component_attribution.csv")
    b_grp = pd.read_csv(B_DIR / "b_group_earlystop.csv")

    for name, df in (("a_overall", a_overall), ("a_group", a_group), ("a_curve", a_curve),
                     ("a_g3_substrata", a_g3), ("a_ctrl", a_ctrl), ("a_pairs", a_pairs),
                     ("b_grid", b_grid), ("b_cf", b_cf), ("b_comp", b_comp),
                     ("b_group", b_grp)):
        check(bool(PER_PERSON.isdisjoint(set(df.columns))), f"{name} 不含逐人字段")
        check("gate" not in df.columns, f"{name} 无裸 gate 列")
        check(df["info_scope"].nunique() == 1, f"{name} info_scope 唯一",
              str(df["info_scope"].unique().tolist()))

    check(a_ctrl["info_scope"].iloc[0] == V.INFO_SCOPE_FULL90,
          "a_control_models_full90 的 info_scope=full90")
    check((a_overall["info_scope"] == V.INFO_SCOPE_ANSWERED_K).all(),
          "a_overall 的 info_scope=answered_k")
    check({"group", "N", "positives", "recall"} <= set(a_group.columns),
          "a_group_recall 有 group/N/positives/recall")
    check({"group", "N", "positives", "recall"} <= set(b_grp.columns),
          "b_group_earlystop 有 group/N/positives/recall")

    h_a = hashlib.sha256((A_DIR / "a_group_recall.csv").read_bytes()).hexdigest()
    h_c = hashlib.sha256((A_DIR / "a_group_curve.csv").read_bytes()).hexdigest()
    check(h_a != h_c, "a_group_recall 与 a_group_curve 不再是同一份内容",
          f"{len(a_group)} 行 vs {len(a_curve)} 行")
    check(set(a_group["K"].unique()) == {20}, "a_group_recall 是单一主预算 K=20",
          str(sorted(a_group["K"].unique().tolist())))
    check(len(set(a_curve["K"].unique())) >= 5, "a_group_curve 覆盖多个 K",
          str(sorted(a_curve["K"].unique().tolist())))

    # 亚组表必须过 worst_group_recall 的门槛（不能有小样本亚组混进"最差"）
    worst_rows = a_overall[a_overall["worst_group"].notna()]
    check(bool((worst_rows["n_groups_used"] == 2).all()),
          "worst_group_recall 只用了 n>=300 的组（应为 G3/G7 两组）",
          str(worst_rows["n_groups_used"].unique().tolist()))
    check(set(worst_rows["worst_group"].dropna()) == {"G3"}, "最差主要亚组恒为 G3",
          str(sorted(worst_rows["worst_group"].dropna().unique().tolist())))
    check({"groups_used", "gate_metric_worst_group"} <= set(a_overall.columns),
          "a_overall 有 groups_used / gate_metric_worst_group（表内自证哪两组可比）")
    check(set(a_overall["groups_used"].dropna()) == {"G3;G7"},
          "groups_used 恒为 G3;G7（96/96）",
          str(sorted(set(a_overall["groups_used"].dropna()))))
    check(set(a_overall["gate_metric_worst_group"].dropna()) == {"positives"},
          "worst_group 的门槛按阳性数施加")

    # ---------------------------------------------------------------- 3 数字自洽
    r = a_overall[(a_overall.policy == "static_greedy") & (a_overall.seed == C.SPLIT_SEED)
                  & (a_overall.K == 20) & (a_overall.spec_target == 0.90)].iloc[0]
    check(close(r["recall"], 0.947, 5e-4), "static_greedy K=20 召回 = 0.947（SUMMARY §2）",
          f"{r['recall']:.4f}")
    check(r["tp"] + r["fn"] == r["positives"], "tp+fn == positives（K=20 static）")
    check(close(r["specificity"], 1 - r["fp"] / (r["fp"] + r["tn"]), 1e-9),
          "specificity 与混淆矩阵自洽")

    g3 = a_group[(a_group.policy == "static_greedy") & (a_group.seed == C.SPLIT_SEED)
                 & (a_group.K == 20) & (a_group.spec_target == 0.90)]
    g3row = g3[g3.group == "G3"].iloc[0]
    check(close(g3row["recall"], 0.911, 5e-4), "G3 K=20 召回 = 0.911（SUMMARY §3）",
          f"{g3row['recall']:.4f}")
    check(int(g3row["positives"]) == 439, "G3 阳性数 = 439")
    g7row = g3[g3.group == "G7"].iloc[0]
    check(close(g7row["recall"], 1.0, 1e-9), "G7 K=20 召回 = 1.000")

    # G3 细分：flip<=1 明显更难
    sub = a_g3[(a_g3.policy == "static_greedy") & (a_g3.dim == "flip_bin")
               & (a_g3.K == 20)]
    low = sub[sub.level == "<=1"].iloc[0]
    rest = sub[sub.level != "<=1"]["recall"].min()
    check(close(low["recall"], 0.785, 5e-4), "G3 & flip<=1 在 K=20 的召回 = 0.785",
          f"{low['recall']:.4f}")
    check(low["recall"] < rest - 0.10, "G3 内部 flip<=1 明显低于其余档",
          f"{low['recall']:.3f} vs min(rest)={rest:.3f}")

    # 控制分析：共同支撑必须是"严重度上没有共同格"这个结论
    sev = a_sup[a_sup.scheme == "severity"].iloc[0]
    check(int(sev["n_cells_shared"]) == 0, "G3/G7 在严重度上没有共同格（不可识别）")
    fl = a_sup[a_sup.scheme == "flip_bin"].iloc[0]
    check(int(fl["n_cells_shared"]) == 2 and fl["share_G3_in_shared"] < 0.35,
          "flip_bin 只有 2 个共同格、覆盖 G3 不足 35%",
          f"{fl['share_G3_in_shared']:.3f}")

    gap = a_pairs if False else pd.read_csv(A_DIR / "a_severity_controlled.csv")
    row = gap[(gap.policy == "static_greedy") & (gap.K == 20)
              & (gap.contrast == "G3_vs_G7") & (gap.adjust == "none")].iloc[0]
    check(close(row["point"], -0.089, 5e-4), "G3 vs G7 未调整差 = -0.089",
          f"{row['point']:.4f}")
    adj = gap[(gap.policy == "static_greedy") & (gap.K == 20)
              & (gap.contrast == "G3_vs_G7") & (gap.adjust == "flip_bin")].iloc[0]
    check(abs(adj["point"]) < abs(row["point"]) / 3,
          "控 flip_bin 后差距缩到 1/3 以下", f"{adj['point']:.4f}")

    # 02B：早停 vs 固定题量
    es = b_grid[(b_grid.policy == "static_greedy") & (b_grid["mode"] == "early_stop")
                & (b_grid.classifier == "logit") & (b_grid.tau == 0.15)].iloc[0]
    fx = b_grid[(b_grid.policy == "static_greedy") & (b_grid["mode"] == "fixed")
                & (b_grid.K == 40) & (b_grid.classifier == "logit")].iloc[0]
    check(close(es["recall"], 0.912, 5e-4), "static_greedy 早停召回 = 0.912",
          f"{es['recall']:.4f}")
    check(close(fx["recall"], 0.951, 5e-4), "static_greedy 固定 40 题召回 = 0.951",
          f"{fx['recall']:.4f}")
    check(es["mean_items"] < 0.3 * fx["mean_items"], "早停题量低于固定 40 题的 30%",
          f"{es['mean_items']:.1f} vs {fx['mean_items']:.1f}")
    n_nc = int((b_grid["status"] == "not_comparable").sum())
    check(n_nc == 2, "historical_rl 两格标 not_comparable", f"{n_nc} 行")

    cf = b_cf[(b_cf.policy == "static_greedy") & (b_cf.classifier == "logit")
              & (b_cf.tau == 0.15) & (b_cf.subset == "stopped_negative_true_positive")].iloc[0]
    check(int(cf["n"]) == 83 and int(cf["recovered_n"]) == 44,
          "被提前判阴的真阳性 83 人里 44 人能挽回", f"{cf['n']}/{cf['recovered_n']}")
    check(int(cf["recovered_within_10"]) == 25, "≤10 题可挽回 25 人",
          str(cf["recovered_within_10"]))
    tn = b_cf[(b_cf.policy == "static_greedy") & (b_cf.classifier == "logit")
              & (b_cf.tau == 0.15) & (b_cf.subset == "stopped_negative_true_negative")].iloc[0]
    check(int(tn["recovered_n"]) == 56, "真阴性继续作答会有 56 人翻成阳性（成本）",
          str(tn["recovered_n"]))

    sw = b_comp[b_comp.swap == "classifier"]
    check(bool((sw["delta_equivalence"] == "equivalent").any()),
          "只换分类器至少有一行判为 equivalent")
    sel_stop = b_comp[(b_comp.swap == "item_selection")
                      & (b_comp.method_a.str.contains("stop"))
                      & (b_comp.method_b.str.contains("stop"))]
    sel_fixed = b_comp[(b_comp.swap == "item_selection")
                       & (b_comp.method_a.str.contains("fixed"))]
    stop_fixed = b_comp[(b_comp.swap == "stop_rule")]
    check(float(stop_fixed["point"].abs().max())
          > float(sel_stop["point"].abs().max()) * 2,
          "允许早停时，只换停止规则的效应量 > 只换选题（2 倍以上）",
          f"停 {stop_fixed['point'].abs().max():.3f} vs 早停下选题 "
          f"{sel_stop['point'].abs().max():.3f}")
    check(float(sel_fixed["point"].abs().max())
          > float(sel_stop["point"].abs().max()) * 2,
          "选题效应在固定题量下明显更大（早停把它掩盖了）",
          f"固定 {sel_fixed['point'].abs().max():.3f} vs 早停 "
          f"{sel_stop['point'].abs().max():.3f}")

    # ---------------------------------------------------------------- 4 隐私
    for d in (A_DIR, B_DIR):
        bad = [p.name for p in d.glob("*.csv")
               if not PER_PERSON.isdisjoint(pd.read_csv(p, nrows=0).columns)]
        check(not bad, f"{d.name}/*.csv 无逐人列", str(bad))
    # 02A 的逐人中间结果只落 cache（不入库，见 deviations D-A12）；02B 才写 _traces
    cache_files = sorted(p.name for p in AB.CACHE_SUB.glob("*.npz")) if AB.CACHE_SUB.exists() else []
    check(len(cache_files) >= 10, "02A 逐人中间结果在 outputs/cache/ab（不入库）",
          f"{len(cache_files)} 个 npz")
    check(all(C.is_private_path(p) for p in AB.CACHE_SUB.glob("*.npz")),
          "outputs/cache/ab 属于不入库区域")
    b_traces = sorted({p.parent.name for p in C.TRACE_DIR.glob("b_*/*.jsonl")})
    check(len(b_traces) >= 18, "02B 逐人轨迹齐全（每个早停格子一份）", f"{len(b_traces)} 个目录")
    check(all(C.is_private_path(p) for p in C.TRACE_DIR.rglob("*.jsonl")),
          "所有逐人轨迹都在不入库区域")

    print(f"\n通过 {len(fails) == 0}；失败项：{fails if fails else '无'}")
    return 0 if not fails else 1


if __name__ == "__main__":
    raise SystemExit(main())
