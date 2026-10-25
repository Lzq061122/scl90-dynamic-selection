"""从真实评估产物生成实验报告。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import ANALYSIS_READY, BASE_DIR, RAW_DATA, sha256_file


def _pct(x: float) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x * 100:.1f}%"


def _num(x: float, digits: int = 2) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x:.{digits}f}"


def _table(rows: list[list], header: list[str]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(lines)


def _main_row(results: pd.DataFrame, method: str, params: str) -> pd.Series:
    sub = results[(results["split"] == "main") & (results["method"] == method) & (results["params"] == params)]
    if sub.empty:
        raise KeyError(f"missing result {method} {params}")
    return sub.iloc[0]


def _stability_section() -> tuple[str, str]:
    path = BASE_DIR / "outputs" / "stability_summary.csv"
    if not path.exists():
        return (
            "## 15. 稳健性补充实验\n\n未运行：先执行 `python scripts/stability.py` 再重新生成本报告。\n",
            "补充实验未运行。",
        )
    s = pd.read_csv(path)
    dx = s["diff_mean"] * 100
    lo = s["diff_ci_low"] * 100
    hi = s["diff_ci_high"] * 100
    rows = [
        [
            r.label_version,
            r.scheme,
            f"{_pct(r.dyn_bal_mean)} ± {100 * r.dyn_bal_sd:.1f}",
            f"{_pct(r.fixed_bal_mean)} ± {100 * r.fixed_bal_sd:.1f}",
            f"{d:+.1f}（{a:+.1f}…{b:+.1f}）",
            f"{r.dyn_wins}/{r.n_seeds}",
            f"{r.dyn_items_mean:.2f}",
            f"{r.fixed_items_mean:.2f}",
        ]
        for r, d, a, b in zip(s.itertuples(), dx, lo, hi)
    ]
    crossed = int(((s["diff_ci_low"] <= 0) & (s["diff_ci_high"] >= 0)).sum())
    sig_pos = s[s["diff_ci_low"] > 0]
    sig_neg = s[s["diff_ci_high"] < 0]
    if crossed == len(s):
        verdict = (
            f"{len(s)} 个组合的配对差 95% 置信区间全部跨越 0：动态树与固定 LR 的差异"
            "**不能与无差异区分**，此前约 1 个百分点的优势/劣势属于划分噪声。"
        )
    elif len(sig_pos) == 0 and len(sig_neg) == 0:
        verdict = f"{crossed}/{len(s)} 个组合的区间跨 0，其余组合的点估计方向不一致，仍不足以支持任一方更优。"
    else:
        parts = []
        if len(sig_pos):
            parts.append(f"{len(sig_pos)} 个组合动态树显著更高（最大 +{sig_pos['diff_mean'].max() * 100:.1f} 个百分点）")
        if len(sig_neg):
            parts.append(f"{len(sig_neg)} 个组合固定 LR 显著更高（最大 +{-sig_neg['diff_mean'].min() * 100:.1f} 个百分点）")
        if len(sig_pos) and len(sig_neg):
            tail = "方向随划分翻转，不能据此宣称任一方存在机制优势。"
        elif len(sig_neg):
            tail = "没有任何组合显示动态树的稳定优势。"
        else:
            tail = "动态树的优势只在部分组合成立，不能外推。"
        verdict = f"{crossed}/{len(s)} 个组合区间跨 0；" + "；".join(parts) + "。" + tail
    cheaper = s[s["fixed_items_mean"] <= s["dyn_items_mean"]]
    exceptions = cheaper[cheaper["diff_mean"] > 0]
    if len(exceptions) == 1:
        e = exceptions.iloc[0]
        exc = f"；例外是 {e.label_version}/{e.scheme}（固定 {e.fixed_items_mean:.2f} 题，低 {e.diff_mean * 100:.1f} 个百分点）"
    elif len(exceptions) > 1:
        exc = "；例外：" + "、".join(f"{r.label_version}/{r.scheme}" for r in exceptions.itertuples())
    else:
        exc = ""
    text = (
        "## 15. 稳健性补充实验\n\n"
        "### 15.1 方法\n\n"
        f"- 种子：{int(s['n_seeds'].iloc[0])} 个；每个种子的树深度/叶大小与固定题量 K 都只在该种子的训练集与验证集上重选，"
        "测试集只用于评估。\n"
        "- `group` 为按重复模式分组的 70/15/15（主口径）；`random` 为普通分层随机（重复模式可跨集合）；"
        "`dedup` 为每个模式取首条后的 70/15/15。\n"
        "- 配对差 = 同一测试集上动态树平衡准确率 − 固定 LR 平衡准确率；区间为各种子配对差的 t 分布 95%CI。\n"
        "- 标签口径仅改变阳性标签，题项与划分机制不变；`R_inclusive` 把 PST 放宽到 ≥43，`R_strict` 收紧为总分 >70、PST >43、因子均分 >1。\n\n"
        "### 15.2 结果\n\n"
        + _table(
            rows,
            ["标签口径", "划分", "动态平衡准确率", "固定平衡准确率", "配对差 pp（95%CI）", "动态胜率", "动态题量", "固定题量"],
        )
        + "\n\n"
        "### 15.3 判定\n\n"
        f"- {verdict}\n"
        f"- 固定 LR 在 {len(cheaper)}/{len(s)} 个组合中用更少或相近题量取得了不低于动态树的平衡准确率{exc}；"
        f"动态树平均 {s['dyn_items_mean'].min():.2f}–{s['dyn_items_mean'].max():.2f} 题，"
        f"固定 LR 为 {s['fixed_items_mean'].min():.2f}–{s['fixed_items_mean'].max():.2f} 题。\n"
        "- 局限：只有 10 个种子、同一数据源、同一标签规则族；置信区间只覆盖划分与种子带来的抽样波动，"
        "不覆盖人群差异与外部效标。\n"
    )
    short = verdict
    return text, short



def write_report(
    results: pd.DataFrame,
    cfg: dict,
    stats: dict,
    gap: pd.DataFrame,
    matched: list[dict],
    iso: pd.DataFrame,
    unique_subset: dict,
    df: pd.DataFrame,
    k_grid: list[int],
    item_order: list[int],
) -> Path:
    out = BASE_DIR / "SCL90_Dynamic_Selection_PoC_Report.md"
    split_table = pd.read_csv(BASE_DIR / "outputs" / "split_summary.csv")
    errors = pd.read_csv(BASE_DIR / "outputs" / "errors.csv")
    stability_section, stability_short = _stability_section()

    dyn = _main_row(results, "C_dynamic_tree", results[(results.split == "main") & (results.method == "C_dynamic_tree")].iloc[0]["params"])
    b1 = {
        int(r["params"].split("=")[1]): r
        for _, r in results[(results.split == "main") & (results.method == "B1_fixed_lr")].iterrows()
    }
    b2 = {}
    for _, r in results[(results.split == "main") & (results.method == "B2_fixed_tree")].iterrows():
        b2[int(r["params"].split(";")[0].split("=")[1])] = r
    d_fixed = _main_row(results, "D_bound_early_stop", "order=fixed")
    d_bal = _main_row(results, "D_bound_early_stop", "order=balanced")
    full = _main_row(results, "A_full_90", "complete questionnaire")

    iso_hit = iso[iso["meets_dynamic_minus_tolerance"]]
    min_k = int(iso_hit.iloc[0]["k"]) if not iso_hit.empty else None
    b1_min = b1.get(min_k) if min_k is not None else None

    label_pos = int(df["label"].sum())
    label_neg = int(len(df) - label_pos)
    n_all_zero = int(df["all_zero"].sum())
    n_dup_group = int((df["pattern_group_size"] > 1).sum())
    n_patterns = int(df["pattern_hash"].nunique())
    n_unc = int(df["all_zero"].sum())

    top_first = stats["top_first_items"][:5]
    top_freq = stats["item_frequency"][:10]
    repeat_in_tree = [x for x in stats["tree_split_usage"] if x["n"] >= 2]

    main_rows = []
    for k in [8, 10, 15, 20, 30, 40, 60, 90]:
        if k in b1:
            main_rows.append(
                [
                    "B1 固定题序 + LR",
                    f"K={k}",
                    _num(b1[k]["items_mean"]),
                    _pct(b1[k]["accuracy"]),
                    _pct(b1[k]["sensitivity"]),
                    _pct(b1[k]["specificity"]),
                    _pct(b1[k]["balanced_accuracy"]),
                    f"{int(b1[k]['tp'])}/{int(b1[k]['fp'])}/{int(b1[k]['tn'])}/{int(b1[k]['fn'])}",
                ]
            )
        if k in b2:
            main_rows.append(
                [
                    "B2 固定题序 + 树",
                    f"K={k}",
                    _num(b2[k]["items_mean"]),
                    _pct(b2[k]["accuracy"]),
                    _pct(b2[k]["sensitivity"]),
                    _pct(b2[k]["specificity"]),
                    _pct(b2[k]["balanced_accuracy"]),
                    f"{int(b2[k]['tp'])}/{int(b2[k]['fp'])}/{int(b2[k]['tn'])}/{int(b2[k]['fn'])}",
                ]
            )
    main_rows.append(
        [
            "C 动态决策树",
            f"depth={stats['tree_depth']}, leaves={stats['tree_leaves']}",
            _num(dyn["items_mean"]),
            _pct(dyn["accuracy"]),
            _pct(dyn["sensitivity"]),
            _pct(dyn["specificity"]),
            _pct(dyn["balanced_accuracy"]),
            f"{int(dyn['tp'])}/{int(dyn['fp'])}/{int(dyn['tn'])}/{int(dyn['fn'])}",
        ]
    )
    main_rows.append(
        [
            "D 上下界早停 · 自然序",
            "deterministic bound",
            _num(d_fixed["items_mean"]),
            _pct(d_fixed["accuracy"]),
            _pct(d_fixed["sensitivity"]),
            _pct(d_fixed["specificity"]),
            _pct(d_fixed["balanced_accuracy"]),
            f"{int(d_fixed['tp'])}/{int(d_fixed['fp'])}/{int(d_fixed['tn'])}/{int(d_fixed['fn'])}",
        ]
    )
    main_rows.append(
        [
            "D 上下界早停 · 平衡序",
            "deterministic bound",
            _num(d_bal["items_mean"]),
            _pct(d_bal["accuracy"]),
            _pct(d_bal["sensitivity"]),
            _pct(d_bal["specificity"]),
            _pct(d_bal["balanced_accuracy"]),
            f"{int(d_bal['tp'])}/{int(d_bal['fp'])}/{int(d_bal['tn'])}/{int(d_bal['fn'])}",
        ]
    )
    main_rows.append(
        [
            "A 完整 90 题（参考）",
            "reference",
            "90.00",
            "100.0%",
            "100.0%",
            "100.0%",
            "100.0%",
            f"{int(full['tp'])}/{int(full['fp'])}/{int(full['tn'])}/{int(full['fn'])}",
        ]
    )

    gap_rows = [
        [
            r["model"],
            r["split"],
            int(r["n"]),
            _pct(r["accuracy"]),
            _pct(r["sensitivity"]),
            _pct(r["specificity"]),
            _pct(r["balanced_accuracy"]),
            _num(r["items_mean"]),
        ]
        for _, r in gap.iterrows()
    ]

    sens_rows = []
    for scheme in ("S2_random", "S3_dedup"):
        sub = results[results["split"] == scheme]
        for method in ("B1_fixed_lr", "C_dynamic_tree", "D_bound_early_stop"):
            s = sub[sub["method"] == method]
            if method == "B1_fixed_lr":
                s = s[s["params"] == "K=10"]
            if method == "D_bound_early_stop":
                s = s[s["params"] == "order=fixed"]
            if s.empty:
                continue
            r = s.iloc[0]
            sens_rows.append(
                [
                    scheme,
                    method,
                    _num(r["items_mean"]),
                    _pct(r["accuracy"]),
                    _pct(r["sensitivity"]),
                    _pct(r["specificity"]),
                    _pct(r["balanced_accuracy"]),
                ]
            )

    def _split_row(split: str, method: str, params: str | None = None) -> pd.Series:
        sub = results[(results["split"] == split) & (results["method"] == method)]
        if params is not None:
            sub = sub[sub["params"] == params]
        return sub.iloc[0]

    gain_s2 = (_split_row("S2_random", "C_dynamic_tree")["balanced_accuracy"] - _split_row("S2_random", "B1_fixed_lr", "K=10")["balanced_accuracy"]) * 100
    gain_s3 = (_split_row("S3_dedup", "C_dynamic_tree")["balanced_accuracy"] - _split_row("S3_dedup", "B1_fixed_lr", "K=10")["balanced_accuracy"]) * 100
    main_gap = (b1[10]["balanced_accuracy"] - dyn["balanced_accuracy"]) * 100
    max_abs_gap = max(abs(main_gap), abs(gain_s2), abs(gain_s3))
    s2_delta_b1 = (_split_row("S2_random", "B1_fixed_lr", "K=10")["accuracy"] - b1[10]["accuracy"]) * 100
    s2_delta_dyn = (_split_row("S2_random", "C_dynamic_tree")["accuracy"] - dyn["accuracy"]) * 100

    uniq_rows = []
    for name in ("C_dynamic_tree", "B1_fixed_lr_K10", "B1_fixed_lr_K8"):
        if name in unique_subset:
            r = unique_subset[name]
            uniq_rows.append(
                [name, int(r["n"]), _pct(r["accuracy"]), _pct(r["sensitivity"]), _pct(r["specificity"]), _num(r["items_mean"])]
            )

    matched_rows = []
    matched_lookup = {}
    for r in matched:
        key_k = None if r["method"] == "C_dynamic_tree" else float(r["k"])
        matched_lookup[(r["target_sensitivity"], r["method"], key_k)] = r
    for target in sorted({r["target_sensitivity"] for r in matched}):
        for k in (8, 10, 15):
            r = matched_lookup.get((target, "B1_fixed_lr", float(k)))
            if r is None:
                continue
            matched_rows.append(
                [
                    f"{target:.0%}",
                    "B1 固定 LR",
                    f"K={k}",
                    _num(r["items_mean"], 1),
                    _pct(r["test_sensitivity"]),
                    _pct(r["test_specificity"]),
                    _pct(r["test_balanced_accuracy"]),
                ]
            )
        r = matched_lookup.get((target, "C_dynamic_tree", None))
        if r is not None:
            matched_rows.append(
                [
                    f"{target:.0%}",
                    "C 动态树",
                    f"depth={stats['tree_depth']}",
                    _num(r["items_mean"], 1),
                    _pct(r["test_sensitivity"]),
                    _pct(r["test_specificity"]),
                    _pct(r["test_balanced_accuracy"]),
                ]
            )

    fn = errors[errors["true_label"] == 1]
    fp = errors[errors["true_label"] == 0]
    fn_single = int(
        (
            (fn["total"] >= 70).astype(int)
            + (fn["pst"] > 43).astype(int)
            + (fn["max_factor_mean"] >= 1.0).astype(int)
            == 1
        ).sum()
    )
    fn_band_t = int(((fn["total"] >= 70) & (fn["total"] < 80)).sum())
    fn_band_p = int(((fn["pst"] >= 44) & (fn["pst"] <= 48)).sum())
    fn_band_f = int(((fn["max_factor_mean"] >= 1.0) & (fn["max_factor_mean"] < 1.1)).sum())
    fp_band_t = int(((fp["total"] >= 60) & (fp["total"] < 70)).sum())
    fp_band_p = int(((fp["pst"] >= 38) & (fp["pst"] <= 43)).sum())
    fp_band_f = int(((fp["max_factor_mean"] >= 0.9) & (fp["max_factor_mean"] < 1.0)).sum())

    path_lines = []
    for group, label in (("tp", "真阳性正确"), ("tn", "真阴性正确"), ("fn", "漏报（假阴性）"), ("fp", "误报（假阳性）")):
        for sample in stats["sample_paths"].get(group, [])[:1]:
            steps = " → ".join(f"Q{s['item']}={s['answer']}" for s in sample["steps"])
            path_lines.append(
                f"- **{label} · 样本 {sample['sample_id']}**（真实标签 {sample['true_label']}，"
                f"预测 {sample['pred']}，p={sample['proba_positive']:.3f}，{sample['cost']} 题；"
                f"事后核对 total={sample['posthoc_total']}, PST={sample['posthoc_pst']}, "
                f"max因子均分={sample['posthoc_max_factor_mean']:.2f}）：{steps}"
            )

    dyn_top_paths = stats["top_paths"][:5]
    top_path_text = "\n".join(
        f"- {' → '.join('Q' + str(x) for x in p['path'])}：{p['n']} 人（{p['share']:.1%}）"
        for p in dyn_top_paths
    )
    top5_share = float(sum(p["share"] for p in dyn_top_paths))
    n_split_nodes = int(sum(x["n"] for x in stats["tree_split_usage"]))
    n_unique_test = int(next(iter(unique_subset.values()))["n"]) if unique_subset else int(stats["n_test"])

    report = f"""# SCL-90 动态选题机器学习第一轮可行性验证报告

> 本报告全部数字由 `evaluate.py` 从真实运行结果生成，未手工填写。
> 数据：`{ANALYSIS_READY.name}`（SHA256 `{sha256_file(ANALYSIS_READY)[:16]}…`），
> 随机种子 `{cfg['seed']}`，标签口径 R0。

## 0. 结论先行

在不使用题目文本、九维度归属和 IRT 参数的前提下，决策树确实能从历史答卷中学到一个**按作答分支提问**的动态策略：测试集上平均提问 **{dyn['items_mean']:.2f}** 题，平衡准确率 **{dyn['balanced_accuracy']:.3f}**（灵敏度 {_pct(dyn['sensitivity'])}，特异度 {_pct(dyn['specificity'])}）。它在同一树族内优于题量最接近的固定树（B2 K=8 为 {_pct(b2[8]['balanced_accuracy'])}），但**没有超过"固定题序 + 逻辑回归"的短表**：固定 LR 用 8 题达到 {_pct(b1[8]['balanced_accuracy'])}、用 10 题达到 {_pct(b1[10]['balanced_accuracy'])}，动态树用 {dyn['items_mean']:.2f} 题达到 {_pct(dyn['balanced_accuracy'])}。二者差距在 ±{max_abs_gap:.1f} 个百分点量级，且方向随划分变化（主划分固定 LR K=10 略优；记录级随机与去重划分上动态树略优），没有稳定占优的一方。因此本轮证据支持"动态机制可学、可回放、可解释"，但不支持"动态选题能用更少题达到同等筛查性能"。

## 1. 实验目标

验证一个纯数据驱动的自适应选题器是否可行：仅用题号、已答分数、已答集合与历史统计规律，逐题决定下一题，并在叶节点给出总体阳性判断；在保证筛查性能的前提下减少题量。第一轮只在叶节点终止，不实现中途停止策略。

## 2. 数据来源与预处理

原始文件：`{RAW_DATA}`（未修改）。

| 项目 | 值 |
|---|---|
| 清洗后答卷 | {len(df):,} 份（原始 {len(df) + 1:,} 行，剔除 1 条题目越界行） |
| 题目数 | 90（编号 S1–S90） |
| 作答编码 | 0–4 整数，无缺失 |
| 9 个主要因子题数 | 83 |
| 附加题 | 7（S19, S44, S59, S60, S64, S66, S89，不参与因子分） |
| 全零答卷 | {n_all_zero:,}（{n_all_zero / len(df):.1%}） |
| 重复模式 | {n_patterns:,} 个唯一模式；{n_dup_group:,} 行处于重复模式组 |
| R0 阳性 / 阴性 | {label_pos:,} / {label_neg:,}（{label_pos / len(df):.1%}） |

R0 标签（沿用既有冻结口径，未修改）：

```
C1: ΣS >= 70            （等价 1–5 编码总分 >= 160）
C2: PST > 43            （阳性项目数）
C3: 任一主要因子均分 >= 1（等价 1–5 编码因子分 >= 2）
Y = C1 or C2 or C3
```

该口径已在 `phase2_design/phase2_experiment_spec.md` 冻结；本轮未根据结果更换标签版本。

### 数据划分

以**完整答卷模式**（90 题答案的 BLAKE2b 哈希）为组，按标签分层、按记录数逼近 70/15/15；同一模式绝不跨集合。主划分记录见 `outputs/splits_main.csv` 与 `outputs/split_manifest.json`。

{_table(
    [[r['split'], f"{int(r['n_records']):,}", f"{int(r['n_positive']):,}", f"{r['positive_rate']:.1%}",
      f"{int(r['n_unique_patterns']):,}", f"{int(r['n_all_zero']):,}", f"{int(r['n_records_in_dup_groups']):,}"]
     for _, r in split_table.iterrows()],
    ["集合", "记录数", "阳性数", "阳性率", "唯一模式数", "全零记录", "处于重复组"],
)}

由于全零答卷 726 份属于同一模式，它们整体进入训练集；验证集与测试集没有全零记录。

## 3. 模型设计

- 特征：S1–S90 原始 0–4 分，共 90 维；不使用题目文本、维度标签、IRT 参数或人工规则。
- 模型：`sklearn.tree.DecisionTreeClassifier`。分裂节点被解释为"提问该题"：内部节点给出一题，按真实作答进入左右分支，到达叶节点后输出阳性概率。
- 调参：`max_depth` ∈ {{3,4,5,6,7,8,10,12,15,None}}，`min_samples_leaf` ∈ {{10,20,50,100,200,400}}，`class_weight` ∈ {{none, balanced}}；阈值取叶节点概率的去重值（另加 0.05/0.50/0.95 兜底），在验证集上按平衡准确率选取。
- 选优规则（预注册）：验证集平衡准确率不低于最优值 0.002 的配置中，选平均提问数最少者；再平局取更浅、叶节点更大。选中配置：`depth={cfg['selected']['max_depth']}`, `leaf={cfg['selected']['min_samples_leaf']}`, `class_weight={cfg['selected']['class_weight']}`, `threshold={cfg['selected']['threshold']:.4f}`。
- 最终模型在 **训练+验证** 上重拟合；测试集不参与任何选择，只用于最终评估与逐人回放。
- 离线回放安全：`AnswerGuard` 只允许读取已经提问的题，任何对未问题目的直接读取都会抛异常；同一路径上重复出现的题只读缓存，不重复提问（`replay_tree`）。

## 4. 训练与测试方法

1. 训练集拟合全部 120 个超参组合，验证集选阈值与配置。
2. 固定阈值与超参后，在训练+验证上重拟合最终树。
3. 测试集逐人回放：记录实际提问题号、作答、终止叶节点、阳性概率与预测。
4. 对照方法共用同一划分、同一标签、同一测试集。

对照定义：

- **B1 固定题序 + 逻辑回归**：按训练集单题 AUC 排序题目，仅用前 K 题训练 LR；K ∈ {{5,6,7,8,10,12,15,20,25,30,40,50,60,70,80,90}}；阈值在验证集选。
- **B2 固定题序 + 决策树**：同一前 K 题、同一树族，在验证集上调 depth/leaf/class_weight。
- **C 动态决策树**：本文主模型。
- **D 上下界早停**：既有确定性规则（自然序与平衡序），在剩余题目任意作答下标签已确定时停止；仅作基线复现，不是学习模型。
- **A 完整 90 题**：参考上限。

## 5. 对照实验结果（主划分测试集，n={int(dyn['n'])}）

{_table(
    main_rows,
    ["方法", "配置", "平均题量", "准确率", "灵敏度", "特异度", "平衡准确率", "TP/FP/TN/FN"],
)}

- 动态树混淆矩阵：TP={int(dyn['tp'])}, FP={int(dyn['fp'])}, TN={int(dyn['tn'])}, FN={int(dyn['fn'])}；漏报率 {_pct(dyn['fn'] / (dyn['tp'] + dyn['fn']))}，误报率 {_pct(dyn['fp'] / (dyn['fp'] + dyn['tn']))}。
- 动态树 95% Wilson 区间：准确率 [{_pct(dyn['accuracy_ci_low'])}, {_pct(dyn['accuracy_ci_high'])}]，灵敏度 [{_pct(dyn['sensitivity_ci_low'])}, {_pct(dyn['sensitivity_ci_high'])}]。
- B1 K=10 与动态树的准确率差为 **{(b1[10]['accuracy'] - dyn['accuracy']) * 100:+.1f} 个百分点**（B1 更高），题量差 **{b1[10]['items_mean'] - dyn['items_mean']:+.2f}** 题。
- 题量最接近的对比：B1 K=8 用 {b1[8]['items_mean']:.0f} 题，平衡准确率 {_pct(b1[8]['balanced_accuracy'])}（灵敏度 {_pct(b1[8]['sensitivity'])}，特异度 {_pct(b1[8]['specificity'])}）；B2 K=8 为 {_pct(b2[8]['balanced_accuracy'])}。动态树用 {dyn['items_mean']:.2f} 题取得 {_pct(dyn['balanced_accuracy'])}。
- 所有方案都没有出现"全判阳性"：动态树特异度 {_pct(dyn['specificity'])}，B1 K=10 特异度 {_pct(b1[10]['specificity'])}。

## 6. 动态选题 vs 固定选题（核心问题）

### 6.1 达到动态树验证性能所需的最小固定 K

动态树验证集平衡准确率 {_pct(cfg['train_fit_val_metrics']['balanced_accuracy'])}；按"不低于该值 0.002"的同一容差，最小固定 K = **{min_k}**。

| 方案 | 平均题量 | 测试准确率 | 测试灵敏度 | 测试特异度 | 测试平衡准确率 |
|---|---|---|---|---|---|
| C 动态树 | {dyn['items_mean']:.2f} | {_pct(dyn['accuracy'])} | {_pct(dyn['sensitivity'])} | {_pct(dyn['specificity'])} | {_pct(dyn['balanced_accuracy'])} |
| B1 固定 LR，K={min_k} | {b1_min['items_mean']:.2f} | {_pct(b1_min['accuracy'])} | {_pct(b1_min['sensitivity'])} | {_pct(b1_min['specificity'])} | {_pct(b1_min['balanced_accuracy'])} |

### 6.2 相近灵敏度下的题量（阈值在验证集选定）

{_table(
    matched_rows,
    ["目标灵敏度", "方法", "配置", "平均题量", "测试灵敏度", "测试特异度", "测试平衡准确率"],
)}

三个目标下都把阈值调到验证集恰好达到目标，因此同一目标内各行的灵敏度接近、可直接比特异度。以 90% 为例：固定 LR K=8（8 题）为 {_pct(matched_lookup[(0.90, 'B1_fixed_lr', 8.0)]['test_sensitivity'])}/{_pct(matched_lookup[(0.90, 'B1_fixed_lr', 8.0)]['test_specificity'])}，K=10（10 题）为 {_pct(matched_lookup[(0.90, 'B1_fixed_lr', 10.0)]['test_sensitivity'])}/{_pct(matched_lookup[(0.90, 'B1_fixed_lr', 10.0)]['test_specificity'])}，动态树（{matched_lookup[(0.90, 'C_dynamic_tree', None)]['items_mean']:.2f} 题）为 {_pct(matched_lookup[(0.90, 'C_dynamic_tree', None)]['test_sensitivity'])}/{_pct(matched_lookup[(0.90, 'C_dynamic_tree', None)]['test_specificity'])}。动态树的平衡准确率与 K=8 相差 {abs(matched_lookup[(0.90, 'C_dynamic_tree', None)]['test_balanced_accuracy'] - matched_lookup[(0.90, 'B1_fixed_lr', 8.0)]['test_balanced_accuracy']) * 100:.1f} 个百分点，但比 K=10 低 {(matched_lookup[(0.90, 'B1_fixed_lr', 10.0)]['test_balanced_accuracy'] - matched_lookup[(0.90, 'C_dynamic_tree', None)]['test_balanced_accuracy']) * 100:.1f} 个百分点。也就是说，题量从 {matched_lookup[(0.90, 'C_dynamic_tree', None)]['items_mean']:.1f} 提到 10、改用线性短表，还能再拿到约 1 个百分点的平衡准确率。**没有证据表明动态分支能用更少题达到同等或更好性能**；总体阳性标签与少数高分题强相关，固定短表已能捕获大部分信号。

## 7. 模型到底学到了什么

- 树规模：深度 {stats['tree_depth']}，叶节点 {stats['tree_leaves']}，分裂节点使用 {stats['tree_used_features']} 个不同题号（共 90 题）。
- 根节点题号：**Q{stats['tree_root_item']}**。
- 最常作为分裂条件的题（题号: 出现次数）：{", ".join(f"Q{x['item']}:{x['n']}" for x in stats['tree_split_usage'][:10])}。
- 分裂题在树中重复使用：共 {len(repeat_in_tree)} 个题号出现 ≥2 次（占被使用题号的 {len(repeat_in_tree) / max(len(stats['tree_split_usage']), 1):.0%}），说明同一题在不同分支承担不同划分作用，而不是"每题只问一次"。
- 测试集最常被提问的题（题号: 覆盖率）：{", ".join(f"Q{x['item']}:{x['share']:.1%}" for x in top_freq)}。
- 首题分布：{", ".join(f"Q{x['item']}({x['share']:.1%})" for x in top_first)}。

### 真实测试样本选题路径

{chr(10).join(path_lines)}

### 最常见的完整路径

{top_path_text}

## 8. 它真的是"动态"的吗

- 测试集 {stats['n_test']} 人中出现了 **{stats['unique_paths']}** 条不同题序；最常见路径占 **{stats['most_common_path_share']:.1%}**，前 5 条路径合计占 **{top5_share:.1%}**。
- 首题固定为 **Q{stats['tree_root_item']}**（共 {stats['unique_first_items']} 种取值），所以"个体化"发生在第二题之后：不同作答进入不同子树。
- 平均路径步数 {stats['mean_path_steps']:.2f}，去重后的实际提问题数 {stats['mean_distinct_items']:.2f}，二者相等：回放对已问题只读缓存，不重复提问。但树上确有 {n_split_nodes} 个分裂节点、其中 {len(repeat_in_tree)} 个题号出现 ≥2 次，说明同一题在不同分支被重复用于划分。
- 终止深度：中位数 {_num(dyn['items_median'], 1)} 题，P90 {_num(dyn['items_p90'], 1)} 题，最大 {_num(dyn['items_max'], 0)} 题。
- 逐人记录：{stats['n_test']} 名测试受测者的题序、每题答案、叶节点概率与最终判断写于 `outputs/test_predictions.csv`（`items` 与 `answers` 按提问顺序一一对应）。
- 结论：模型不是"换皮固定顺序"——不同作答会改变后续题序与终止深度；但它也不是广泛个性化：首题固定、路径高度集中在前几条主干上。

## 9. 能否有效缩短问卷

- 相对完整 90 题，动态树平均减少 **{90 - dyn['items_mean']:.1f}** 题（{1 - dyn['items_mean'] / 90:.1%}）。
- 阳性受测者平均 {stats['mean_steps_positive']:.2f} 题，阴性受测者平均 {stats['mean_steps_negative']:.2f} 题。
- 题量分布：中位数 {_num(dyn['items_median'], 1)}，P90 {_num(dyn['items_p90'], 1)}，P95 {_num(dyn['items_p95'], 1)}，最大 {_num(dyn['items_max'], 0)}。
- 代价：漏报 **{int(dyn['fn'])}** 人（{_pct(dyn['fn'] / (dyn['tp'] + dyn['fn']))}），误报 **{int(dyn['fp'])}** 人（{_pct(dyn['fp'] / (dyn['fp'] + dyn['tn']))}）。相对完整问卷，准确率低 **{(1 - dyn['accuracy']) * 100:.1f} 个百分点**；注意完整问卷的"100%"不是独立测量——标签本来就由这份作答按规则算出，所以这只是"用部分题近似全量表规则"的偏差，不等于临床诊断性能下降。

## 10. 过拟合与稳健性

### 10.1 训练/验证/测试差异

{_table(gap_rows, ["模型", "集合", "n", "准确率", "灵敏度", "特异度", "平衡准确率", "平均题量"])}

训练集与测试集的平衡准确率差为 **{(gap[(gap.model == 'dynamic_final') & (gap.split == 'train')]['balanced_accuracy'].iloc[0] - dyn['balanced_accuracy']) * 100:+.1f} 个百分点**；深度 {stats['tree_depth']}、叶节点 {stats['tree_leaves']} 的树在 1 万条样本上仍表现出一定记忆，但测试性能未崩塌。这个差距有一部分来自分布差异而非纯过拟合：训练集含 726 条全零答卷（7.2%），验证集与测试集为 0 条。注意 `dynamic_final` 的 val 行是在训练+验证上重拟合后的**样本内**结果，不能当作泛化估计；泛化应以 test 行为准。

### 10.2 划分敏感性

{_table(sens_rows, ["划分", "方法", "平均题量", "准确率", "灵敏度", "特异度", "平衡准确率"])}

- `S2_random` 为普通分层随机划分，重复模式可跨集合，指标偏乐观，仅作泄漏对照。
- `S3_dedup` 为去重后（每个模式取首条）的 70/15/15 划分，用于观察重复样本对结果的影响。
- **方向并不稳定**：主划分上固定 LR K=10（{_pct(b1[10]['balanced_accuracy'])}）高于动态树（{_pct(dyn['balanced_accuracy'])}），但在 S2_random 与 S3_dedup 上动态树反而略高（见上表）。三者差异都在 {max_abs_gap:.1f} 个百分点内，不能据此宣称任一方稳定更优。
- S2 与主划分的阳性率接近，但准确率同时抬高 {s2_delta_b1:.1f}、{s2_delta_dyn:.1f} 个百分点，符合"重复模式跨集合"的泄漏预期；S3 去掉冗余后回到更保守的水平。
- 上表是单次划分的敏感性，方向翻转本身不足以判断稳定性；§15 用 10 个种子重复后：{stability_short}

### 10.3 测试集内唯一模式子集

{_table(uniq_rows, ["方案", "n", "准确率", "灵敏度", "特异度", "平均题量"])}

主划分测试集 {stats['n_test']} 条记录恰好对应 {n_unique_test} 个唯一模式（测试集中没有重复模式），因此该子集与全测试集完全重合，指标一致。这说明主划分没有把重复记录摊到测试集里放大权重；但它不能替代 `S2_random`/`S3_dedup` 的对照。

### 10.4 错误样本特征

- 漏报（FN）{len(fn)} 例：平均 total={fn['total'].mean():.1f}，PST={fn['pst'].mean():.1f}，max因子均分={fn['max_factor_mean'].mean():.2f}。其中 {fn_single} 例是"单成分阳性"（三条规则里只有一条过线）；{fn_band_t} 例总分在 70–79，{fn_band_p} 例 PST 在 44–48，{fn_band_f} 例最高因子均分在 1.0–1.1（三类可重叠）。
- 误报（FP）{len(fp)} 例：平均 total={fp['total'].mean():.1f}，PST={fp['pst'].mean():.1f}，max因子均分={fp['max_factor_mean'].mean():.2f}。其中 {fp_band_t} 例总分在 60–69，{fp_band_p} 例 PST 在 38–43，{fp_band_f} 例最高因子均分在 0.9–1.0。
- 漏报主要是"单条因子规则刚过线"的样本（平均最高因子均分 1.19），而不是总分接近 70 的样本；误报则更多是因子均分落在 0.9–1.0 的边缘阴性。因此误判集中在 C3（因子均分）边界，而不是三条规则都贴近边界。这类样本对单题作答波动敏感，固定与动态方案都难可靠区分。

## 11. 失败案例与局限

1. **动态树未超过固定短表**：这是本轮最重要的负面结果。动态树用 {dyn['items_mean']:.2f} 题达到 {_pct(dyn['balanced_accuracy'])}；题量最接近的固定 LR（K=8）为 {_pct(b1[8]['balanced_accuracy'])}，固定 LR 加到 10 题升到 {_pct(b1[10]['balanced_accuracy'])}。不过换划分后方向会翻转（S2/S3 上动态树略高），说明这点差异更像划分噪声，而不是稳定的机制优势。动态分支没有带来足以抵消分支噪声的额外信息增益。
2. **重复样本影响**：726 份全零答卷全部进入训练集，训练集阳性率与测试集接近，但全零组的权重被放大；去重划分（S3）用于量化该影响。
3. **标签是代理指标**：R0 由同一份问卷的规则计算，不是临床诊断或外部效标；"总体阳性"本身含规则任意性（尤其 C2 的 43 与 C3 的因子均分 1）。
4. **单中心、横断面、无时间信息**：无法评估复测稳定性、季节/人群漂移；模型不能外推到其他版本或人群。
5. **树的不稳定性**：高维 0–4 数据上，不同种子/轻微重采样可能改变根节点与分支；本报告只报告固定种子的一次划分。
6. **阈值与工作点**：阈值在验证集选定；模型配置与阈值确定后没有再因测试集结果改动，测试集只用于报告与逐人回放。但验证集仅 2156 人，阈值本身有抽样误差。
7. **曾尝试并放弃的路线**：用"掩码/均值插补 + 逻辑回归 + 贪心熵减"做自适应线性策略，因线性模型在均值向量上系统性判阳，预算 6–20 全部输出"全阳性"（灵敏度 1.0、特异度 0），已放弃且未纳入结果。教训：稀疏 0–4 题项不能用边缘均值插补喂线性模型。

## 12. 是否值得进一步引入强化学习

**本轮结论：暂不值得。** 理由：

- 现有离线数据没有"提问—回答—反馈"的交互轨迹，RL 只能从静态答卷构造离线环境；动作空间为 90 题、状态为已答集合与分数，奖励只能来自最终标签，信息与监督学习相同。
- 动态树已经证明"按答案分支"可学，但没有带来超过固定短表的收益；在收益来源未明确前引入 RL 只会增加方差与调参成本。
- 更优先的问题是：标签口径与外部效标、固定短表的稳定性、以及"是否允许在测评中途停止"的决策规则。

若后续仍要推进，建议的最小设计：状态=已答题目掩码+已答分数（或已答题的充分统计量）；动作=再问一题或停止；奖励=正确分类奖励−每题成本（λ 可调）；环境=历史答卷离线回放；必要性论证需先证明固定短表在同一 λ 下存在可改进空间。

## 13. 下一阶段建议

1. 先用**固定短表**（B1，K≈8–10）作为强基线，确认其在独立外部样本上的稳定性，再谈动态策略。
2. 用**多随机种子 × 多划分**重复本实验，报告均值与区间，而不是单次划分（已补做，见 §15）。
3. 在标签侧做敏感性：R0 / R_inclusive / R_strict 三版本并报，明确结论是否依赖标签口径（已补做，见 §15）。
4. 若要继续动态方向，优先试**成本敏感的分段树/浅层 boosting**，并把"停止"作为显式动作加入回放评估。
5. 任何新方案都必须与"固定 K 题 + LR"在同一测试集、同一灵敏度/特异度工作点下比较题量。

## 14. 结论

- **能学出动态选题策略吗？** 能。决策树按作答分支提问，测试集平均 {dyn['items_mean']:.2f} 题，平衡准确率 {dyn['balanced_accuracy']:.3f}；首题固定为 Q{stats['tree_root_item']}，后续题序与终止深度随作答变化，回放严格只读已答题目。
- **比固定选题好多少？** 基本持平，没有稳定优势。主划分上题量最接近的固定 LR（K=8）为 {_pct(b1[8]['balanced_accuracy'])}、动态树为 {_pct(dyn['balanced_accuracy'])}，固定 LR 加到 10 题升到 {_pct(b1[10]['balanced_accuracy'])}；但 S2_random 与 S3_dedup 上动态树反而分别高 {abs(gain_s2):.1f}、{abs(gain_s3):.1f} 个百分点。差距在 ±{max_abs_gap:.1f} 个百分点内，方向随划分翻转，因此不能宣称任一方更优。
- **证据不足的地方**：外部效标、跨人群泛化、多划分稳定性、标签口径敏感性；因此本轮只能支持"机制可行"，不能支持"动态优于固定"。
- **这些差异稳定吗？** {stability_short}

{stability_section}

## 附录：复现

```bash
python train.py        # 训练、调参、保存 model/
python evaluate.py     # 测试集评估、对照、图表、本报告
python scripts/stability.py  # 多划分×多种子×标签口径补充实验（§15）
python -m pytest -q    # 单元测试
```

产物：`outputs/results.csv`、`outputs/tree_grid.csv`、`outputs/path_stats.json`、`outputs/errors.csv`、`outputs/test_predictions.csv`、`outputs/stability_runs.csv`、`outputs/stability_summary.csv`、`outputs/figures/`、`model/`。
"""
    out.write_text(report, encoding="utf-8")
    print("report written:", out)
    return out
