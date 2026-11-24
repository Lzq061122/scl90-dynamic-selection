# R2 deviations（偏离记录）

规范：`RESEARCH_SPEC_ROUND2.md` §R2。逐条记录偏离、原因与影响。

## D1 未修改原版 `e_probe.py` / `exp01_probe.py`
- 写入边界只允许写 `exp01_revision/`；原版产物必须保留对照。`metric_vector` 的修正以 `r_metrics_lib.metric_vector_v2()` 提供，原版口径作为 `legacy_*` 列精确复现（融合口径最大差 < 1e-6）。
- 若 Lead 要落地：①`_METRICS` 末列换成 `calib_alpha/calib_beta`（+可选 `ece`）；②`top1_all` 改名 `top1_pos_over_all` 并新增 `acc_within_positive`；③随机题序必须改为「逐次算指标再平均」（见 D-R2-11）。

## D2 题序命名
- 原版 `greedy` 一律写作 `static_greedy`（spec §0.6），对账时做映射。

## D3 `per_class_metrics` 的零预测处理
- 某类在重抽样中一次都没被预测到时，精确率按 sklearn `zero_division=0` 记 0、F1 记 0；support=0 时记 nan（未定义），macro 逐类跳过。

## D4 嵌套校准的分区方式
- 训练集内按 `pattern_hash` 划 25% 作校准分区，重复 2 次取均值；**校准器从未接触 val**。
- `nested_raw`/`nested_platt` 的 probe 只用 75% train，AUC 会略低于主表；两者不可混读。

## D5 聚类 bootstrap
- val 共 2156 行、唯一 `pattern_hash` = 2156。主口径下每个单元对「聚类重抽样 × 重复」两层都取均值，因此 CI 同时覆盖答题者抽样变异与重复掩码变异。

## D6 基线口径
- `severity_*_full90_*` 用**完整 90 题**的总分/题数，K<90 时**不可部署**（需要未答题），只作「严重度能解释多少」的参照；`severity_totalK_bins`/`severity_meanK_bins` 只用已答 K 题，是真正可部署的部分作答基线。
- **基线也改为逐次计算**（每个重复用该重复的掩码与该重复的分箱规则），与主口径同层，避免「模型逐次、基线 rep0」的混合口径。

## D7 未做的项目与原因
- 未重做 `e_group_vs_positive.csv` 的十分位规则基线与 `e_group_pair_within_decile.csv`：前者内部口径自洽，后者若要「修」须换 5 类空间（属新增分析）。口径问题已逐条写入 `r2_crossfile_audit.csv`。
- 未做多分类 hgb 敏感性；未对严重度基线做分箱数敏感性扫描。

## D8 未声明为「已证伪」的内容
- 稀有类（G2/G6）召回低，只说明**本模型 + 本数据 + 本类别空间**下学不到，不能推广为「这些模式不可识别」。规则层它们完全可确定（R0 准确率 100%）。

## D9 单元命名与边界情形
- `budget=90` 一律记 `order=full`（题序无意义）；随机题序只有 5~40 这 6 个单元。
- `order=full` 时 `severity_totalK_bins` 与 `severity_total_full90_bins` 同值，不是重复计算错误。
- `order=full` 时 `posthoc_ceiling_totalK_bins` 置空（按已答总分分箱的上界在 K=90 退化为参照本身）。

## D-R2-11 **随机题序概率融合越界（captain 点名的必修项）**

**现象**：原版（及本文件第一版）在随机题序下把 5 个**不同掩码**的概率先融合再取 argmax。
**量化**：5 个掩码的题目并集平均覆盖 K=5 时 22.36 题（4.47×K）、K=40 时 85.21 题（2.13×K）；0 行中0 个单元的并集恰为 K。
**影响**：K=5 时 `acc_within_positive` 融合 0.7651 vs 逐次 0.6904（虚高 +0.0747）；`legacy_top1_pos_over_all` 融合 0.3353 vs 逐次 0.3026（+0.0327），与 r-audit R7 的独立审查数字一致。
**修正**：主口径改为 `per_repeat_mean`（每次重复单独算指标再平均，并报跨重复 sd）；融合口径保留为 `fused_prob_mean` 对照，标注「仅复现，不可作为 K 题表现」。混淆矩阵改为逐重复归一化后平均；校准指标逐重复计算后平均；基线亦逐次计算。
**对结论的影响**：见 SUMMARY §1.5/§1.6 —— 「模式难以学习」的否定结论不变；但「5 题的模式信息显著超出已答 K 题的严重度基线」这条从 +8.1pp 退化为**不可检出**，按三态应记为「K=5 证据不足，K≥20 证据支持」。

## D-R2-12 **基线侧与模型侧口径不一致（独立发现，与 D-R2-11 分开记）**

**现象**：本文件第一版里，模型侧用的是**融合**概率（5 次重复平均），而 `severity_totalK_bins` 基线的随机掩码只用了 **rep0**，`diff_model_minus_baseline` 于是变成「融合模型 vs 单次基线」的错配比较。
**为什么会发生**：基线的分箱规则依赖「已答哪 K 题」，随机题序下每个重复的已答集合不同，第一版为省算力只用了 rep0；而模型侧沿用了原版的融合写法。两者叠加使差值虚高。
**修正**：基线改为**逐次计算**（每个重复用该重复的掩码与该重复的 train 分箱规则），差值在每轮重抽样内**逐重复配对相减**再平均，CI 直接由差值分位数给出（`diff_lo/diff_hi`，不再是两个独立区间相减）。
**影响**：融合口径下 K=5 的差值 +0.081 [+0.024,+0.138]（看似显著）在逐次配对口径下变为不可检出（见 `r2_baselines.csv` 的 `diff_ci_crosses_0` 列与 `r2_fused_invalidated.csv`）。
**这条与 D-R2-11 的区别**：D-R2-11 是「模型自身用了超过 K 题的信息」；本条是「模型与基线用了不同的重复次数」，即使模型侧口径正确，若基线仍用 rep0 也会错配。

## D11 关于 R3 的 `calib_ab` 解包 bug
- 该 bug 出现在 `r3_calibration.py`（`a, b = lib.calib_ab(...)` 解 3 元组），**不在本文件**：R2 全部调用都是 `a, b, ok = lib.calib_ab(...)` 或 `[x[0] for x in per]`，因此 `r2_calibration.csv` 的 alpha/beta 列**未被污染**（本文件已正常跑通并写出该表）。
- R3 的 bug 发生在写出 `r3_calibration.csv` **之后**的 EIG 环节，所以连 R3 的校准表本身也没被污染；只有 EIG 环节需要重跑。

## D10 与本文件一起提交的辅助产物
- `_run_log.txt`：完整运行日志；`_selftest_calib.txt`：校准估计器的数值自检；
- `_pooling_probe.txt`：融合 vs 逐次的快速核查日志（`r_pooling_probe.py` 生成）；
- `r2_run_meta.json`：机器可读元数据（种子、样本量、口径、bootstrap 规则）。
