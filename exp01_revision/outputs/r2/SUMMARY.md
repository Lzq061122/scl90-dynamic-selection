# EXP-01-R2 阳性模式识别准确率的**口径修正**（SUMMARY）

- 规范：`RESEARCH_SPEC_ROUND2.md` §R2。数据 SHA256 校验通过=True；train=10060 拟合、val=2156 评价、test=2155 **0 次使用**。
- 模型 = 原版同一个多分类 logit（`fit_multi_probe`，C=0.5、掩码档位 [2, 3, 5, 8, 10, 15, 20, 25, 30, 40, 60, 90]、draws=5、seed=20261124）。本轮只重算**指标口径**，不换模型、不改任何原文件。
- 类别空间 = ['G0'] + ['G2', 'G3', 'G5', 'G6', 'G7']；阳性内部 945 行（阳性率 0.4383）。
- **主口径 `pooling=per_repeat_mean`**：随机题序每次重复**单独**算指标再对 5 次取均值（= 一次 K 题测评的期望表现）；**对照口径 `pooling=fused_prob_mean`**：5 个掩码的概率先融合再取 argmax（= EXP-01 原口径，仅复现对照）。
- 全部 CI = 按 `pattern_hash` 聚类 bootstrap，1000 次；随机题序的 CI 在每轮重抽样内先逐次取均值，故同时覆盖聚类与重复变异。
- 题序命名按 spec §0.6：原版 `greedy` = 本轮的 `static_greedy`（固定题序，非动态）。

> **两条独立路径互证（本轮最强证据之一）**：我用 `r_pooling_probe.py` 独立算出K=5 的 `legacy_top1_pos_over_all` 融合 **0.3353** / 逐次 **0.3026**；r-audit 的 R7 审查（`exp01_revision/outputs/r7/`）算出的也是 0.3026 → 0.3353，**逐位一致**。两个成员、两份代码、互不相干 ⇒ 融合越界不是估计误差，是确定的口径错误。

> **没有任何一行的并集等于 K**：2156 行 × 6 个预算，`n_rows_union_equals_K` 全部为 0；K=5 时并集平均覆盖 **22.4 题（4.47×K）**，K=40 时覆盖 **85.2 题（2.13×K，≈全卷 90 题）**。⇒ 融合不是「个别行偶然」，而是**系统性越界**；K=40 的融合值几乎等于看了全卷。

---

## 1. 原结论 → 问题 → 新方法 → 重算结果 → 是否改变判断

### 1.1 原结论
- 「多分类 top-1 在 5 题时 0.765、90 题时 0.401；判断是否阳性很容易但判断是哪种阳性很难 → 模式难以学习」（`exp01_intrinsic/outputs/e/SUMMARY.md` §2）。

### 1.2 问题（两个，互相独立）
**P1 分母与类别空间不一致**：`e_probe.py` L254 把**预测**限制在 5 个阳性类，L255 的**分母**却是全部 2156 行（含 G0 1211 行）。阴性样本必然计错 ⇒ 该指标数学上限 = 阳性率 **0.4383**，原报告把 0.401 当作接近天花板来解读，是错的。

**P2 随机题序的概率融合越界**（与 EXP-01 R7 审查的 high 级问题同源）：随机题序每个 repeat 用**不同**的 K 题掩码，原版先 `np.mean(probs, axis=0)` 融合5 个掩码的概率，再取 argmax。

| K | 5 次掩码并集平均覆盖题数 | 相对 K | 并集恰为 K 的行数 |
|---|---|---|---|
| 5 | 22.36 | 4.47× | 0/2156 |
| 10 | 40.06 | 4.01× | 0/2156 |
| 15 | 53.84 | 3.59× | 0/2156 |
| 20 | 64.35 | 3.22× | 0/2156 |
| 30 | 78.16 | 2.61× | 0/2156 |
| 40 | 85.21 | 2.13× | 0/2156 |

⇒ **融合值等于用了远超 K 题的信息**，不能作为「K 题表现」。本文件把它降为对照口径，主口径改为逐次评价。

### 1.3 新方法
- 三个口径分开报：①含 G0 的完整 6 类准确率（仅完整性）；②**真实阳性内部**的模式识别准确率（主指标）；③原版口径（精确复现原数字，融合口径最大差 < 1e-6）。
- 主口径 = **逐次算指标再平均**，并报跨重复 sd；融合口径并列且标注不可用于 K 题表现。
- 各模式 per-class 召回/精确/F1，**5 类空间（条件召回）与 6 类空间（把预测 G0 计为漏报）各一套**；macro 在固定类别集合上定义，另给 n≥300 的推断级 2 类版本。
- 5×5 与 6×6 混淆矩阵（每次重复单独归一化后平均）+ 计数均值。
- 阳性内部基线：多数类、**可部署**严重度基线（只用已答 K 题的总分/均分，逐次计算）、full-90 严重度参照（显式标注用了未答题）。
- 各模式概率用标准 logistic calibration 诊断（alpha/beta/Brier/LogLoss/ECE，与 R3 同一套）：主口径逐次平均，融合口径并列，另给 train 内 25% 独立校准分区的 Platt 修正（校准器从不接触 val）。

### 1.4 重算结果（随机题序，主口径 = 逐次平均）

| 指标 | K=5 | K=10 | K=15 | K=20 | K=30 | K=40 | K=90（full） |
|---|---|---|---|---|---|---|---|
| **主指标 `acc_within_positive`** | 0.690 | 0.746 | 0.771 | 0.796 | 0.823 | 0.847 | 0.915 |
| 原版口径 `legacy_top1_pos_over_all` | 0.303 | 0.327 | 0.338 | 0.349 | 0.361 | 0.371 | 0.401 |
| 完整 6 类 `acc_6class_all` | 0.694 | 0.733 | 0.765 | 0.784 | 0.817 | 0.841 | 0.897 |
| macro-recall（固定 5 类） | 0.329 | 0.371 | 0.410 | 0.457 | 0.542 | 0.597 | 0.742 |
| macro-F1（固定 5 类） | 0.304 | 0.360 | 0.417 | 0.475 | 0.573 | 0.624 | 0.747 |
| macro-F1（仅 G3/G7） | 0.747 | 0.811 | 0.834 | 0.860 | 0.883 | 0.904 | 0.957 |

*（K=90 一列取 `order=full`：90 题时全部题目都已作答，「题序」不再有意义。）*

- **主指标：5 题 = 0.690（跨重复 sd 0.006）[0.666,0.713]；20 题 = 0.796；90 题 = 0.915 [0.898,0.932]**。
- 融合口径同位置为 5 题 0.765、20 题 0.851、90 题 = 主口径（K=90 只有一次掩码）；虚高幅度 K=5 **+0.075**、K=20 +0.055。
- 阳性内部多数类基线 = 0.465；可部署严重度基线（只用已答 K 题总分，逐次计算）= 0.672（K=5）；full-90 严重度参照（用未答题）= 0.823（K=5）。
- K=5 时模型 − 可部署严重度基线 = +0.019 [+0.008,+0.029]（融合口径下这条曾为 +0.081 [+0.024,+0.138]）；该分箱方案的事后最优可达 = 0.677。
- per-class 召回（5 类空间，K=5 → K=90，主口径）：G2 0.000 → 0.333；G3 0.831 → 0.961；G5 0.014 → 0.655；G6 0.000 → 0.813；G7 0.801 → 0.947。
- macro-F1：K=5 0.304 → K=90 0.747；只看推断级 G3/G7 时 K=90 macro-F1 = 0.957。

### 1.5 是否改变判断

| 原判断 | 修正后 | 是否改变 |
|---|---|---|
| 模式难以学习（5 题 33.5% → 90 题 40.1%） | 阳性内部真实准确率 5 题 69.0%、90 题 91.5%；原数字是分母错误 | **改变** |
| 5 题几乎学不到模式 | 5 题 69.0%，高于多数类基线 46.5% | **改变** |
| 5 题的模式信息明显超出「已答 K 题的严重度」 | 逐次口径 5 题 69.0% vs 严重度基线 67.2%，差值 +1.9pp [+0.8,+2.9]（融合口径下虚高为 +8.1pp） | **改变（原主张被削弱/消失）** |
| 各阳性模式都难以区分 | 大类 G3/G7 的 K=90 召回 = 0.961/0.947；稀有类 G2/G5/G6 = 0.333/0.655/0.813；macro-F1 K=90 仅 0.747 | **部分保留**（困难在稀有类与小题量） |
| 模式识别有 ~40% 的理论上限 | 完整答卷的规则模式由 R0 **直接确定、准确率 100%**；90 题模型表现只是模型能力参照，**不是模式识别的理论上限** | **改变** |

**口径敏感性（captain 点名）**：若改用逐次平均，主指标从 **0.765 变为 0.690**（K=5，虚高 +0.075）。判断是否改变：**是** —— 「模式难以学习」的否定结论仍成立（0.690 远高于多数类基线 0.465 与原版口径），但「5 题的模式信息显著超出已答 K 题的严重度基线」这条从 +8.1pp 退化成下面这张三态表里的「证据不足」。

### 1.6 「模型 vs 可部署严重度基线」的三态判定（配对差值 + 聚类 CI）

模型侧与基线侧**都是逐次口径**；差值在每轮重抽样内逐重复配对相减再平均，CI 由差值本身的分位数给出（不是两个独立区间相减）。

| K | 模型准确率 | 严重度基线准确率 | 配对差值 | 95%CI | 判定（三态） |
|---|---|---|---|---|---|
| 5 | 0.690 | 0.672 | +1.9pp | [+0.8, +2.9] | 证据支持（模型更高） |
| 10 | 0.746 | 0.727 | +2.0pp | [+0.9, +3.0] | 证据支持（模型更高） |
| 15 | 0.771 | 0.740 | +3.1pp | [+2.0, +4.2] | 证据支持（模型更高） |
| 20 | 0.796 | 0.763 | +3.3pp | [+2.1, +4.5] | 证据支持（模型更高） |
| 30 | 0.823 | 0.772 | +5.2pp | [+3.8, +6.7] | 证据支持（模型更高） |
| 40 | 0.847 | 0.789 | +5.7pp | [+4.1, +7.3] | 证据支持（模型更高） |
| 90 | 0.915 | 0.823 | +9.2pp | [+6.9, +11.6] | 证据支持（模型更高） |

**结论写法（按派单要求的三态，不得含糊）**：**K=5：证据不足（与可部署严重度基线无可检出差异）**；K≥20：证据支持模型优于严重度基线。不得写成「略高/略低」，也不得只报有利的 K。融合口径下 K=5 曾有 +8.1pp 的「显著优势」，那是把融合模型和单次基线错配比较的产物。

### 1.7 「融合口径作废」清单（供《EXP-01 研究结论修正报告》直接引用）

完整机器可读版：`r2_fused_invalidated.csv`（含逐条 note 与 sd）。以下为关键行：

| 产物 | 指标 | 位置 | 融合值 | 逐次值 | Δ | 是否改变判断 |
|---|---|---|---|---|---|---|
| r2_multiclass_metrics.csv | `acc_within_positive` | random/K=5 | 0.765 | 0.690 | 0.075 | 是：虚高约 4–8pp，K=5 的 0.765 不成立（实际 0.690） |
| r2_multiclass_metrics.csv | `acc_within_positive` | random/K=20 | 0.851 | 0.796 | 0.055 | 是：虚高约 4–8pp，K=5 的 0.765 不成立（实际 0.690） |
| r2_multiclass_metrics.csv | `acc_within_positive` | random/K=40 | 0.890 | 0.847 | 0.043 | 是：虚高约 4–8pp，K=5 的 0.765 不成立（实际 0.690） |
| r2_multiclass_metrics.csv | `legacy_top1_pos_over_all` | random/K=5 | 0.335 | 0.303 | 0.033 | 是：原报告 0.3353 应改为 0.3026（K=5） |
| r2_multiclass_metrics.csv | `legacy_top1_pos_over_all` | random/K=20 | 0.373 | 0.349 | 0.024 | 是：原报告 0.3353 应改为 0.3026（K=5） |
| r2_multiclass_metrics.csv | `legacy_top1_pos_over_all` | random/K=40 | 0.390 | 0.371 | 0.019 | 是：原报告 0.3353 应改为 0.3026（K=5） |
| r2_multiclass_metrics.csv | `acc_6class_all` | random/K=5 | 0.724 | 0.694 | 0.029 | 是：虚高约 3–5pp |
| r2_multiclass_metrics.csv | `acc_6class_all` | random/K=20 | 0.830 | 0.784 | 0.046 | 是：虚高约 3–5pp |
| r2_multiclass_metrics.csv | `acc_6class_all` | random/K=40 | 0.886 | 0.841 | 0.045 | 是：虚高约 3–5pp |
| r2_multiclass_metrics.csv | `macro_recall_5cls` | random/K=5 | 0.365 | 0.329 | 0.035 | 是：虚高约 2–4pp |
| r2_multiclass_metrics.csv | `macro_recall_5cls` | random/K=20 | 0.479 | 0.457 | 0.022 | 是：虚高约 2–4pp |
| r2_multiclass_metrics.csv | `macro_recall_5cls` | random/K=40 | 0.617 | 0.597 | 0.020 | 是：虚高约 2–4pp |
| r2_multiclass_metrics.csv | `macro_f1_5cls` | random/K=5 | 0.332 | 0.304 | 0.028 | 轻微：K≤15 明显，K≥20 缩小到 <1.5pp |
| r2_multiclass_metrics.csv | `macro_f1_5cls` | random/K=20 | 0.499 | 0.475 | 0.024 | 轻微：K≤15 明显，K≥20 缩小到 <1.5pp |
| r2_multiclass_metrics.csv | `macro_f1_5cls` | random/K=40 | 0.668 | 0.624 | 0.045 | 轻微：K≤15 明显，K≥20 缩小到 <1.5pp |
| r2_per_class.csv | per-class 召回（K=5） | random/K=5 | 0.000 / 0.870 / 0.000 / 0.000 / 0.953 | 0.000 / 0.831 / 0.014 / 0.000 / 0.801 | 0.000 / 0.039 / -0.014 / 0.000 / 0.152 | 是：per-class 召回同样虚高 |
| r2_calibration.csv | `calib_alpha[G2]` | random/K=5 | 7.906 | 1.061 | 6.845 | 是：融合把概率压平，alpha/beta/ECE 都不可引用 |
| r2_calibration.csv | `calib_beta[G2]` | random/K=5 | 2.744 | 1.193 | 1.551 | 是：融合把概率压平，alpha/beta/ECE 都不可引用 |
| r2_calibration.csv | `ece_q10[G2]` | random/K=5 | 0.008 | 0.004 | 0.004 | 是：融合把概率压平，alpha/beta/ECE 都不可引用 |
| r2_calibration.csv | `calib_alpha[G3]` | random/K=5 | 3.766 | 0.157 | 3.609 | 是：融合把概率压平，alpha/beta/ECE 都不可引用 |
| r2_calibration.csv | `calib_beta[G3]` | random/K=5 | 4.124 | 1.141 | 2.983 | 是：融合把概率压平，alpha/beta/ECE 都不可引用 |
| r2_calibration.csv | `ece_q10[G3]` | random/K=5 | 0.112 | 0.022 | 0.091 | 是：融合把概率压平，alpha/beta/ECE 都不可引用 |
| r2_calibration.csv | `calib_alpha[G5]` | random/K=5 | 3.459 | -0.126 | 3.585 | 是：融合把概率压平，alpha/beta/ECE 都不可引用 |
| r2_calibration.csv | `calib_beta[G5]` | random/K=5 | 2.277 | 1.032 | 1.245 | 是：融合把概率压平，alpha/beta/ECE 都不可引用 |
| r2_calibration.csv | `ece_q10[G5]` | random/K=5 | 0.021 | 0.010 | 0.011 | 是：融合把概率压平，alpha/beta/ECE 都不可引用 |
| r2_baselines.csv | `diff_model_minus_baseline`(severity_totalK) | random/K=5 | 0.081 | 0.019 | 0.063 | 是：融合口径的差值是把「融合模型」与「单次基线」错配比较 |
| r2_baselines.csv | `diff_model_minus_baseline`(severity_totalK) | random/K=10 | 0.073 | 0.020 | 0.053 | 是：融合口径的差值是把「融合模型」与「单次基线」错配比较 |
| r2_baselines.csv | `diff_model_minus_baseline`(severity_totalK) | random/K=15 | 0.072 | 0.031 | 0.041 | 是：融合口径的差值是把「融合模型」与「单次基线」错配比较 |
| r2_baselines.csv | `diff_model_minus_baseline`(severity_totalK) | random/K=20 | 0.077 | 0.033 | 0.044 | 是：融合口径的差值是把「融合模型」与「单次基线」错配比较 |
| r2_baselines.csv | `diff_model_minus_baseline`(severity_totalK) | random/K=30 | 0.084 | 0.052 | 0.032 | 是：融合口径的差值是把「融合模型」与「单次基线」错配比较 |
| r2_baselines.csv | `diff_model_minus_baseline`(severity_totalK) | random/K=40 | 0.101 | 0.057 | 0.043 | 是：融合口径的差值是把「融合模型」与「单次基线」错配比较 |

## 2. 必须写明的两句话（spec §0.5 纪律）

1. **完整答卷的规则模式由 R0（C1∨C2∨C3 位组合）直接确定，与任何模型无关，准确率 100%。**本文件所有 <100% 的数字描述的都是「从 K 题部分作答反推该模式」的模型能力，不是模式识别本身的上限。
2. **分类准确率高 ≠ 选题有效**（spec §0.5）。本文件不涉及决策收益；收益必须用真实答卷回放验证（EXP-02）。

## 3. 混淆矩阵与概率校准

- `r2_confusion.csv`：`space=6x6_incl_G0` 与 `space=5x5_positives_only`，**每次重复单独算混淆矩阵、行归一化后再平均**（`count_mean` 为计数均值）；`pooling=fused_prob_mean` 的行为融合对照。
- 图 1 `figures/r2_confusion.png`：主口径两种类别空间并列。
- 图 2 `figures/r2_perclass_baselines.png`：per-class 召回 + 主口径/融合口径/三条基线。
- `r2_calibration.csv`：`source` 列有四种 —— `main_per_repeat`（主口径，逐次平均）、`main_fused_contrast`（融合对照）、`nested_raw` / `nested_platt`（train 内独立校准分区，2 次嵌套，单掩码）。
  - random 题序（逐次平均后）beta = 0.66~1.25；单次掩码的固定题序 beta = 0.42~1.20（92% 的单元 <1 = 过度自信）；
  - Platt 修正后 beta = 0.91~1.99、ECE 由 0.013 降到 0.009，但 argmax 准确率几乎不变（单调重标定只改读数、不改排序）。
- 关键：原报告 `calib_slope` 是 `y ~ logit(p)` 的 **OLS 斜率**（被当成理想 1），与 `logit P(Y=1)=α+β·logit(p)` 的 β 不是同一统计量；即使完全校准，OLS 斜率也远小于 1（数值自检 `outputs/r2/_selftest_calib.txt`）。完整重算见 R3。

## 4. 其他模式识别实验的口径检查（同批产物）

共 13 项，其中非「通过」10 项，明细见 `r2_crossfile_audit.csv`：

| check | 文件 | 判定 | 问题 |
|---|---|---|---|
| A1 | e_group_performance.csv | 问题 | top1_all 的类别空间 = 5 个阳性类，分母 = 全部 val（含 G0） |
| A2 | e_group_performance.csv | 通过 | 把 top1_all 除以阳性率即可还原成【融合口径】的阳性内部准确率 |
| A3 | e_group_performance.csv / e_group_vs_positive.csv | 问题 | `top1_all`（含 G0 分母）与 `model_top1`（阳性分母）在报告中被并列引用 |
| A4 | e_group_vs_positive.csv | 通过 | pooled_all 分层的 model_top1 与融合口径的主指标同源（阳性分母、5 类空间） |
| A5 | e_group_vs_positive.csv | 问题 | 样本量门槛：n<80 只报计数、80-300 只做探索；文件无 adequacy 列且对小层直接给 CI |
| A6 | e_group_vs_positive.csv | 问题 | macro_recall 的类别集合在 bootstrap 内随重抽样变化（gp=[x for x in grp_present if (yl==x).any()]），且 groups_present 已按 n>=5 预筛 |
| A7 | e_group_vs_positive.csv | 通过 | 层规则基线与模型的类别空间（5 阳性类）、分母（阳性）一致 |
| A8 | e_group_pair_within_decile.csv | 问题 | 两两 AUC 的类别空间是 2 类（只在 g_a ∪ g_b 内），与 ovr_auc 的 5 类空间不同 |
| A9 | e_group_pair_within_decile.csv | 问题 | 无 adequacy 列；min(n_a,n_b) 可低至 5；仅在两者都 >=25 时才给 CI |
| A10 | e_group_pair_within_decile.csv | 轻微问题 | 同一 budget 内所有题对共用 bootstrap 种子 SEED+53*k |
| A11 | e_group_performance.csv | 问题 | ovr_recall 的 argmax 限定 5 个阳性类（条件召回）；标准 6 类召回把 pred=G0 记为漏报 |
| A13 | e_group_performance.csv / e_group_vs_positive.csv | 问题 | 随机题序的 5 次重复用不同掩码，算法把 5 个概率**融合**后再取 argmax，等于用了远超 K 题的信息（同 EXP-01 R7 high 级问题） |
| A12 | 全部 | 需在文档中显式声明 | 完整答卷的规则模式由 R0 直接确定（准确率 100%），模型指标只是能力参照 |

- `e_group_vs_positive.csv`：**内部自洽**（阳性分母、5 类空间、train-only 层规则），但与 `top1_all` 跨文件并列引用；且无 adequacy 列（n_pos<80 的行仍报 CI）。
- `e_group_pair_within_decile.csv`：**条件 2 类空间**的 AUC，与 ovr_auc 不可比；无 adequacy 列、min(n_a,n_b) 低至 5、CI 仅部分行给出、同预算内共用 bootstrap 种子。
- `e_group_performance.csv` 的 `ovr_recall` 是**条件召回**；6 类空间下明显更低（见 `r2_per_class.csv` 的 `recall_6cls`）。
- **融合越界（A13）同样污染 `e_group_vs_positive.csv` 与全部随机题序数字**，不限于本文件的指标。

## 5. 局限

- val 已在本仓库历史实验中被多次使用，**不是独立测试集**；本文件只是「另一次内部复现」。
- G2(n=15)/G5(n=58)/G6(n=75) 只做探索或计数；G2 的 per-class 指标不作推断。
- 多分类探针只有 logit 一种，未做 hgb 多分类敏感性。
- `static_greedy` 仍是 train-only 的**固定**题序，不是动态选题。
- 严重度基线固定 10 箱、层内最少 20 条 train 阳性，未做敏感性扫描。
- `severity_*_full90_*` 基线使用了未答题信息，只能作为「严重度能解释多少」的参照。
- 主口径对 5 次重复取平均，仍只是「随机掩码」这一族题序下的期望；系统性的固定题序（如按严重度设计）可能更好也更差。

## 6. 文件

- `outputs/r2/r2_multiclass_metrics.csv`
- `outputs/r2/r2_confusion.csv`
- `outputs/r2/r2_per_class.csv`
- `outputs/r2/r2_baselines.csv`
- `outputs/r2/r2_calibration.csv`
- `outputs/r2/r2_crossfile_audit.csv`
- `outputs/r2/r2_pooling_contrast.csv`
- `outputs/r2/r2_pooling_coverage.csv`
- `outputs/r2/r2_fused_invalidated.csv`
- `outputs/r2/r2_run_meta.json`
- `outputs/r2/SUMMARY.md`
- `outputs/r2/deviations.md`
- `outputs/r2/figures/r2_confusion.png`
- `outputs/r2/figures/r2_perclass_baselines.png`
- 脚本：`exp01_revision/scripts/r2_multiclass.py` + `r_metrics_lib.py`（另 `r_pooling_probe.py` 为快速核查脚本，字体 Microsoft YaHei）
