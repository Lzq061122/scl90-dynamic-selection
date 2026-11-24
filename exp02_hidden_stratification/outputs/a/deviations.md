# EXP-02A deviations — 偏离记录（每一条都写原因与影响）

> 规范：`RESEARCH_SPEC_ROUND2.md` §2.7　｜　出表规范：`OUTPUT_CONVENTIONS.md` v1
> 依赖的 `exp02.evaluate` 版本：**v1.1.1**（`outputs/x/evaluate_version.json`；裸 `gate` 已移除、
> `worst_group_recall` 缺 `positives` 直接 `KeyError`、配对 p 改 `p_value_recommended`）。
> 若上游再改 `worst_group_recall` 的行为，本目录的 `worst_group_recall` / `worst_group`
> 两列必须重算——`ab_common.worst_group_recall_checked` 会在不一致时直接抛错，不会静默出表。

---

## D-A1 用「40 步轨迹的前缀」代替「逐 K 重跑」（不改变结果，但必须声明）

规范 §2.7 要求各策略在 K=5,10,15,20,30,40 完成测评。实现上每个 (策略, 分区) 只跑一次
`k_max=40`，各 K 的指标读同一条轨迹的 `p[:, K]`。
**依据**：选题只依赖已答信息（因果性），所以 `k_max=40` 的前 K 步与 `k_max=K` 的运行逐位相同。
**证据**：`outputs/a/a_prefix_check.json` —— 6 个策略分别在 `k_max=8` 与 `k_max=40` 上跑同一批
200 位受测者，题号 / 分数 / 概率**逐位相等**（`items_equal` / `answers_equal` / `p_equal` 全 True）。
自检不过时脚本 `raise`，不允许用前缀代替独立重跑。
**影响**：无（只是省掉 5 倍重复回放）。

## D-A2 探针在 `fit` 上拟合、`calib` 只做校准与阈值（比 README 的示例更严）

`ab_common.build_ctx` 用 `D.split_view(ds,"fit")`（7,042 行）拟合 `MaskedProbe` 与
`AssociationTables`，`calib`（3,018 行）只用于 Platt 校准与"同特异度阈值"。
t4 README 的示例是 `MaskedProbe.fit(ds)`（= 全部 10,060 行 train，含 calib）。
**原因**：规范 §2.6 要求"超参/阈值在 calib 上确定"，若探针也见过 calib 就构成轻度循环。
**影响**：探针训练样本从 10,060 降到 7,042（−30%），性能可能略低；这是更保守的方向。

## D-A3 `a_group_recall.csv` 与 `a_group_curve.csv` 内容不同（回应 env 的重复表提醒）

初版两张表字节完全相同（一份内容的两个文件名），会被 Lead 当成两个独立结果重复报告。
现按 env 建议的方案 (a) 拆开：

- `a_group_recall.csv`：**单一主预算 K=20** 上的全部亚组（含 G0 阴性作特异度参照），144 行。
- `a_group_curve.csv`：**跨 K=5..40** 的召回曲线，只保留 G2/G3/G5/G6/G7 与三个困难子群聚合，768 行。

两者列结构相同（同一生成函数），但**行集合不同**，不再互为别名。

## D-A4 同特异度约束的实际达成情况（36 行里 5 行超容差）

预声明容差 `C.SPEC_MATCH_TOL = 0.01`（±1 个百分点）。阈值只在 calib 上定，val 实测特异度：

- 36 个（策略×K）主行里 **5 行超出 ±1pt**：`random@K15`（0.911）、`fixed_high_value@K5`（0.913）、
  `static_greedy@K15`（0.916）、`dynamic_greedy@K15`（0.913）、`rule_aware_ref@K30`（0.886）。
  最大偏离 1.6pt。这些行 `spec_within_tol=False`，**不用于同特异度主张**（SUMMARY 里也没用它们）。
- 配对表（`a_paired_tests.csv`）168 行里 **36 行 `spec_matched=False`**（最大 `spec_gap` 0.023）。
  这些行的 `spec_gap` 明确列出；凡 `|spec_gap| > 0.01` 的对比，结论只作方向参考。
**未做的事**：不用 val 事后对齐特异度（那等于用评价集选阈值，规范 §2.6 禁止）。

## D-A5 控制模型的 bootstrap 只对预声明子集做（其余行 CI 置 NaN）

`a_control_models_full90.csv` 的点估计覆盖 8 个策略 × 6 个 K × 2–3 个子样本（102 行），
但 ΔAUC 的聚类 bootstrap（300 次重拟合）**只对预声明的一组**做：

- 主基线 `static_greedy` 的全部 6 个 K；
- 两个对照策略在 K=20（`dynamic_greedy`、`fixed_high_value`）；
- 主基线的"共同支撑内子样本"（`hard_overlap_flip_6_20`，K=5..40）。

**原因**：96 组 × 300 次 × 4 个模型重拟合会把脚本拖到小时级，且增量信息有限。
**影响**：未做 bootstrap 的行 `boot_reps=0`、`dAUC_*_ci_low/high` 与 `coef_*_ci_low/high`
**一律为 NaN**（不是把点估计当区间）。SUMMARY 只引用有 CI 的行。
（初版实现里系数的 CI 误用了点估计的系数向量，导致 `lo==hi==point` 的零宽 CI 与
"300 次重抽样结果一模一样"的自相矛盾；已修正为记录**每次重拟合**的系数。）

## D-A6 控制量来自完整 90 题 → `info_scope=full90`，单独出表；且共同支撑不足是结果本身

`flip_distance`、`total`、`max_factor_mean`、严重度分位都是**完整答卷**的事后派生量。
按 `OUTPUT_CONVENTIONS` 第 1 条，`a_control_models_full90.csv` 整表 `info_scope=full90`、
`usable_for_deployment=False`，**不与 `a_overall_by_budget.csv` 等 answered_k 表并列**。

此外，`a_common_support.csv` 量化了分组比较的外推范围：
`flip_bin × severity` 与单用 `severity` 的**共同格数为 0**，`flip_bin` 只有 2 个共同格、
覆盖 G3 的 30.8% / G7 的 20.4%。因此：

- 用"控制严重度后的分组差异"下结论**在本数据里不可识别**（SUMMARY §6 如实写"不可识别"）；
- 另给了共同支撑内子样本（flip 6–20）的模型，作为"不外推"的替代证据（ΔAUC=+0.045，CI 跨 0）。

## D-A7 互斥两组的 p 用**簇水平随机化检验**，不用百分位 bootstrap p

配对（同人前后）用 McNemar 精确检验（`p_value_recommended`，见 `a_paired_tests.csv`）。
G3 vs G7 / near vs rest 是**互斥两组**（且每个 `pattern_hash` 簇整簇落在同一组），
没有 McNemar 可用；而百分位 bootstrap 的 p 在分布不跨零时恒为 0（r-seq C9e 已报），
不可单独作为 p。故实现 `ab_common.cluster_perm_p` / `mh_perm_p`：整簇层面重排 A/B 归属
500 次，得到随机化 p（`test=cluster_permutation` / `mh_cluster_permutation`）。
**代价**：置换单位是"簇"，粒度比逐人粗，p 偏保守（例：G3_vs_G7 在控 flip_bin 后
点估计 −1.7pt、CI 排除 0，但置换 p=0.273）。SUMMARY 里两种量都给，不混用。

## D-A8 `worst_group_recall` 的自我保护与版本依赖

`evaluate.worst_group_recall` 曾因 df 缺 `positives` 列而**静默跳过样本量门槛**（r-seq C3c）。
本脚本给出 `ab_common.worst_group_recall_checked`：

1. 显式检查 `positives` 列存在（缺列直接 `KeyError`）；
2. 自己按 `positives ≥ 300` 过滤一遍；
3. 与 `evaluate.worst_group_recall` 的返回值**逐项对拍**（组数 + 最差召回），不一致即 `AssertionError`。

**影响**：若上游再改该函数语义，本目录跑不出表（宁可崩，不要静默给错口径）。
`gate` 一律写 `gate_recall` / `gate_records`，表内无裸 `gate` 列。

## D-A9 G2/G5/G6 在 val 上只到 count_only（预声明门槛的实际后果）

规范 §2.7 把 G3/G5/G6/G7 列为主要群体、G2 为探索性。但 val 里阳性数为
G3=439、G7=358、G6=75、G5=58、G2=15。
按预声明门槛（n≥300 推断 / 80–300 探索 / <80 只报计数），**G5/G6/G2 在 val 上够不到探索线**
（`a_group_recall.csv` 的 `gate_recall` 列已标注）。
**没有做的事**：没有为了"凑够样本"把 train/val 合并、也没有降低门槛。
**影响**：SUMMARY 的"最差主要亚组"实际上是在 {G3, G7} 之间取最差（36 行全是 G3）。

## D-A10 `random` 用三个固定种子，主表用主种子

`random` 的题序逐人独立，种子间有真实波动。跑了 `20261021/22/23` 三个种子
（`a_overall_by_budget.csv` 用 `seed` 列区分），报告主行用 20261021，种子敏感度写进 SUMMARY §2。
K=20 召回 0.840/0.815/0.863（±2.4pt）。**没有**用"挑一个最有利的种子"。

## D-A12 02A 不写 `outputs/_traces/`（逐人中间结果只落 `outputs/cache/ab/`）

规范 §2.3 的 `Trajectory` 与"逐人轨迹写 `_traces/`"是 **02B 的交付要求**（§2.8）。
02A 的逐人中间结果是"每个策略在 val/calib 上的 41 步概率轨迹"，体积 11 MB 级别的冗余，
且 02A 的产物全部是聚合表。故 02A **只**把逐人数组存进 `outputs/cache/ab/*.npz`
（`C.assert_private_path` 硬闸 + `.gitignore` 排除 `outputs/cache/`），
`outputs/_traces/` 下没有 02A 目录。`scripts/ab_verify.py` 显式检查这一点：
cache 里 npz ≥10 个且全部位于不入库区域，02B 的 `_traces/b_*` 目录 ≥18 个。

> 若 Lead 汇总需要 02A 的逐人轨迹（例如为了做 02B 那种反事实），
> 可直接从 `outputs/cache/ab/*.npz` 重建——它含 `ids / items / answers / p / stop_step`，
> 与 `Trajectory` 字段一一对应。

## D-A11 `a_miss_flip_hist.csv` 是图 3 的源表（新增，回应 env 的图源登记要求）

图 3 原先是画逐人点（`flip_distance` 散点/直方图），无法追溯到任何聚合表。
现改为由 `a_miss_flip_hist.csv`（等宽 2 分箱的漏报/全部阳性计数与占比，`flip_distance`
截断到 45）生成，登记在 `outputs/x/fig_manifests/a.json`。**图不再包含任何逐人点**。

## D-A13 删除早期版本的 `a_control_models.csv`（避免"两张控制模型表"）

第一版脚本写出 `a_control_models.csv`（`info_scope=full90_covariates_posthoc_only`，
不在 `OUTPUT_CONVENTIONS` 第 1 条的取值域内），后来改为
`a_control_models_full90.csv`（`info_scope=full90`、`usable_for_deployment=False`）。
两份内容高度重叠，会被 Lead 当成两个独立结果 → **已删除前者**。
`outputs/a/` 下与控制模型相关的文件现在只有 `a_control_models_full90.csv`。

## D-A14 增列 `groups_used`（env 终审建议，让"最差亚组只有两组可比"在表内自证）

env 终审指出：`a_overall_by_budget.csv` 只有 `n_groups_used=2`，读者得自己推断是哪两组。
现按建议增列（`evaluate` v1.1.1 已返回该字段，`worst_group_recall_checked` 之前把它丢了）：

- `groups_used`：真正进入 min 的组名，逐行 `G3;G7`（96/96）；
- `gate_metric_worst_group`：门槛按什么量施加，逐行 `positives`。

**影响**：只增列，**不改任何数值**（`ab_verify.py` 仍校验原有关键数字）。
SUMMARY §1/§3 措辞同步改为"在预声明门槛内只有 G3/G7 可比较、最差者恒为 G3"，
`ab_verify.py` 另加断言（`groups_used` 恒为 `G3;G7`），防止将来门槛或分区变化时这句话悄悄失效。
