# EXP-02C 偏离与实现记录（deviations.md）

> 规范：`RESEARCH_SPEC_ROUND2.md` 2.9 / 0.4 / 0.6；出表规范：`exp02_hidden_stratification/OUTPUT_CONVENTIONS.md`（v1）。
> 依赖版本：`exp02/evaluate.py` **v1.1.1（冻结，sha256 `12ac43cd…`，30172 B）**，`run_00_sanity.py` 80/80 exit 0。
> 本文件记录**所有**与规范字面不一致之处 + 原因 + 影响。事后未修改任何判定门槛。

---

## D1 停止规则的具体参数（规范只说"首次准备判阴"，没给数值）

- 取 `tau=0.5`、`k_min=5`、`k_max=40`，写死在 `scripts/c_lib.py` 顶部，在看任何结果之前确定。
- 理由：0.5 是概率判定的自然阈值；`k_min=5` 与 `config.BUDGETS_K` 最小预算一致（少于 5 题不给早停机会）；
  `k_max=40` 与 `BUDGET_MAX` 一致。
- **不是**从 val 上调出来的：`c_protocol.json → baseline_diagnostics` 给出池起点 ECE=0.017/0.040，
  说明 0.5 在这个概率尺度上合理。敏感方向另由 `c_threshold_sensitivity.csv`（tau 0.2–0.7）与
  `c_matched_operating_points.csv`（同特异度）检查，结论方向见 SUMMARY §5。

## D2 冻结了**两个**基线而不是一个（规范允许 1–2 个）

- 主结果 `fixed_high_value`（+ 早停），复现 `dynamic_greedy`（+ 同一早停规则）。
- 两个基线的**复核池不同**（1416 vs 1323；阳性 232 vs 187），因此**不合并、不做跨基线平均**，
  所有比较都在各自池内配对完成。
- 影响：`dynamic_greedy` 基线的池里阳性更少、`selective` 只筛到 24% 人群，统计功效更低；
  两个基线在 `risk_aware` 上结论不同（fixed：L=10 不显著；dynamic：L=10 显著 +27.2），
  SUMMARY 已分别照录，没有挑有利的那个。

## D3 `selective_review` 的门槛取 `calib` 池内 `q` 的分位数（覆盖 50%）

- 规范只说"自行决定是否复核"。这里用**硬性预声明**：目标复核比例 50%，门槛 `g` = `calib` 复核池上
  困难加权概率 `q` 的 50% 分位（`g = 0.5123`）。
- **标定过程不看任何召回/误报结果**（只取分布分位数），避免"用评价结果调门槛"。
- 潜在乐观偏差：基础/加权探针都在 `train`（含 `calib`）上拟合，而 `g` 在 `calib` 上取分位 →
  这一处对 val 无信息泄漏，但 `calib` 本身是训练内分区，`g` 可能略偏。影响：`g` 只决定"审谁"，
  不决定分类器与阈值，且 C6（severity 对照）用**同样人数**作对照，二者可比。

## D4 新增 2 个对照臂（规范 2.9 之外）

- `uniform_delay`：**关键对照 #3** 要求的"统一延迟停止"。定义为——同选题机制（困难加权贪心）、
  **不筛选人群**、总追加题量与 `selective_review` **逐 L 对齐**（例如 L=10 时全员≈4.5 题）。
  余数用固定种子随机分摊（`RANDOM_REVIEW_SEED=20261124`），避免按行号造成系统偏差。
- `severity_gated_review`：队长追加的"第 6 种解释"对照——**同人数、同深度、同选题机制**，
  唯一差别是把"筛谁"从困难加权概率 `q` 换成**已答部分均分**（纯已答信息、不用探针）。
- 两者在 `c_strategy_comparison.csv` 里以 `role=confound_arm` 标出，**不参与"策略优劣"排名**，
  只用于混杂对照；SUMMARY 已把它们单独标注。

## D5 `fixed_review` 题序的定义（规范只说"训练阶段确定的统一复核题序"）

- 定义：训练集 `total ≤ 60% 分位`（"看起来阴性"区间，n=6062，阈值 `total≤38`，阳性率见
  `outputs/cache/c_fixed_review_order.json`）内的**单题 AUC** 降序。
- 与 `fixed_high_value` 前 10 题重叠 **4/10**（`c_protocol.json → fixed_review_overlap_top10_with_fixed_high_value`），
  说明两者不是同一条题序，比较有意义。
- 用到训练期聚合信息 `total`（C1 的派生量），**推理期不使用**；路线标 `pure_data(train-time aggregate)`，
  不与纯数据驱动臂混为一谈。

## D6 `risk_aware_review` 的训练期权重用到了规则派生标签（必须单独标注）

- `w = 1 + 3·hard_positive + 4·hard_near_boundary`（`hard_positive`、`hard_near_boundary` 由
  `data.build_strata` 按 G 组与 `flip_distance` 定义，都是**规则派生的事后标签**）。
- 规范 2.4 允许"训练时用规则组别作辅助监督"，但要求单独标注 → 该臂 route 标记为
  `pure_data_inference + rule_derived_training_weights`，SUMMARY 里也是单列说明。
- 推理期只用 `observe(state)`：`c_lib.pick_by_value(mode="risk")` 只读已答分数/掩码。
- **该臂的权重是最激进的**（贴线困难阳性 1+3+4=8 倍），若结果对它不利也不能解释为"权重没调好"的借口；
  SUMMARY §4 已如实写出它在目标亚组（G3/贴线层）上没有优势。

## D7 同特异度对照的阈值是**在评价分区上**搜出来的

- `c_matched_operating_points.csv` 每行带 `threshold_selected_in_sample=True`：把该臂最终概率的完整
  前沿（阈值→挽回/新增误报）算出来，在"新增误报 ≤ `continue_original@0.5`"约束下取挽回最大点。
- 这**不是**可部署工作点（规范与出表规范都禁止把它当主表结论），只回答"同特异度下是否仍占优"。
  可部署阈值只有预声明的 0.5（`threshold_from_calib=0.5`）。
- 该表另有 `degenerate=False` 列（本实验没有全判阴的退化点）；判定不可行用 `fp_cap_reachable` 而**不是** `feasible`
  （按 `OUTPUT_CONVENTIONS` 第 1 节第 4 条，`feasible` 语义已变）。

## D8 "每 1000 人"的分母口径（规范未明确指哪个人群）

- 主口径：**进入复核池者**（`*_per_1000`，n=1416/1323）——这是复核策略真正影响的人群。
- 同时给另一套口径：**全部评价对象**（`*_per_1000_universe`，n=2156），便于与其他子实验对齐。
- 预声明门槛（≥10 挽回 / ≤5 新增误报）**只在池口径上判定**；若读者按 universe 口径换算，
  数值约为池口径的 0.61–0.66 倍，门槛判定会更严，结论方向不变。

## D9 样本量门槛（规范 0.4 第 4 条）的实际执行

- 复核池阳性 232（fixed）/ 187（dynamic）→ `gate_recall=explore`（80–300）。
- 亚组：G3 阳性 162 → `explore`；G5 7、G6 24、G7 26、G2 13 → **`count_only`，只报计数**
  （`c_recovery_by_group.csv` 的 `gate_recall`/`tests_reliable` 列即为该执行）。
- `hard_near_boundary` 阳性 142 → `explore`。
- **明确不做的推断**：不给 G5/G6/G7 之间的挽回率排名下结论；不在小样本亚组上做显著性检验。

## D10 `evaluate.py` 版本迁移（v1.1 → v1.1.1）与重算范围

- 首轮结果曾用 v1.1 之前的 API（`p_two_sided`、裸 `gate`、`feasible`）。收到 r-seq/env 通知后：
  1. `c_lib` 的 bootstrap 差值函数改出 `p_boot_descriptive`（描述性），配对检验另报
     `p_value_recommended`（= McNemar 精确，`b/c` 一并报）；
  2. 亚组表删裸 `gate`，改 `gate_recall`（阳性口径）/`gate_records`（记录口径），并**保留 `positives` 列**；
  3. 所有表加 `info_scope=answered_k`（本实验无 `full90` 行）；
  4. 工作点/对照表用 `degenerate` 与 `fp_cap_reachable`，不用 `feasible`；
  5. 所有聚类 bootstrap 调用处加**长度一致性断言**（`clusters` 必须与 `y`/`pred` 同长同序——
     复核池按 mask 切片后容易错位）。
- 上述改完后 `c_01 → c_05` **全流程重跑**（`c_strategy_comparison` 等所有表都是最终版本产物）。
- 自检：`python exp02_hidden_stratification\scripts\x_table_lint.py --strict` → `c/` 全部通过
  （唯一的 `BARE_GATE`/`NO_INFO_SCOPE` 违规来自 `a/`，不是我的目录）。

## D11 一次编码事故（不影响数值，留档）

- 期间用 PowerShell `Get-Content -Raw` + `Set-Content -Encoding UTF8` 批量替换 `c_lib.py` / `c_03_confounds.py`
  的中文，导致这两个文件的中文注释被双重编码（代码逻辑本身未受影响）。
- 已用**文件写入工具**完整重写两个文件（不是转码修补），随后 `py_compile` + 全流程重跑通过。
  数学结果未变（重跑数值与事故前一致到浮点）。
- 此后再未通过 PowerShell 修改含中文的源码文件。

## D12 没有做 oracle（full90）上限表

- 规范 2.9 要求"候选题收益用真实作答回放验证"，没有要求 oracle 上限；本实验**未做**用完整 90 题
  算的"最多能挽回多少"，因此**没有** `*_full90.csv`，也不存在 `info_scope=full90` 行。
- "上限"信息以另一种方式给出：`c_risk_curve.csv`（判阴后继续 35 题的分组风险曲线），
  仍然是 `answered_k`（只用已答），可部署。

## D13 计算量上的取舍

- 候选池固定 20（`CANDIDATE_POOL`）：全 90 候选约 5× 计算量、对单步贪心排序影响有限；
  候选池敏感性留给 02D 的 `d_candidate_pool_effect.csv`。
- `risk_aware` 与 `standard_greedy` 的**每步模型评估次数完全相同**（20 候选 × 6 次预测），
  这是关键对照 #4 的一部分证据。
- `dynamic_greedy` 基线一次 40 步回放约 35 s（贪心逐行），整体全流程 < 3 min，可复算。

## D14 零挽回与零分母

- `immediate_stop` 必然零挽回：`items_per_recovered` = **NaN**（`V.safe_ratio`），
  并在 `c_cost_efficiency.csv` 的 `items_per_recovered_note` 注明"零挽回，不设人为分母"。
- 同理，任一组合若某亚组阳性为 0（如 G0），`recall` 为 NaN 而不是 0。

## D15 `hard_near_boundary` 的 25% 分位阈值承自 t4（D2）

- `flip_distance ≤ 4.0`（整数并列导致实际覆盖 29.6%，142/232 池内阳性）。本实验**沿用**该定义，
  未另设阈值；它只用于（a）训练期加权、（b）分层报告，不进入推理。

## D16 未做的事（明确留白，不假装做了）

- 未做 "2–3 步规划" 的复核（属 02D）。
- 未做受测者级（`record_id`）隔离——数据只能按 `pattern_hash` 隔离（同一份答卷的多条记录不是独立受测者，
  已按 `pattern_hash` 聚类做 CI）。
- 未做跨种子重复（`SPLIT_SEED` 固定为 20261021）；分割敏感性不在 2.9 要求内。
