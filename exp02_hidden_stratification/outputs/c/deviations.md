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

---

## D-RC r-audit 对抗复核后的更正（关键对照 #6 的表述与判定）

**触发**：`outputs/x_c/AUDIT_C.md` 用自己重写的 arm 实现从 `_traces/c_pool` 快照重跑，
与我轨迹 `max|Δp| = 0.00e+00`，指出我把"打平的那一对"说错了。

### 更正 1（事实错误，已改）：策略名与数字错位

- **错**：t6 汇报与 SUMMARY 原文写"`selective_review` 与 `severity_gated_review`
  在 L=1/3/5 挽回人数**逐位相等**（64/97/122）"。
- **对**：64/97/122 属于 **`risk_aware_review`（全员、深度 L）** 与 **`severity_gated_review`（高分半区、深度 L）**；
  `selective_review` 是 **64 / 96 / 118**（L=3 少 1、L=5 少 4），L=10 三者依次 150 / 143 / 144。
- 已改：`SUMMARY.md` §0、§5 ⑥、§9；`c_confound_controls.csv` 增加 `verdict` 列，并由
  `c_18_c6_fair.py` 的公平版数字镜像成 `C6b_fair_pair` 行；本条记入本文件。

### 更正 2（判定问题，已补公平比较）：`risk_aware` vs `severity_gated` 的差额来自题量，不是信号

- 这一对是"**全员（1416/1323 人）** vs **子集（639/319 人）**"，题量分别差 **2.2 倍 / 4.1 倍**，
  因此它**不能**用来主张"风险信号有独立增量"。
- 新增 `scripts/c_18_c6_fair.py` → `c_confound_c6_pairs.csv`：`q` 门槛在**每个基线自己的 calib 池**上取
  中位数（覆盖 50%，不看召回），严重度门槛取**同样人数**，同深度、同选题机制：
  - fixed：q 阀 64/96/118/144 vs 严重度阀 64/97/122/143 → Δ = **0 / −1 / −4 / +1**，p = 1.0 / 1.0 / .125 / 1.0
  - dynamic：q 阀 13/56/63/101 vs 严重度阀 13/56/64/106 → Δ = **0 / 0 / −1 / −5**，p = 1.0 / 1.0 / 1.0 / .18
  → **两基线 8 个格子无一显著**。dynamic 表面上的差（58 vs 45、69 vs 52、113 vs 87）来自
  （a）4.1 倍题量、（b）门槛按 fixed 的 calib 标定导致只覆盖 24% 人群，**不是信号**。
- 因此**不采纳**"在 dynamic 基线上风险感知有独立增量"这一说法；正确表述是
  "**同人数、同深度、同选题机制下，两基线的风险信号与严重度信号都不可区分**"。
- r-audit 的机制观察（被挽回者落在"已答均分下半区"的人数为 **0/0/0**，fixed）我已独立复现：
  池内阳性本就 94%（218/232）在高分区，因此"只看均分"能复现是**人群重叠**，不是机制等价——已写进 §5 ⑥b。

### 影响范围

- 数值：**未改任何数值**；只改表述、判定，并新增公平版对照表 `c_confound_c6_pairs.csv`。
- 结论方向：核心负面结论（"定向复核相对普通复核证据不足"）**不变**；其中"风险信号没有独立增量"
  从"fixed 未排除"升级为"**公平比较下两基线都不可区分**"（更强、也更保守）。
- 受影响文件：`SUMMARY.md`、`c_confound_controls.csv`（新增 `verdict` 列 + `C6b_fair_pair` 8 行）、
  `c_confound_c6_pairs.csv`（新增）、本文件；`outputs/c_robust/SUMMARY.md` 同步修正措辞（见其 §A3 的 D-RC2 注）。

### D-RC 补记（env / r-audit 的第二轮复核意见，2026-11-24 晚）

1. **单位声明**：env 逐行验出 `c_confound_c6_pairs.csv` 的 `point/lo/hi` 是**每 1000 人**尺度，
   而 `delta_recovered` 是**人数**，同一行并列易被误当同量纲。已加 `point_unit="per_1000"`、
   `point_counts`（=人数）、`denominator_pool_n`（fixed 1416 / dynamic 1323）、`point_denominator_note`，
   并在 `note` 写清"两基线分母不同，不可跨基线直接比"。
2. **门槛覆盖率与两个分母**（r-audit）：`q` 门槛在 calib 池按 50% 分位标定，落到 val 后实际只覆盖
   **45.1%（fixed 639/1416）/ 44.1%（dynamic 584/1323）**；而 ⑥b 的"高分半区"按已答均分中位数切是
   **834 人（58.9%）/阳性 218**（并列多，不是 50%）。门控内阳性是 **198/232**（不是 218）——
   两个口径都保留在表里（`coverage_val_q`、`gate_positives_q`、`median_split_n`、`median_split_positives`），
   `SUMMARY.md` §5 已加 "两个口径必须写清" 的注。
   Env/r-audit 记 197 vs 我的 198，差 1 例来自门槛处 **15 人并列**的取舍（我用 `q ≥ gate`，其 top-639 在
   并列处少取一个阳性）；两者都"639 人"，不影响任何结论。
3. **L 标签：转述环节的错位，不存在于任何一方的产物**。r-audit 的三处产物
   （`audit_c_gate_structure.csv`、`audit_c_contrasts.csv`、AUDIT_C §0/§4.1）均为
   L=3↔58/45、L=5↔69/52、L=10↔113/87；我的 `SUMMARY.md` / `c_robust/SUMMARY.md` 也按同序书写。
   错位只出现在 captain 转述给我的那一版里，我误当成 r-audit 的原话并据此回复，已向它更正。
   **教训**：转述来的数字不得直接当复核依据，必须回到对方产物原文核对。
4. **额外一处协议偏离（登记，不改）**：`selective_review` 的 `q` 门槛只在**主基线（fixed）的 calib 池**
   标定一次就套到 dynamic 池（`c_01_pool.py`），导致 dynamic 侧覆盖率仅 **24.1%**。这是 t6 的设计选择，
   公平版（每基线各自标定）已在 `c_confound_c6_pairs.csv` 补齐。
   旧 24.1% 覆盖下的方向佐证（r-audit 独立复算，**引用请只引 L=10**）：L=1 13 vs 10（p=0.250）、
   L=3 39 vs 45（p=0.146）、L=5 44 vs 52（p=0.0963）、**L=10 70 vs 87（b/c=6/23，p=0.00232，
   方向为 severity 更好）**；该格是非协议覆盖，只作方向一致性的旁证，不进主结论。

### D-RC 补记（三）：并列与复算精度（r-audit 追查到底的根因，登记备查）

1. **"门控内阳性 198 vs 197" 的根因是并列**，不是数据不一致：已答均分是离散值，45% 覆盖的边界值
   全是 **0.4000**——fixed 有 **261 人**在该值并列（需从块内取 66 人）、dynamic 有 **218 人**并列
   （恰好全用上 → 掩码唯一）。所以 "top-k by 均分" 在边界上不唯一，块内任意取会让阳性数落在
   197 或 198 上，**两者都是 639 人**，不影响任何结论。
2. **`q` 门槛同样有并列，且必须用 `np.quantile` 的全精度原值**：fixed `0.5123015642166138`、
   dynamic `0.3280378580093384`。若按 6 位小数硬编码（0.512302），会漏掉并列者 →
   639 **→624**、584 **→573**（即 `c_confound_c6_pairs.csv` 里 `n_reviewed_q_strict` 那一列的口径）。
   复算方请直接读该表的 `gate_value`（全精度）与 `ties_at_gate`（fixed 15 / dynamic 11）。
3. **并列是否动摇"8 格全不显著"？不动摇**：r-audit 用 20 次随机 tie-break 复算
   （`x_c/audit_c_verify_ties.csv`）——fixed 的 Δ 被限制在 **−3~+4 人**、dynamic 的严重度掩码完全确定
   （边界并列块 218 人恰好全用上），两基线的显著性判断不变。该指针也写进了
   `c_confound_c6_pairs.csv` 的 `note`。

### D-RC 补记（四）：C6 的**适用范围**（"筛人"≠"选题"），结论范围不得大于证据范围

r-audit 最后一轮指出：我在 §0/§9 写"风险感知无独立增量"时把范围扩大到了全部用途。
C6 公平版比的是两种**筛人信号**（q 阀 vs 已答均分阀），它**只能**否掉"门控用途"的增量。
风险探针在本实验还有第二个用途——**选题**（`pick_by_value(mode="risk")`），其对照是
`standard_greedy_review`（基础探针 + 期望 |p−0.5| 下降）；新增 `scripts/c_19_item_signal.py`
→ `c_item_signal_pairs.csv`（8 行），并镜像为 `c_confound_controls.csv` 的 `C6c_item_signal` 行：

| 基线 | L | risk | standard | Δ（人） | p（McNemar） | 同格静态题序 | p vs 静态 |
|---|---|---|---|---|---|---|---|
| fixed | 1 | 64 | 62 | +2 | 0.909 | 67 | 0.82 |
| fixed | 3 | 97 | 86 | +11 | 0.272 | 108 | 0.30 |
| fixed | 5 | 122 | 100 | **+22** | **0.0198** | 125 | 0.85 |
| fixed | 10 | 150 | 110 | **+40** | **1.5e−5** | 138 | 0.27 |
| dynamic | 1 | 14 | 26 | **−12** | **0.0227** | 40 | 1.3e−5 |
| dynamic | 3 | 58 | 43 | +15 | 0.058 | 73 | 0.082 |
| dynamic | 5 | 69 | 52 | **+17** | **0.043** | 84 | 0.105 |
| dynamic | 10 | 113 | 76 | **+37** | **3.0e−6** | 99 | 0.14 |

**判定与限定**：
1. "风险建模没有价值"**不能覆盖选题用途**：选题用途的存活结论**以第 8 条的 FDR 校正为准**
   （fixed L=5/L=10 与 dynamic L=10 显著；**dynamic L=1 反向且同样显著**；dynamic L=3/L=5 不显著）。
   （本条第 1 版曾写"L≥5 时显著（p≤0.043）"，该未校正表述已作废，仅留此处作修订痕迹。）
2. 也**不能**据此说"值得投"：同格与静态复核题序 `fixed_review` 比均不显著（p≥0.14），
   而静态题序不需要实时推理、成本更低。
3. **可归因性有限**：两臂同时换了"探针（困难加权 vs 基础）"与"目标函数（贝叶斯漏报代价 vs
   |p−0.5| 下降）"，差异**不可单独归因于困难群体加权**；若要归因，需再加一个
   "加权探针 + standard 目标"的臂（本实验未做）。
4. 准确表述（**FDR 校正后的定稿版**）：**"不必为门控用途投入；选题用途在部分预算上有增量、
   但不单调，且被更便宜的静态复核题序覆盖。"** 已同步到 `SUMMARY.md` §0、§5 (f)、§9 与
   `c_robust/SUMMARY.md` D-RC3 第 4 条。
5. **多重比较（env 建议）**：`c_item_signal_pairs.csv` 新增 `q_value_bh` / `q_bh_lt_0.05` /
   `p_value_family`（族 = 本表 8 格，`V.bh_fdr`）。**4/8 存活 q<0.05**：fixed L=5 (0.0453)、
   fixed L=10 (6e−5)、**dynamic L=1 负向 (0.0453)**、dynamic L=10 (2.4e−5)；`dynamic L=3/5`
   的 p=.058/.043 在 FDR 下不再显著（q=.0774/.0687）。→ 引用时必须写"dynamic 小预算下显著更差"
   这条负向也存活，**不能**把结果写成"预算越大越好"。
6. **交互检验（C6 是否条件于选题机制；r-audit 提出，我已独立复现）**：新增
   `scripts/c_20_gate_x_item.py` → `c_gate_x_item_pairs.csv`（16 行）。把两臂选题目标都换成
   standard 后，两类筛人阀仍不可区分：fixed 62/61、85/83、99/98、107/107（p=1.0/.63/1.0/1.0）；
   dynamic 26/26、42/41、51/51、75/74（p 全 1.0）→ **16 格最大 |Δ|=5 人、最小 p=0.125**。
   与 r-audit 的 `x_c/audit_c_gate_x_item_interaction.csv` 逐格一致，且与
   `c_item_signal_pairs.csv` 的 risk−standard 差（fixed L=10 +40、dynamic L=10 +37）自洽。
   → C6 的"未能排除"**不是**只在困难加权选题下成立，`c_confound_controls.csv` 的 C6/C6b/C6c
   verdict 无需再加限定。
7. **长表口径（env 建议）**：`c_confound_controls.csv` 新增 `source_table` 列，把每类对照指向
   权威源表（C6b→`c_confound_c6_pairs.csv`、C6c→`c_item_signal_pairs.csv`、
   C5→`c_matched_operating_points.csv`、C2→`c_threshold_sensitivity.csv` 等），
   长表只保留 note，正式引用以 pair 表为准。`SUMMARY.md` §1 末尾也加了一句方法学说明
   （"每行 verdict 可顺 source_table 回到原表，正文只从表里抄数"）。
8. **FDR 措辞更正（r-audit 自我更正，AUDIT_C §13.7.1）**：其原先推荐的"L≥5 时显著（p≤0.043）"
   在 BH 校正下**不成立**（dynamic L=3/L=5 的 q=.077/.069 不显著）。已按改正版改写
   `SUMMARY.md` §0、§5(f)、§9 与 `c_robust/SUMMARY.md` D-RC3：只有 fixed L=5 (q=.045)、
   fixed L=10 (q=5.9e−5)、dynamic L=10 (q=2.4e−5) 与**方向相反的 dynamic L=1 (q=.045)** 存活；
   并明确"不能写 L≥5 都显著"、"不能写深预算单调更好"。
9. **BH 数值显示差异（已澄清，不是实现差异）**：r-audit 表内记 fixed L=10 ≈0.0001、dynamic L=10 ≈0，
   是**4 位小数显示**把 `5.862e−5` 显示成 0.0001、`2.413e−5` 显示成 0.0000；
   与其实现相同，均为 `exp01.stats.bh_fdr`（标准 BH step-up + 单调化）。
   本报告统一用全精度 5.9e−5 / 2.4e−5（= `c_item_signal_pairs.csv` 的 `q_value_bh` 列）。
   该条原先被我误述为"rank=1 的实现差异"，已按 r-audit 澄清更正。

---

## D-RC 补记（五）：RQ3 的"普通复核"臂缺失（r-audit F3 最后一块）

**缺口**：规范 2.9 的臂表把 `random_review`（随机追加未答题）定义为"普通复核"，而我此前的 RQ3 判据
只拿 `continue_original`（原策略继续）与 `fixed_review`（统一复核题序）当对照，**从未直接比过
`risk_aware` vs `random_review`**。这是"证据范围 < 结论范围"的又一处，定稿前必须补齐。

**补齐**：新增 `scripts/c_22_random_control.py` → `c_vs_random_pairs.csv`（24 行 = 2 基线 × 4 预算 × 3 对照臂；
同人数/同深度/同总题量/同阈值，只差"问哪一题"；用 `_traces/c_arms` 的 `p_final` 直接算 McNemar + 聚类 CI）：

| 基线 | L | risk_aware vs random（人） | 每千人 | p | fixed_review vs random（人，p） | continue vs random（人，p） |
|---|---|---|---|---|---|---|
| fixed | 1 | 64 vs 32（+32） | +22.6 | 5.8e−5 | +35（5.1e−5） | +25（5.2e−3） |
| fixed | 3 | 97 vs 61（+36） | +25.4 | 1.1e−4 | +47（7.7e−6） | +8（0.46） |
| fixed | 5 | 122 vs 83（+39） | +27.5 | 2.8e−5 | +42（1.4e−4） | +7（0.56） |
| fixed | 10 | 150 vs 111（+39） | +27.5 | 9.8e−6 | +27（1.2e−2） | +29（3.1e−3） |
| dynamic | 1 | 14 vs 14（0） | 0 | 1.0 | +26（1.3e−5） | +13（2.9e−2） |
| dynamic | 3 | 58 vs 33（+25） | +18.9 | 1.0e−3 | +40（1.6e−7） | +3（0.76） |
| dynamic | 5 | 69 vs 46（+23） | +17.4 | 2.7e−3 | +38（8.1e−6） | +11（0.14） |
| dynamic | 10 | 113 vs 66（+47） | +35.5 | 1.4e−8 | +33（2.6e−4） | +11（0.22） |

**结论（RQ3 拆成四句，不再给一个总的"是/否"）**：
1. vs **`random_review`（规范 2.9 的"普通复核"）**：**证据支持**——fixed 四档、dynamic L≥3 全部显著
   （+17.4~+27.5/1000，p≤2.7e−3），仅 dynamic L=1 打平（0 人）。
2. vs **`continue_original`**：**证据不足**（L=3/5 显著、L=10 不显著；同特异度下 L=10 反转）。
3. vs **`fixed_review`**：**证据不支持**（p=0.30/0.85；dynamic L=10 +14 也不显著 p=0.14）。
4. vs **`severity_gated_review`（同人数同深度）**：**不可区分**（公平版 8 格全不显著）。
**关键限定**：`fixed_review` 甚至 `continue_original`（L=10）也显著优于随机 → **随机是最弱的对照**，
"定向优于随机"**不能**升级为"定向值得投入"。`SUMMARY.md` §5(g) 与 §9 已按此改写。
更精确：`fixed_review` 对随机的优势在 **L=1/3/5 上比 `risk_aware` 更大**（+35/+47/+42 vs +32/+36/+39），
L=10 时 `risk_aware` 更大（+39 vs +27）——所以该对照主要反映"**有序复核优于乱序复核**"，
定向能力本身的判据只能看 vs `fixed_review`（不显著）。

---

## D-RC 补记（六）：一处时间线澄清（我在消息里说错，产物文本无需改）

我曾在给 captain / r-audit 的消息里写"四处旧说法在收到转述前已改完、对方快照旧了"——**这不准确**：
r-audit 是**直接读文件**（约 20:50）发现旧句的，而 `c/SUMMARY.md` 的修正 mtime 是 **20:51:59**（在其后）；
captain 的转述同样来自当时的真实文件状态。四处现已全部改对，但"读的是旧快照"这个说法不成立，
已向 r-audit 口头更正。**本条只影响过程记录，不影响任何数字与判定**；也提醒：本目录其他"逐项核对"
（均为直接读文件 / 直接重跑 `_traces`）不应因此被连带质疑。
