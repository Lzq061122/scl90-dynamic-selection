# EXP-01 实验规范（预注册，成员必读）

> 本文件在分析开始前写定。任何偏离都必须记录在 `outputs/<子实验>/deviations.md`，
> 并说明原因；不允许事后改写判定门槛来迎合结果。

## 0. 数据与保护

| 项 | 值 |
|---|---|
| 数据文件 | `个人研究/scl90/phase1_audit/outputs/analysis_ready.csv`（只读） |
| SHA256 | `0889d014bc969eb8030ff4c30fa3088c304d402c7e8426a20db9f89929ea1f0c` |
| 行数 | 14,371；90 题列 `S1..S90`，0–4 编码 |
| 标签 | 冻结 R0：C1 `total>=70` ∨ C2 `pst>43` ∨ C3 `max_factor_mean>=1` |
| 划分 | 按答卷模式分组 70/15/15，主种子 20261021（`p3c.data.frozen_split`） |
| 记录 ID | `record_id` 为 CSV 行号；`pattern_hash` 为 90 题答案 BLAKE2b |

**历史使用声明**：测试集（2,155 条）在 Phase 1/2/2.1/2.2/3 中已被多次用于报告，
**不构成外部验证**。本轮把测试集当作"另一次内部复现"，只在最终确认时读一次
（由 Lead 在汇总阶段执行一次 `seed=20261021` 的 test 复核），不得用它调方法。

`G1`、`G4` 观测为 0（规则可达、经验稀有）。任何"仅 C1""C1+C2 无 C3"的分析
只能作为**规则层讨论**，不得伪造样本或补样本。

## 1. 共享模块

```python
import sys; sys.path.insert(0, r"...\exp01_intrinsic\src")
from exp01 import config, data, stats, viz
ds = data.get_dataset()        # 字段见 exp01/data.py
sub = data.get_frame()         # 派生量表（不含 90 题答案）
```

- `ds.X` (n,90) int8；`ds.y`；`ds.group_name`；`ds.split`；`ds.total`；`ds.pst`；
  `ds.factor_means` (n,9)；`ds.max_factor_mean`；`ds.margins` (n,5) =
  `[m1_total, m2_pst, m3_factor, min_satisfied_margin, dist_to_boundary]`；
  `ds.pattern_hash`（聚类 bootstrap 用）。
- 统计工具：`stats.cluster_bootstrap_ci`、`stats.cliffs_delta`、`stats.auc_score`、
  `stats.mutual_info_discrete`、`stats.conditional_mi`、`stats.rank_agreement`、
  `stats.bh_fdr`、`stats.wilson_ci`。
- 绘图：`viz.setup_style()`；`viz.save(fig, "name.png", sub="c")`。

环境：Python 3.14（`python` 已在 PATH），pandas 3.0.6 / numpy 2.5.2 / scikit-learn 1.9.1 /
scipy 1.18.1 / matplotlib 3.11.2。运行前设置：
`$env:PYTHONPATH="src"; $env:PYTHONIOENCODING="utf-8"`。

## 2. 目录与写入边界（互不越界）

```
exp01_intrinsic/
  src/exp01/            共享模块（Lead 维护，成员只读）
  scripts/run_00_sanity.py
  scripts/a_*.py  outputs/a/  outputs/figures/a/     EXP-01A/01B
  scripts/c_*.py  outputs/c/  outputs/figures/c/     EXP-01C
  scripts/d_*.py  outputs/d/  outputs/figures/d/     EXP-01D
  scripts/e_*.py  outputs/e/  outputs/figures/e/     EXP-01E
```

- 只写自己子目录；不得改 `src/exp01/`、不得改历史目录（`phase2_*`、`phase3_*`、`outputs/`）。
- 每个脚本必须能从干净进程重跑并逐位复现（固定 seed，打印版本与参数）。
- 所有 CSV 用 UTF-8 + 表头；JSON 用 `ensure_ascii=False, indent=2`。

## 3. 证据标准（所有子实验通用）

1. **效应量优先**：报告效应量 + 95% CI，不只报 p 值。
2. **聚类 bootstrap**：按 `pattern_hash` 重抽样（重复模式会造成虚高精度）。
3. **稳定性**：关键结论至少在 ①聚类 bootstrap ②4 个划分种子（20261021–24）
   ③必要时重采样 三个层面上重复；不稳定就写"不稳定"。
4. **多重比较**：逐题扫描一律给 BH-FDR q 值。
5. **样本量门槛**（预声明）：`n>=300` 才做独立实验级推断；`80<=n<300` 只做描述与
   区间估计并标注"探索"；`n<80` 只报计数。
6. **禁止**把"规则直接定义的差异"当作发现：例如 C3 组必然有某因子均分≥1，
   这类结构性事实只能作为机制解释，不能当统计发现。
7. **阴性结果必须保留**：不支持假设的结果同样写进报告，不得只报显著项。

## 4. 子实验要求

### EXP-01A 判定结构与群体分布（`outputs/a/`）

- `a_group_distribution.csv`：G0..G7 计数、占全体、占阳性、Wilson 95% CI。
- `a_components_overlap.csv`：单项、两两、三项条件命中计数与占比；
  条件间依赖（φ 系数、条件概率 P(C2|C1) 等），并区分"经验蕴含"与"逻辑蕴含"。
- `a_group_descriptives.csv`：各群体 total / pst / max_factor_mean / 因子均分
  的均值、sd、分位数、偏度；附 95% CI（bootstrap）。
- `a_c3_factor_trigger.csv`：C3 触发群体（G3/G5/G6/G7）内部，被触发因子
  （argmax）的分布；同一记录有多个因子≥1 时的并列情况计数。
- `a_boundary_margins.csv`：各群体 `m1/m2/m3/min_satisfied_margin` 分布
  （分位数）与"距最近边界"分布；说明判定难度不能只用总分距离代表。
- `a_sample_adequacy.csv`：各群体 n、是否达到 300/80 门槛、对后续实验的影响。
- 图：`a_overlap.png`（8 组合命中条形图，标注经验/逻辑）、`a_group_sizes.png`
  （含 CI 的样本量条形图）、`a_margin_dist.png`（各群体 min_satisfied_margin 分布）。

### EXP-01B 作答特征（`outputs/a/` 或 `outputs/b/`，用 `b_` 前缀）

- `b_item_profile.csv`（长表）：group × item 的 mean、sd、非零率、高分率(≥3)、
  与 G0 的 Cliff's delta + CI（仅 n≥80 的群体）。
- `b_group_summary.csv`：集中度（Gini/HHI over 90 题）、稀疏度（非零率）、
  严重程度（total）、profile 熵。
- `b_severity_matched.csv`：把 total 分成若干层（如 5 分位或固定带宽），
  层内比较群体 profile（组内中心化后的形状差异：余弦相似度、欧氏距离、
  逐题 delta 的层内合并估计），并给"分层后差异缩小了多少"的量化。
- `b_structure_vs_severity.csv`：区分两类现象：
  (i) 形状差异（把每条记录向量按 total 归一化后比较 profile）；
  (ii) 程度差异（同一形状、不同水平）。
  用 `total` 与 `pst` 作为协变量做分层/回归，报告控制前后效应量变化。
- 图：`b_group_item_heatmap.png`（群体×题目平均分热力图，题目按因子分组）、
  `b_nonzero_rate_heatmap.png`、`b_severity_matched.png`。

### EXP-01C 题目识别价值异质性（`outputs/c/`）

- `c_item_auc_global.csv`：逐题对总体阳性的 AUC + 聚类 bootstrap CI + FDR。
- `c_item_auc_by_group.csv`：逐题对"该群体 vs G0"的 AUC + CI（G2/G3/G5/G6/G7）。
- `c_item_auc_pairwise.csv`：群体两两之间的逐题 AUC（区分模式而非区分阴阳性）。
- `c_item_mi_ig.csv`：逐题与 group 标签的互信息、信息增益（nats）、
  归一化后排序；与 AUC 的一致性。
- `c_rank_by_group.csv`：各群体 top-20 高价值题（含 AUC 与 CI）。
- `c_rank_agreement.csv`：群体两两 Spearman / Kendall / top-10 Jaccard 矩阵。
- `c_specialist_items.csv`：全局 AUC 排名靠后（如后 50%）但在某群体内 AUC 排名
  前 10 的题目，附差值、CI 与稳定性（4 种子 + bootstrap 复现次数）。
- `c_coverage.csv`：全局 top-K（K=5..30）覆盖各群体 top-10 的比例。
- `c_stability.csv`：4 个划分种子下各群体 top-10 的重合率；bootstrap 下排序稳定性。
- 图：`c_value_heatmap.png`（群体×题目 AUC 热力图）、`c_rank_shift.png`
  （G3/G5/G6/G7 的题目排名差异 vs 全局排名）、`c_specialist.png`。

### EXP-01D 条件依赖与互补（`outputs/d/`）

必须显式分三层证据，不得互相替代：

1. **统计关联**：`d_pair_mi.csv`（90×90 互信息矩阵 + 对角置 0）、
   `d_pair_mi_by_group.csv`（群体内 MI，仅 n≥300 群体）、
   `d_mi_diff.csv`（群体内 MI 与全局 MI 的差，带 bootstrap CI）。
2. **组合额外预测价值**：`d_pair_synergy.csv`：对候选对 (j,k)，
   `ΔAUC_joint = AUC(j,k 联合模型, 交叉拟合) - max(AUC_j, AUC(k))`，
   以及信息论协同 `I(j,k;y) - I(j;y) - I(k;y)`；候选池用单题 AUC top-20
   + 高 MI 前 20 条边（受控采样，不做 4005 对全穷举，除非成本允许）。
3. **序贯决策收益**：`d_sequential_gain.csv`：在给定第一题 j 的作答后，
   动态选择第二题 vs 固定最优第二题，比较 2 题预算下的 AUC；
   报告"按答案换题"相对"固定题序"的净增益（同预算、同验证集）。
   > 口径补记（EXP-01-R4，不改变任何预声明门槛）：实际执行时第一题固定为 **S46**、
   > 第二题候选池为 **top-20 AUC ∪ 第一题的 top-10 MI 伙伴**、目标为**总体阳性 AUC**；
   > 参照线（用 val 自己挑题）只能读作**候选池内事后选择上界**，不是理论界。
   > 本层结论只在该设定内成立，不得外推到 3 题及以上预算。
- `d_redundancy.csv`：高 MI 且价值排序高度一致的题目簇（阈值预先声明：
  MI ≥ 0.15 且 Spearman ≥ 0.9），给每簇代表题与冗余损失。
- `d_representative_cases.csv`：3–5 个代表案例（题号、MI、条件 AUC 变化、
  协同值、CI、4 种子复现情况），供报告引用。
- 图：`d_mi_heatmap.png`（按因子排序的 MI 矩阵）、`d_conditional_value_shift.png`
  （条件作答后题目价值排序变化）、`d_synergy_top.png`。

### EXP-01E 部分作答风险（`outputs/e/`）

- 掩码构造：已答题保留分数，未答题为 `NaN`；**0 分与未答必须严格可区分**
  （`probe.build_state` 断言：未答位置为 NaN，已答 0 分为 0.0）。
- 题量：5/10/15/20/30/40（+90 作参照）；题序：①每记录随机子集（多次重复）
  ②固定高价值序（train-only 单题 AUC 排序）③`p3c.orders.greedy_order`（train-only）。
  > 命名（EXP-01-R4）：③ 在产物/报告中记作 **`static_greedy`**（旧标签 `greedy`）。
  > 它是**训练阶段一次性生成的固定题序**，不是"按每位受测者已答信息实时选下一题"的动态选题；
  > 两者不得混称。
- 标签：train 上拟合，val 上评估；test 只在 Lead 汇总时一次性确认。
- `e_overall_performance.csv`：题量 × 题序 × 模型 → AUC、平衡准确率、Brier、
  logloss、校准斜率；附聚类 bootstrap CI。
- `e_group_performance.csv`：各群体 one-vs-rest AUC / 召回（按 group 标签的
  多分类模型），区分 G2/G3/G5/G6/G7。
- `e_group_vs_positive.csv`：控制总体阳性概率后能否区分潜在模式：
  在 P(阳性) 十分位内，比较"多分类 group 模型的 top-1 准确率"与
  "仅用 P(阳性) 的基线"，报告增量。
- `e_next_item_gain.csv`：给定状态与候选题，估计"继续问该题的预期收益"
  （如预期风险变化幅度 E_v|p(state,k=v)-p(state)|、预期 Brier 下降），
  按群体汇总，识别对不同风险状态最有效的题目。
- `e_leakage_checks.json`：断言与自检（未答=NaN、模型输入只含已答题、
  不使用 ys/total 等未来量、打乱未答题后预测不变）。
- 图：`e_budget_curve.png`（题量-性能曲线，多条题序/模型）、
  `e_group_curve.png`（各群体 AUC 随题量变化）、`e_next_item_gain.png`。

## 5. 交付格式

- 每个子实验写 `outputs/<子>/SUMMARY.md`（≤120 行）：关键数字表、图路径、
  支持/不支持假设的判断、已知局限。报告正文由 Lead 汇总，**不要**写整篇报告。
- 图表文件名固定为上文所列；每张图必须在 SUMMARY 里被引用。
- 任何"看起来很好"的结果，必须同时给出最可能的替代解释（泄漏 / 规则定义 /
  小样本 / 多重比较）与排除尝试。
