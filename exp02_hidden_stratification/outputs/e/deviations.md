# deviations — EXP-02E（统一性能前沿）

> 只记录与 `RESEARCH_SPEC_ROUND2.md`（2.11）/ 派单原文 / `OUTPUT_CONVENTIONS.md` 有出入的地方。
> 全部时间为本机 2026-11-24（UTC+8）。

## E1｜主要工作点先落盘，落盘发生在**任何 val 评价之前**（时间线可核）

| 时刻 | 事件 | 证据 |
|---|---|---|
| 20:29:29 | 写 `_workpoints_declared.json`（8 格 × 5 臂 = 40 工作点、两个停止族、完整网格、选择规则、δ） | 文件 mtime + `declared_at` |
| 20:29:29 | 写 `e_workpoints.csv` 的**声明骨架**（40 行，`status=declared`，评价列空） | 同上 |
| 20:32:29 | 首次在 calib 上选配置并冻结 `_workpoints_frozen.json`（39 不可行 / 1 选定） | `frozen_at` |
| 20:37:48 | 网格细化后再次冻结（见 E2） | `_workpoints_frozen_v1_before_info_scope.json` |
| 20:43 前后 | 补 `info_scope` 列后第三次冻结 | `_refreeze_check.txt` 证明配置**逐字节相同** |
| 20:47 之后 | 才第一次跑 val 评价（`e_03_val_evaluate.py`） | `_eval_meta.json` 的 `evaluated_at` |

- `_refreeze_check.txt`：两次冻结的 `workpoints` / `curve_cells` 完全相等
  （`workpoints sha256 = 0b20c042…cb52` 两次一致），即"重新冻结"没有改动任何被选配置。
- 保留 `_workpoints_declared_v1_before_refine.json` 作为细化前的原始声明（溯源用）。
- **val 只报告**：`e_03_val_evaluate.py` 不包含任何"在 val 上重选阈值/停止参数"的分支，
  `e_workpoints.csv` 的 `threshold_selected_in_sample` 列恒为 `False`。

## E2｜阈值网格细化（`revision_1`）：只用 calib，理由与影响

- **问题**：固定 0.02 步长的 τ 网格无法精确命中特异度约束。EXP-02D 的实测证据是：
  按 calib 选阈值后 val 实际特异度落在 **0.883–0.916**（偏离目标 0.90 达 ±1.7 pp）。
- **修正**：τ 网格 = 固定网格 ∪ {每臂每 K∈{5,…,90}、每个 spec 目标 s∈{0.85,…,0.99} 在
  **calib** 上用 `threshold_for_specificity` 得到的阈值}。每臂 48.8k–49.7k 个配置。
- **只用了 calib**：细化时 `val` 尚未被任何 E 脚本读取（见 E1 时间线）。
- **影响**：配置空间从 14,391 扩到约 49,700/臂；结论不变（仍是 39/40 不可行），
  但"同特异度"匹配从 ±1.7 pp 收紧到 ±0.3 pp。

## E3｜全量配置网格**不入库**（7.97 MB / 63,345 行 → 20 KB 摘要）

- `_calib_config_table.csv`（63,345 行、7.97 MB）已删除，**可由
  `python exp02_hidden_stratification/scripts/e_02_calib_select.py` 完整复现**
  （无随机性：探针 seed=`20261021`，掩码等级 = `probe.DEFAULT_MASK_LEVELS`，`n_draws=2`，
  轨迹缓存键含 split/行数/策略描述；calib = `train` 内按 pattern_hash 整组切出 30%，
  `CALIB_SEED=20261022`）。
- 入库的是 `_calib_config_digest.csv`（150 行），其**筛选规则完全机械**、无人工挑选：
  对每个 (臂, spec 目标 ∈ 0.85–0.99 每 0.01) 取两行 ——
  ① `tag=min_items_at_spec`：满足 `specificity ≥ spec 目标` 且非 `degenerate` 的配置中
  `mean_items` 最小者（排序键：mean_items, k_max, k_min）；
  ② `tag=max_recall_at_spec`：同一约束下 `recall` 最大者。
  即"每个 (臂, spec 目标) 的**可达上限**与**最省题量点**"，覆盖全部 5 臂 × 15 个 spec 目标
  （无可行配置的组合会缺行并在计数上体现）。
- `_workpoints_frozen.json` 里 `calib_config_table_sha256` 记的是 **digest** 的哈希
  （`d0093902…5943`），不是已删除的全量表；全量表不再有哈希留存，但其复现方式如上。

## E4｜`degenerate` 与"不可行"的两种情形分开记

- 规范/conventions 要求判不可行用 `degenerate`。本实验 39 个不可行工作点里，
  **没有一个是"只有全判阴才达标"**（那会是 `status=degenerate_only`），
  全部是 `status=infeasible_on_calib`：在 calib 上**任何**配置都达不到 (recall 目标, spec 约束)。
- 因此 `e_workpoints.csv` 里这些行写 `feasible=False, degenerate=False, infeasible_reason=infeasible_on_calib`，
  `verdict="不可行（calib 上不可达）"`。设 `degenerate=True` 会是**假陈述**（它们连"全判阴"都到不了目标）。
- 若未来出现 `degenerate_only`，脚本会把 `degenerate=True` 写入并给 `verdict="不可行（退化点）"`。

## E5｜Logit 探针的**召回上限**决定了绝大多数格子不可行（不是停止规则的问题）

- calib/val 上，**用完整 90 题**（K=90）时：spec≥0.90 下最大召回 **0.9450**（val）/ 0.9399（calib）；
  spec≥0.95 下最大召回 **0.8815**（val）。→ **97/98/99% 目标在本分类器上结构性不可达**，
  95%@0.95 也不可达。
- 唯一的例外是 `static_greedy` 在 **30–40 题**时：val 召回 0.9513/0.9545（实际特异度 0.9092/0.9001）。
  这**不是**由预注册工作点命中的（预注册命中的是 gated 配置，val 上 0.9492，差 0.08 pp 未达标，
  按规则标"未达标、不重选"），而是**前沿扫描**里的一条点（`e_frontier.csv`，机制同 E2 的 calib 选阈值）。
- 含义：**完整答卷不是最优工作点**（90 题 0.9450 < 40 题 0.9545）。这条要在报告里显式写。

## E6｜"最差亚组"只可能是 G3 与 G7 的比较

- val 阳性数：G3=439、G7=358、G6=75、G5=58、G2=15。按 `config.MIN_N_INFER=300`，只 G3/G7 达标。
- `e_frontier.csv` / `e_group_budget.csv` 里用 `n_groups_used` 与 `excluded_from_worst` 标明；
  图的 y 轴标题写"最差主要亚组召回（G3 vs G7）"。**不得**外推成"G3 比所有群体都差"。

## E7｜题量分布表的取舍

- `e_budget_dist.csv` 只收录：① `fixed_budget` 族在 K∈{20,40,90}、spec∈{0.90,0.95} 的退化分布（单点）；
  ② **被选中的 gated 工作点**的完整题量分布（逐题计数 + 占比 + `is_median`/`quantile_tag`）。
- 未收录 39 个不可行工作点（无配置可施加），也不用它们算任何分位数。
- "回退完整答卷比例"两处口径：
  - 固定题量族 K=90：`share_full90 = 1.0`（定义上人人答满 90 题）；
  - 被选 gated 工作点（`k_max=30`）：**6.96% 的人在 30 题上限仍未达置信而停在上限**，
    `share_full90 = 0`（该配置从不问满 90 题）。两个数在表里分列，不混用。

## E8｜新增 `e_compare.csv`（规范 2.11 的三类比较）

规范只列了 5 张表，但要求"同召回同特异度下的题量 / 同平均题量同特异度下的召回 / 同总体性能下
困难亚组漏报风险"三类比较。这三类被写进 `e_compare.csv`（`kind` 列区分），其余 5 张表列名未改。

## E9｜所用版本

- `evaluate.py` v1.1.1（`degenerate` 语义、`p_value_recommended`、`info_scope`、`gate_recall/gate_records`）；
  哈希记在 `_eval_meta.json`。未使用 `metrics_at_specificity(threshold=None)`、未使用 `worst_group_recall`。
- `d_planning.py` / `d_harness.py` 为 EXP-02D 交付的同一份模块（算法版本 `beam-value-ranked-v4`）。
