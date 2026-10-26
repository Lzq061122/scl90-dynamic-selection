# Phase 2.2 冻结实验协议

本文件在任何主实验代码运行之前写定。后续所有 `outputs/*.csv` 与报告数字必须由本协议规定的代码路径产生。
任何偏离都要在本文件追加「修订记录」，不得直接改实验参数。

## 0. 本轮要回答的问题

| 编号 | 问题 |
|---|---|
| Q1 | 消除泄漏后，阳性召回 95% 的固定短表需要多少题、多少个种子达标 |
| Q2 | 同一数据划分、同一模型、同一停止语义下，固定与动态谁更优 |
| Q3 | Phase 2.1 报出的 95% 召回约 28.33 题，由哪些因素各贡献多少 |
| Q4 | Phase 2 的「动态选题无优势」结论是否继续成立 |

## 1. 数据与标签（只读，不改）

- 数据：`E:/lzq的文件/大学/03_竞赛与项目/心理组/个人研究/scl90/phase1_audit/outputs/analysis_ready.csv`
- 形状 14,371 × 90，R0 阳性 6,302（43.85%）。
- 标签：`p2.labels.compute_label_versions(X)["R0"]`，即
  `(total>=70) | (pst>43) | (max_factor_mean>=1.0)`。
  与 Phase 2 / 2.1 完全一致，本轮不换标签、不做敏感性分析。

## 2. 数据划分（每个种子独立）

- 分组键 `pattern_hash`（`scl90ml.data.pattern_hash`），10 字符以上哈希，同组同标签。
- `scl90ml.splits.stratified_group_split(y, groups, seed)`，比例 70/15/15。
- 每个种子 **只切一次**，同一 `(seed)` 下 B1/B2/G/F/D/D0 全部共用同一 `train/val/test`。
- 训练集只用于：拟合 LR、拟合 `PartialResponseModel`、构建 `AssociationTables`、生成题序、L1 的 C 选择、greedy 的 inner split。
- 验证集只用于：**选 K、选阈值、选停止规则**。
- 测试集只评估一次，不参与任何选择。

## 3. 题序（全部 train-only）

| 名称 | 生成方式 | 使用 val 选参 |
|---|---|---|
| `auc` | `rank_items_by_auc(X_tr, y_tr)`，按 `max(auc, 1-auc)` 降序 | 否 |
| `l1` | L1 逻辑回归在 train 内 5 折分组 CV 选 C（Cs=0.05/0.1/0.3/1.0，按平衡准确率），全 train 重拟合，按 `|coef|` 降序，零系数用 AUC 名次兜底 | 否 |
| `greedy` | train 内按 `pattern_hash` 分层 80/20 分组划分（inner-train/inner-val），前向贪心，每步选使 inner-val 平衡准确率最高的题，共 40 题 | 否 |

题序一经生成，同种子内固定，不再用 val 调整。

## 4. 方法定义

记 `n` 为题数，`thr` 为概率阈值，`PS[i,t]` 为「前 t 题作答后的阳性概率」轨迹。

| 方法 | 题序 | 概率来源 | 停止方式 | 判阳性 |
|---|---|---|---|---|
| **B1** | auc | 固定 LR（train 拟合，前 K 题） | 固定 K | `p>=thr` |
| **B2** | l1 | 固定 LR（train 拟合，前 K 题） | 固定 K | `p>=thr` |
| **G** | greedy | 固定 LR（train 拟合，前 K 题） | 固定 K | `p>=thr` |
| **F_auc / F_l1 / F_greedy** | 对应题序 | `PartialResponseModel` 遮蔽轨迹 `FS[:, K]` | S0（预算 K，无早停） | `FS[:,K]>=thr` |
| **D0** | 动态选题 | `PartialResponseModel` 遮蔽轨迹 `PS[:, K]` | S0（预算 K，无早停） | `PS[:,K]>=thr` |
| **D** | 动态选题 | `PartialResponseModel` 遮蔽轨迹 `PS[:, t_stop]` | S3 双向早停（`p>=hi` 判阳、`p<=lo` 判阴），预算上限 `max_items` | `p>=thr` |

- B1/B2/G 是论文意义上的「固定短表」基线：一次性确定 K 题，量表式作答。
- F 把同一个 `PartialResponseModel` 换成固定题序，用于把「模型差异」和「选题/停止机制差异」拆开。
- D0 把动态选题换成固定 K 题，用于把「选题增益」和「停止增益」拆开。
- D 的停止规则直接复用 `p21.stop_semantics.apply_stop` 与 `p21.policy_eval.sweep_policy`，不新写停止语义。

## 5. 选参与评估

### 5.1 网格

- `K_GRID = (5,6,8,10,12,15,20,25,30,35,40)`
- `THR_GRID = (0.30,0.35,...,0.70)`（9 个，与 Phase 2.1 一致）
- `BUDGET_GRID = (5,6,8,10,12,15,20,30,40)`
- `HI_GRID = (0.50,...,0.98)`（11 个）、`LO_GRID = (0.02,...,0.50)`（12 个），取自 `p21.config`
- 目标召回 `TARGETS = (0.90, 0.95)`；命中率下限 `SPEC_FLOOR = 0.80`
- `MAX_STEPS = 40`

### 5.2 选择准则（val 上）

在 val 上枚举 `(K, thr)`（B/F/D0）或 `(budget, hi, lo, thr)`（D），保留
`recall >= target` 且 `specificity >= 0.80` 的配置，按
`(cost_mean, -recall, -specificity)` 升序取第一条。等价于「达标前提下最省题」。
若 val 上无可行配置，该 (seed, method, target) 记为 `val_infeasible`，不进入 test 评估，也不参与均值。

### 5.3 测试集评估

- 选中的配置冻结后在 test 上算一次：`recall / specificity / balanced_accuracy / tp / fp / tn / fn / cost_mean / cost_median / cost_p90`。
- `cost` 对 B/F/D0 恒为 K；对 D 为实际停止题数（触发早停则更少）。
- 同时记录是否 `recall>=target`、是否 `spec>=0.80`。

### 5.4 聚合

- 每个 `(method, target)` 报告：可行种子数 / 10、达标种子数 / 10、题数均值±SD、题数中位数、最小/最大值、test recall 与 spec 均值、漏诊 FN 总数。
- 不可行种子不计入题数均值，但在「可行种子数」中体现。

## 6. 统计

- 主对比：`D - F_greedy`、`D - B1`、`D0 - B1`、`F_greedy - B1`、`G - B1`、`B2 - B1`。
- 配对单位是种子（同种子同划分），差值取 test 上的题数差与召回差。
- 区间：配对 bootstrap，10,000 次，按种子重采样，95% 百分位区间。
- 同时给出符号检验（题数差 `<0` 的种子数 / 非零种子数）。
- 不做多重比较校正，报告里明示这一点。

## 7. 消融（Q3：28.33 的成因）

固定 target=0.95，只改一个因素：

| 代号 | 题序 | 最终拟合数据 | 选参方式 |
|---|---|---|---|
| A0 | 跨种子复用 `ext_cache_20261021_R0.order_auc`（旧实现） | outer val | val 内 5 折 OOF |
| A1 | 同 A0 | outer train | val 内 5 折 OOF |
| A2 | 本种子 train AUC | outer val | val 内 5 折 OOF |
| A3 | 本种子 train AUC | outer train | val 内 5 折 OOF |
| A4 | 本种子 train AUC | outer train | 直接 val（=B1） |
| A5 | 本种子 train L1 序 | outer train | 直接 val（=B2） |
| A6 | 本种子 train greedy 序 | outer train | 直接 val（=G） |

因素归因：
- `A0 - A1`：拟合数据（val → train）
- `A0 - A2`：题序（跨种子 → 独立）
- `A1 - A3`：题序（在 train 拟合下）
- `A3 - A4`：选参方式（OOF → 直接 val）
- `A4 - A5` / `A4 - A6`：题序算法

A0 必须与 Phase 2.1 的 `outputs/p4_fair_fixed.csv` 在相同种子与 target 上一致（容差 1e-6），否则说明复刻失败，不得继续归因。

## 8. 与旧协议的差异（供审计）

1. 旧协议同一种子 10 次复用种子 20261021 的 `order_auc`；本轮每种子独立 train AUC 序。
2. 旧协议最终 LR 只用 val（约 2,156 份）拟合；本轮只用 train（约 10,060 份）拟合。
3. 旧协议 L1 序与 greedy 序在 outer val 上生成；本轮在 train / train-inner 上生成。
4. 旧协议 K/thr 用 val 内 OOF 选择、最终模型又用整份 val 拟合；本轮选参用 val、拟合用 train，物理隔离。
5. 旧协议 Phase 2 动态预算上限 20 题；本轮 40 题，否则 95% 目标下 D 全部不可行，比较无法进行。

## 9. 复现顺序

```bash
python phase2_2_fair_baseline/scripts/build_trajectories.py --seeds all --steps 40
python phase2_2_fair_baseline/scripts/run_fair.py
python phase2_2_fair_baseline/scripts/run_ablation.py
python phase2_2_fair_baseline/scripts/run_stats.py
python -m pytest phase2_2_fair_baseline/tests -q
```

轨迹缓存写入 `phase2_2_fair_baseline/outputs/_cache/`，已被 `.gitignore` 排除，不进仓库。
提交物只含：源码、测试、`outputs/*.csv`、`outputs/*.json`、三份 Markdown。

## 10. 不做的事

- 不改 `phase2_cost_sensitive/`、`phase2_1_stop_audit/`、`src/scl90ml/` 的任何文件。
- 不重新训练 Phase 2 模型，不复用其 val 污染过的 FS 轨迹。
- 不做多种子外推、不引入新标签、不做外部样本、不做超参搜索扩大化。
- 不在 test 上做任何二次选择。
