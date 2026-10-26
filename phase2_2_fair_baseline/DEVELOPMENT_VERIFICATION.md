# Phase 2.2 开发与验证记录

本文件记录 Phase 2.2 的工程实现、测试与数据一致性校验。研究结论见 `PHASE2_2_RESEARCH_REPORT.md`。

## 1. 环境

| 项 | 值 |
| --- | --- |
| Python | 3.14.7 |
| numpy / pandas / scikit-learn | 2.5.2 / 3.0.6 / 1.9.1 |
| 数据 | `个人研究/scl90/phase1_audit/outputs/analysis_ready.csv`（14,371 × 90） |
| 阳性率（R0） | 43.85%（6,302 / 14,371） |
| 逻辑核 | 24 |
| 分支 | `research/phase2-2-fair-baseline-audit`（基于 `research/phase2-1-stop-policy-audit` @ `1a435e5`） |

Phase 1 / Phase 2 / Phase 2.1 的产物全部只读复用，未修改任何既有文件。

## 2. 代码结构

```
phase2_2_fair_baseline/
├── EXPERIMENT_SPEC.md      冻结的实验协议（写码前定稿）
├── PROTOCOL_AUDIT.md       对 Phase 2.1 固定短表流程的缺陷审计
├── src/p22/
│   ├── config.py           路径、种子、网格、方法清单
│   ├── protocol.py         外层划分（70/15/15，按 pattern_hash 分组）
│   ├── orders.py           三种 train-only 题序：AUC / L1 / Greedy
│   ├── evaluate.py         固定表与轨迹两条评估路径 + 约束式选参
│   └── trajectories.py     PartialResponseModel + 动态选择器 + 概率轨迹落盘
├── scripts/
│   ├── build_trajectories.py  并行生成 10 种子 × 40 步轨迹（可复用缓存）
│   ├── run_fair.py            主对照：8 种方法 × 2 个召回目标 × 10 种子
│   ├── run_ablation.py        P3 消融：8 个变体隔离各污染因素
│   └── run_stats.py           汇总、配对差、bootstrap 置信区间
└── tests/
    ├── test_protocol.py       5 个用例（划分、题序、拟合、选参）
    └── test_trajectories.py   3 个用例（F/D 等价性、确定性）
```

## 3. 测试

命令：

```bash
python -m pytest phase2_2_fair_baseline/tests -q
```

结果：**8 passed in 18.93s**。

| 用例 | 断言内容 | 防的是什么错误 |
| --- | --- | --- |
| `test_outer_split_is_deterministic_and_grouped` | 同种子划分逐元素一致；同一 `pattern_hash` 不跨 train/val/test | 划分泄漏 |
| `test_orders_do_not_depend_on_val_or_test` | 扰动 val/test 的标签与特征后，三种题序完全不变 | 题序被 val 污染（缺陷 3、4） |
| `test_final_fixed_fit_ignores_val_labels` | 翻转 val 标签后，test 预测逐元素不变 | 最终模型用 val 拟合（缺陷 1） |
| `test_select_constrained_picks_cheapest_feasible` | 约束式选择严格按 `(cost_mean, -recall, -specificity)` 字典序 | 选参口径漂移 |
| `test_f_and_d_share_threshold_grid` | F 与 D 使用同一 `THR_GRID`、同一 `apply_stop` | 阈值网格不对称 |
| `test_fixed_budget_equals_s0_on_same_trajectory` | F 的固定 K 等于 `StopRule("S0", max_items=K)` 的预算分支 | F/D 停止语义不对称 |
| `test_s3_with_no_positive_threshold_matches_s0` | `hi=2.0, lo=-1.0` 时 S3 与 S0 逐元素一致 | 早停实现对 F 隐含优待 |
| `test_fixed_trajectory_is_deterministic` | 同一输入两次生成轨迹完全相同 | 轨迹含随机性导致不可复现 |

## 4. 数据一致性校验

`run_fair.py` 在加载每个种子的缓存后，会重新执行一次 `outer_split` 并逐元素比对缓存里的 `va_index` / `te_index`；不一致直接中断，避免用错划分跑出无法解释的数字。

轨迹文件形状校验：

- `PS_va` / `PS_te`：`(n, 41)`，列为"答完 k 题后的阳性概率"，k=0..40。
- `FS_{auc,l1,greedy}_{va,te}`：`(n, 41)`，同一引擎、同一 max_steps。

## 5. 复刻校验（A0 vs Phase 2.1）

A0 变体刻意复刻 `phase2_1_stop_audit/scripts/run_p4_fair_fixed.py` 的全部口径：跨种子复用 `order_auc`、最终模型在 val 上拟合、K/thr 由 val 内 5 折 OOF 选择、`LEGACY_K_GRID=(5,8,10,15,20,30,40)`、`_folds` 的 `rng.shuffle(np.unique(groups))` + `i % k` 分组方式。

脚本输出 A0 与 `phase2_1_stop_audit/outputs/p4_fair_fixed.csv` 在 `k / thr / test_recall / test_specificity` 上的最大绝对差。若差异不为 0，说明复刻口径仍有偏差，A0 不能作为"旧协议"的基准。

> 结果见第 7 节。

## 6. 运行命令

```bash
# 1) 轨迹（10 种子并行，8–10 workers）
python phase2_2_fair_baseline/scripts/build_trajectories.py --seeds all --steps 40 --workers 10

# 2) 主对照
python phase2_2_fair_baseline/scripts/run_fair.py

# 3) P3 消融
python phase2_2_fair_baseline/scripts/run_ablation.py

# 4) 统计汇总
python phase2_2_fair_baseline/scripts/run_stats.py
```

轨迹缓存写在 `outputs/_cache/`，已被 `.gitignore` 排除；提交的只有聚合后的 CSV 与 JSON。

## 7. 运行记录

### 7.1 轨迹构建

命令：`build_trajectories.py --seeds all --steps 40 --workers 10`

| 项 | 值 |
| --- | --- |
| 种子数 | 10（20261021, 1–9） |
| 并行度 | 10 进程，`OMP_NUM_THREADS=1` 等已置 1 |
| 单种子耗时 | 549.9 s – 594.8 s |
| 其中题序（AUC/L1/Greedy） | 18.7 s – 19.8 s |
| 其中轨迹（PS/FS × val/test） | 530.4 s – 574.9 s |
| 产物 | `outputs/_cache/seed_<seed>.npz` × 10 |
| 划分 | 每种子 n_tr=10,060 / n_va=2,156 / n_te=2,155 |

### 7.2 主对照

`run_fair.py` → `outputs/fair_runs.csv`，160 行（10 种子 × 2 目标 × 8 方法）。每行都含 `status`，`val_infeasible` 表示 val 上找不到满足 `recall ≥ target` 且 `spec ≥ 0.80` 的方案，`test_below_target` 表示 val 上选到了但 test 没达标。

### 7.3 消融与 A0 复刻校验

`run_ablation.py` → `outputs/p3_ablation.csv`，160 行（10 种子 × 2 目标 × 8 变体）。

A0 与 `phase2_1_stop_audit/outputs/p4_fair_fixed.csv` 在 `k / thr / test_recall / test_specificity` 四列上的**最大绝对差为 0**，逐行完全相同（含 4 个 `val_infeasible` 种子）。A0 的 95% 题数均值 28.333，与旧报告数字一致。

### 7.4 统计汇总

`run_stats.py` → `outputs/fair_summary.csv`、`fair_paired.csv`、`fair_key_numbers.json`。配对差用同一 `(seed, target, method)` 对齐，bootstrap 10,000 次取 95% 区间。

### 7.5 补充对照

`run_supp_early_stop.py` → `outputs/supp_fixed_early_stop.csv`，60 行（10 种子 × 2 目标 × 3 种固定题序）。该脚本复用同一批 `FS_*` 轨迹与同一 `S3` 停止语义，只把停止规则从 S0 换成 S3，用于补齐主协议里 F 与 D 的停止语义不对称。

### 7.6 缓存与提交边界

`outputs/_cache/*.npz` 与 `outputs/*.npz` 已在 `.gitignore` 中排除。这些文件含逐样本概率轨迹，属于不可提交的中间产物；提交的是 `fair_runs.csv`、`p3_ablation.csv`、`supp_fixed_early_stop.csv`、`fair_summary.csv`、`fair_paired.csv`、`fair_key_numbers.json` 这些聚合结果。
