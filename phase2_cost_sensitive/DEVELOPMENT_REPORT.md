# Phase 2 工程报告

> 记录 Phase 2 的代码组织、接口契约、实现决策、测试与已知问题。
> 研究结论与实验数字见 `PHASE2_RESEARCH_REPORT.md`。

---

## 1. 交付范围

| 类型 | 内容 |
| --- | --- |
| 新算法 | 部分答卷条件模型 + 期望信息增益选题 + 双阈值停止（含最小题量下限） |
| 强基线 | 贪心前向固定短表、L1/AUC 排序固定短表、Phase 1 风格决策树、确定性上下界早停 |
| 实验 | 成本—性能曲线、四组消融、10 种子稳健性、3 种标签口径、40 题预算、停止题量下限、误判结构 |
| 文档 | 本文件、研究报告、README |

---

## 2. 目录与模块

```
phase2_cost_sensitive/
├── src/p2/
│   ├── config.py                 常量、网格、种子、数据路径定位
│   ├── labels.py                 R0 / R_inclusive / R_strict
│   ├── partial_response_model.py 遮蔽增广 + HGB + 批量预测
│   ├── question_selector.py      列联表、互信息、期望信息增益
│   ├── stopping_policy.py        停止规则（hi/lo/thr/max_items/min_items）
│   ├── simulator.py              统一 select 接口 + AnswerGuard 回放
│   ├── baselines.py              贪心/L1 固定题序、LR 曲线、Phase 1 树、上下界早停
│   └── evaluation.py             轨迹、停止扫描、约束选择、指标汇总
├── scripts/
│   ├── train.py                  训练 + L1/AUC 排序 + 保存
│   ├── evaluate.py               主实验 + 四组消融 + 路径样例
│   ├── robustness.py             10 种子 × 重新划分/训练
│   ├── greedy.py                 贪心前向固定短表（10 种子）
│   ├── extensions.py             40 题预算 × 3 种标签口径
│   ├── stop_floor.py             停止规则最小题量下限
│   ├── compare.py                汇总表与配对差
│   ├── error_analysis.py         FN/FP 结构
│   └── plot.py / plot_compare.py 成本—性能图与主对照图
├── tests/test_phase2.py          10 个基础契约测试
├── tests/test_phase2_extensions.py 11 个补做契约测试
└── outputs/                      模型、CSV、图、缓存
```

模块依赖：`config` 把 Phase 1 的 `src` 注入 `sys.path`，其余模块直接
`import scl90ml.*`，复用数据读取、划分、指标与 `AnswerGuard`。

---

## 3. 接口契约

```python
# 策略层
policy.select(answers: dict[int, int]) -> {
    "action": "ASK" | "STOP",
    "next_item": int | None,        # 1-based
    "probability": float,
    "prediction": int | None,       # 仅 STOP
    "diagnostics": {...},
}
```

```python
# 停止规则
StoppingRule(mode, max_items, hi=1.01, lo=-0.01, thr=0.5, min_items=0)
# 若 n_answered >= min_items 且 (p >= hi 或 p <= lo) → 早停
# 若 n_answered >= max_items → 按 p >= thr 判定（不受 min_items 约束）
```

- `answers` 用 0-based 题号；对外 `next_item` 用 1-based。
- 策略只持有 `answers` 字典，不能访问完整答卷。
- `run_episode(policy, values)` 用 `AnswerGuard` 驱动：每次 `ask` 一题、记录路径；
  重复提问抛异常。

---

## 4. 关键实现决策

### 4.1 未答 = NaN，而不是 0

HGB 原生支持缺失值，`NaN` 与 `0.0` 在分裂时是不同取值。训练时按精确题量遮蔽
（`mask_matrix` 保证每行恰好保留 m 列），使模型见过从 0 题到 90 题的各种状态。

### 4.2 轨迹与停止解耦

停止阈值只影响何时停，不影响下一步问哪题。因此先走满既定步数记录概率轨迹，
再对所有停止参数离线扫描。`extensions.py` 把步数放宽到 40，用于检验
“95% 召回不可行是不是预算上限造成的”。

### 4.3 候选池 25

每步对 90 题全量做期望信息增益需要 450 次预测；限制在互信息前 25 题后为 125 次。
代价是可能漏掉池外的高价值题。

### 4.4 固定基线：从一次性排序到贪心前向

初版只有 L1 系数排序与单题 AUC 排序，二者都是“一次性排序”，没有显式考虑前 K 题
联合起来的价值。`greedy_forward_order` 当时写了但没有接入评估，等于用弱基线衬托
动态方法——接入后 90% 召回下固定短表从 8–10 题降到 5.3 题，动态方法的优势从
5.66 题缩到 0.96 题。**这是本轮最重要的工程修正。**

贪心只用训练集拟合、验证集打分，测试集只报告；每个 K 单独训练 LR，与 B1/B2 同构。

### 4.5 约束式选择

在验证集上筛选 `recall ≥ target` 且 `specificity ≥ 0.80` 的配置，取平均题量最小者；
测试集只报告实际达成。验证集无解时**显式写入 `feasible=False` 行**（初版是静默跳过，
导致 98% 目标在结果表里凭空消失）。

### 4.6 数据路径定位

仓库被整体复制后，`phase1_audit/outputs/analysis_ready.csv` 的相对位置会变。
`scl90ml.config._locate_analysis_ready()` 按“环境变量 → 直接相邻的 phase1_audit →
上两级嵌套的 phase1_audit”顺序查找，`p2.config` 直接复用，避免两处各写一份。

---

## 5. 运行与耗时

| 步骤 | 命令 | 实测 |
| --- | --- | --- |
| 训练 | `python scripts/train.py` | 约 3 秒 |
| 主评估（有缓存） | `python scripts/evaluate.py` | 6–10 秒 |
| 主评估（无缓存） | 同上 | 约 6 分钟 |
| 10 种子稳健性 | `python scripts/robustness.py --workers 6` | 约 10 分钟 |
| 贪心固定短表 | `python scripts/greedy.py --workers 5` | 约 1 分钟 |
| 扩展实验（3 种子 × 3 口径 × 40 题） | `python scripts/extensions.py --workers 3` | 约 23 分钟 |
| 停止题量下限 | `python scripts/stop_floor.py` | 约 10 秒（复用缓存） |
| 汇总对照 | `python scripts/compare.py` | < 5 秒 |
| 误判分析 | `python scripts/error_analysis.py` | < 2 秒 |
| 绘图 | `python scripts/plot.py`、`plot_compare.py` | < 5 秒 |
| 测试 | `python -m pytest -q` | 约 1 秒 |

环境：Python 3.14.7、scikit-learn 1.9.1、pandas 3.0.6、numpy 2.5.2、matplotlib 3.11.2。

---

## 6. 测试

`tests/test_phase2.py`（10 个基础契约）+ `tests/test_phase2_extensions.py`（11 个补做契约），
共 **21 passed**。

| 用例 | 覆盖 |
| --- | --- |
| `test_unanswered_is_nan_not_zero` | 掩码与真实 0 分区分 |
| `test_mask_matrix_keeps_only_masked_columns` | 精确遮蔽题量 |
| `test_unanswered_answer_cannot_be_read` | 未答题不可读 |
| `test_episode_never_repeats_and_respects_budget` | 不重复提问、预算生效 |
| `test_stop_rule_short_circuits_at_high_probability` | 停止语义 |
| `test_apply_stop_cost_matches_fixed_k` | 成本口径一致 |
| `test_select_constrained_rejects_infeasible_rows` | 不达门槛不得选 |
| `test_fixed_k_rows_have_constant_cost` | 固定方案成本恒等 |
| `test_split_groups_do_not_cross_sets` | 划分隔离 |
| `test_same_seed_same_split` | 同种子可复现 |
| `test_default_data_path_exists` | 默认数据路径可解析（不依赖环境变量） |
| `test_pst_boundary_moves_between_r0_and_r_inclusive` | PST 边界：R0 否 / R_inclusive 是 |
| `test_total_boundary_separates_r0_from_r_strict` | 总分边界：R0 是 / R_strict 否 |
| `test_factor_boundary_separates_r0_from_r_strict` | 因子均分边界：R0 是 / R_strict 否 |
| `test_label_versions_are_nested` | R_strict ⊆ R0 ⊆ R_inclusive |
| `test_stopping_min_items_blocks_early_stop` | 题量下限阻断早停 |
| `test_stopping_min_items_does_not_delay_budget` | 题量下限不阻塞预算停止 |
| `test_greedy_forward_returns_unique_1based_prefix` | 贪心题序合法 |
| `test_fixed_lr_curve_uses_exact_prefix_length` | 固定前缀曲线口径 |
| `test_sweep_stop_honours_min_items_floor` | 扫描结果满足下限 |
| `test_l1_order_is_deterministic` | L1 选序在固定求解器种子后逐次一致 |

---

## 7. 问题与修复记录

### 初版（前一轮）已修

| # | 现象 | 根因 | 修复 |
| --- | --- | --- | --- |
| 1 | `ImportError: OUTPUTS` | 常量名是 `OUTPUT_DIR` | 改导入 |
| 2 | `stratified_group_split` 参数错误 | 它接收 `(y, groups, seed)` 并返回名称数组 | 增加 `_main_split` 包装 |
| 3 | `load_dataset` 返回元组不可下标 | 返回 `(df, X, labels)` | 解包使用 |
| 4 | 互信息广播维度错误 | `pj/pk` 的轴顺序写错 | 改为 `[:, None, :, None]` 与 `[None, :, None, :]` |
| 5 | 遮蔽测试偶发失败 | 按比例随机保留，题数不精确 | 改为精确抽 k 列 |
| 6 | `ModuleNotFoundError: scl90ml` | `p2.baselines` 在 `config` 之前被导入 | 增加 `p2/__init__.py` 并先导入 `.config` |
| 7 | `replay_tree` 报 `children_left` 不存在 | 该函数需要 `tree.tree_` | 传内部树对象 |
| 8 | `fit_fixed_lr` 参数不足 | 该函数按 `(X,y,order,k,seed)` 为每个 K 单独训练 | 预训练 `lr_models[k]` |
| 9 | 评估中途 `TypeError` | `evaluate_phase1_tree` 签名是 5 参 | 去掉多余参数 |
| 10 | `bound_costs` 结果错位 | 返回 `(pred, cost, reason)`，调用写成 `(cost, pred)` | 修正赋值 |
| 11 | 中文源码被写成乱码 | PowerShell `Set-Content` 按 ANSI 读 UTF-8 | 一律用编辑器/`write` 重写文件 |
| 12 | 稳健性 0.95 全无解 | `K_GRID` 上限只到 10 | 扩到 20 后重跑 |

### 本轮补做时发现并修复

| # | 现象 | 根因 | 修复 |
| --- | --- | --- | --- |
| 13 | 仓库复制到新路径后 `FileNotFoundError: ...\心理组\phase1_audit\...` | `analysis_ready.csv` 相对位置变了，两个 config 各自硬编码 | 统一到 `scl90ml.config._locate_analysis_ready()` |
| 14 | 98% 目标在结果表里整行消失 | `record()` 只在 `best is not None` 时写行，不可行方案被静默丢弃 | 增加 `record_infeasible()`，显式写 `feasible=False` |
| 15 | 动态方法“省 5.7 题”被高估 | `greedy_forward_order` 写了但没接入评估，静态基线只有一次性排序 | 新增 `scripts/greedy.py`，固定短表降到 5.3 题 |
| 16 | `_fit_lr` 与 `fit_fixed_lr` 不一致 | 前者 liblinear 不标准化，后者 StandardScaler + lbfgs | 统一为 Pipeline(StandardScaler + lbfgs) |
| 17 | 轨迹缓存与模型会被误提交 | `.gitignore` 未覆盖 `*.npz` / `outputs/*.joblib` | 新增忽略规则 |
| 18 | 同一输入两次运行给出不同的 L1 题序 | `LogisticRegression(solver="liblinear")` 未设 `random_state`，近共线时解不稳定 | 固定 `random_state=0`，并加 `test_l1_order_is_deterministic` 回归测试 |

---

## 8. 数据边界

仓库内**不包含**：原始答卷、`analysis_ready.csv`、`errors_phase2.csv`（逐条误判含 record_id）、
轨迹缓存（概率矩阵按测试集顺序排列）、模型 joblib。`.gitignore` 已显式覆盖后三类。

发布：代码、测试、README、两份报告、聚合 CSV（`model_comparison.csv`、`cost_performance.csv`、
`ablation.csv`、`robustness_*.csv`、`greedy_baseline.csv`、`extended_targets.csv`、
`stop_floor.csv`、`final_comparison.csv`、`final_pairs.csv`、`label_version_summary.csv`）、
匿名路径样例 `paths.csv`、两张图。

---

## 9. 已知问题

1. 动态选题（EIG）在 10 题预算下低于固定 L1 排序 2.7 个百分点，方法层面的失败。
2. 停止概率未校准；早停误报（FP 平均只问 2.89 题）。
3. 95% 召回下动态停止在任何预算下都不可行；98% 没有任何可复现方案。
4. 条件分布只做一阶近似，候选池 25。
5. 动态停止的题量优势幅度不稳定：10 个种子里 2 个反而比贪心固定短表多问。
6. `extensions.py` 的 R_inclusive 只跑了 3 个种子（该口径与 R0 只差 8 人），
   结论以 R0 / R_strict 为主证据。
