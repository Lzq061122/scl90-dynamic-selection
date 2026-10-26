# Phase 2 工程报告

> 记录 Phase 2 的代码组织、接口契约、实现决策、测试与已知问题。
> 研究结论与实验数字见 `PHASE2_RESEARCH_REPORT.md`。

---

## 1. 交付范围

| 类型 | 内容 |
| --- | --- |
| 新算法 | 部分答卷条件模型 + 期望信息增益选题 + 双阈值停止 |
| 强基线 | L1 排序固定短表、单题 AUC 固定短表、Phase 1 风格决策树、确定性上下界早停 |
| 实验 | 成本—性能曲线、四组消融、10 种子稳健性、误判结构 |
| 文档 | 本文件、研究报告、README |

---

## 2. 目录与模块

```
phase2_cost_sensitive/
├── src/p2/
│   ├── config.py                 常量、网格、种子、路径
│   ├── partial_response_model.py 遮蔽增广 + HGB + 批量预测
│   ├── question_selector.py      列联表、互信息、期望信息增益
│   ├── stopping_policy.py        停止规则
│   ├── simulator.py              统一 select 接口 + AnswerGuard 回放
│   ├── baselines.py              固定题序、Phase 1 树、早停
│   └── evaluation.py             轨迹、停止扫描、约束选择、指标汇总
├── scripts/
│   ├── train.py                  训练 + L1/AUC 排序 + 保存
│   ├── evaluate.py               主实验 + 消融 + 路径样例
│   ├── robustness.py             10 种子 × 重新划分/训练
│   ├── error_analysis.py         FN/FP 结构
│   └── plot.py                   成本—性能图
├── tests/test_phase2.py          10 个契约测试
└── outputs/                      模型、CSV、图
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

- `answers` 用 0-based 题号；对外 `next_item` 用 1-based。
- 策略只持有 `answers` 字典，不能访问完整答卷。
- `run_episode(policy, values)` 用 `AnswerGuard` 驱动：每次 `ask` 一题、记录路径；
  重复提问抛异常。

**命名一致性**：Phase 1 的 `next_question` 返回 `proba`，Phase 2 统一为
`probability`；`simulator` 是唯一对外接口，避免下游混用。

---

## 4. 关键实现决策

### 4.1 未答 = NaN，而不是 0

HGB 原生支持缺失值，`NaN` 与 `0.0` 在分裂时是不同取值。训练时按精确题量遮蔽
（`mask_matrix` 保证每行恰好保留 m 列），使模型见过从 0 题到 90 题的各种状态。

### 4.2 轨迹与停止解耦

停止阈值只影响何时停，不影响下一步问哪题。因此先走满 20 步记录概率轨迹，再对所有
停止参数离线扫描。收益：

- 4,716 个停止组合从数小时降到秒级；
- 测试集只被读取一次；
- 用 150 条真实回放做一致性校验（`agree=True`）。

缓存：`outputs/traj_cache_<seed>.npz`、`outputs/rob_cache_<seed>.npz`。

### 4.3 候选池 25

每步对 90 题全量做期望信息增益需要 450 次预测；限制在互信息前 25 题后为 125 次，
单步耗时从约 12ms 降到 3.4ms。代价是可能漏掉池外的高价值题。

### 4.4 固定基线用 L1 系数排序

"贪心前向选择"每步需要 90 次 LR 拟合（90×20 轮），成本过高。改用 L1 逻辑回归一次
拟合并按 |系数| 排序，零系数题用单题 AUC 兜底。它仍然是"考虑联合价值"的固定选题，
且只依赖训练集。

### 4.5 约束式选择

在验证集上筛选 `recall ≥ target` 且 `specificity ≥ 0.80` 的配置，取平均题量最小者；
测试集只报告实际达成。若验证集无解，该方案标记为不可行。

---

## 5. 运行与耗时

| 步骤 | 命令 | 实测 |
| --- | --- | --- |
| 训练 | `python scripts/train.py` | 约 3 秒 |
| 主评估（有缓存） | `python scripts/evaluate.py` | 6–10 秒 |
| 主评估（无缓存） | 同上 | 约 5 分钟 |
| 10 种子稳健性 | `python scripts/robustness.py --workers 6` | 约 10 分钟 |
| 误判分析 | `python scripts/error_analysis.py` | < 2 秒 |
| 绘图 | `python scripts/plot.py` | < 2 秒 |
| 测试 | `python -m pytest -q` | 约 1 秒 |

环境：Python 3.14.7、scikit-learn 1.9.1、pandas 3.0.6、numpy 2.5.2、matplotlib 3.11.2。

---

## 6. 测试

`tests/test_phase2.py`，10 个用例：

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

结果：`10 passed`。

---

## 7. 问题与修复记录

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

---

## 8. 数据边界

仓库内**不包含**：原始答卷、`analysis_ready.csv`、`errors_phase2.csv`（逐条误判含 record_id）、
轨迹缓存（概率矩阵按测试集顺序排列）、模型 joblib。

发布：代码、测试、README、两份报告、聚合 CSV（`model_comparison.csv`、
`cost_performance.csv`、`ablation.csv`、`robustness_*.csv`、`error_summary.json`）、
匿名路径样例 `paths.csv`、图。

---

## 9. 已知问题

1. 动态选题（EIG）在 10 题预算下低于固定 L1 排序 2.7 个百分点，方法层面的失败。
2. 停止概率未校准，早停误报（FP 平均只问 2.89 题）。
3. 95% 召回下动态停止不可行（10 种子 0/10）。
4. 条件分布只做一阶近似，候选池 25。
5. 稳健性只覆盖分组划分，未跑随机/去重两套敏感性。
