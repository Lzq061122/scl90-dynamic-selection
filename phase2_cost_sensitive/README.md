# Phase 2 — 成本敏感的序贯选题与停止

Phase 1 已证明：普通决策树能学出动态路径，但在同等题量下没有超过固定短表。
Phase 2 的目标是回答更直接的问题：

> 在不使用题目语义、维度归属和 IRT 参数的前提下，能否设计直接面向
> **序贯选题**与**停止决策**的数据驱动算法，在相同召回率与特异度要求下，
> 比固定短表用更少的题？

本目录只做内部验证，不接触新的外部样本。

## 方法概述

三段结构，分别对应三类能力：

| 能力 | 组件 | 做法 |
| --- | --- | --- |
| 分类 | `PartialResponseModel` | 训练时随机遮蔽已答集合，用 `HistGradientBoostingClassifier` 学习 `P(阳性 \| 已答题目与分数)` |
| 选题 | `ExpectedInfoGainSelector` | 对候选题计算期望信息增益 `H(p) − Σ_a P(a\|s)·H(p_{s∪{j:a}})`，候选池按互信息筛选 |
| 停止 | `StoppingRule` | 概率上限/下限触发停止 + 最小题量下限 + 题量预算 |

状态定义为 `(answered_mask, observed_scores)`：未答题目在向量中是 `NaN`，
与真实 0 分严格区分。回放时通过 `AnswerGuard` 只允许读取已提问的题目。

## 目录

```
phase2_cost_sensitive/
├── src/p2/
│   ├── config.py                 常量、网格、种子、数据路径定位
│   ├── labels.py                 R0 / R_inclusive / R_strict 三套标签口径
│   ├── partial_response_model.py 部分答卷条件模型
│   ├── question_selector.py      关联表、互信息、期望信息增益
│   ├── stopping_policy.py        停止规则（含最小题量下限）
│   ├── simulator.py              策略接口与逐步回放
│   ├── baselines.py              贪心/L1 固定题序、LR 曲线、Phase 1 树、上下界早停
│   └── evaluation.py             轨迹、停止参数扫描、约束式选择
├── scripts/
│   ├── train.py                  训练并保存模型
│   ├── evaluate.py               主实验与四组消融
│   ├── robustness.py             10 种子稳健性
│   ├── greedy.py                 贪心前向固定短表（最强静态基线）
│   ├── extensions.py             98% 目标、40 题预算、3 种标签口径
│   ├── stop_floor.py             停止规则的最小题量下限
│   ├── compare.py                汇总表与配对差
│   ├── error_analysis.py         误判结构
│   └── plot.py / plot_compare.py 成本—性能曲线与主对照图
├── tests/                        21 个契约测试
└── outputs/                      CSV、图、缓存（缓存与模型不入库）
```

## 运行

```powershell
cd phase2_cost_sensitive
$env:PYTHONIOENCODING = 'utf-8'
python scripts/train.py                 # 约 3 秒
python scripts/evaluate.py              # 首次约 6 分钟，有缓存约 10 秒
python scripts/robustness.py            # 约 10 分钟（10 种子 × 2 目标）
python scripts/greedy.py                # 约 1 分钟（10 种子，贪心固定短表）
python scripts/extensions.py            # 约 25 分钟（3 种子 × 3 口径 × 40 题预算）
python scripts/stop_floor.py            # 约 10 秒（复用轨迹缓存）
python scripts/compare.py               # 汇总表与配对差
python scripts/error_analysis.py
python scripts/plot.py; python scripts/plot_compare.py
python -m pytest -q                     # 21 passed
```

数据路径默认自动定位 `phase1_audit/outputs/analysis_ready.csv`（在仓库上一级目录里查找），
可用环境变量 `SCL90_ANALYSIS_READY` 覆盖。

## 数据与标签

- 14,371 份完整答卷，90 题，0–4 编码。
- 标签主口径 R0：总分 ≥70 或 PST>43 或任一主因子均分 ≥1；敏感性口径 R_inclusive / R_strict。
- 划分按答卷模式分组，70/15/15，固定种子；重复模式不跨集合。
- 原始数据与逐人回放记录不进入版本库。

## 主要结果（10 种子均值，召回 ≥90%、特异度 ≥80%）

| 方法 | 平均题量 | 召回 | 特异度 | 平衡准确率 |
| --- | ---: | ---: | ---: | ---: |
| 动态选题 + 动态停止 | **4.34** | 89.8% | 83.2% | 86.5% |
| 贪心固定短表（最强静态基线） | 5.30 | 90.7% | 81.8% | 86.3% |
| 固定 AUC 排序 + LR | 6.20 | 91.4% | 80.8% | 86.1% |
| 固定 L1 排序 + LR | 7.70 | 92.2% | 81.5% | 86.9% |
| 固定 L1 排序 + HGB | 10.00 | 91.7% | 86.9% | 89.3% |

- 相对**弱**固定短表（L1 排序 + 10 题），动态停止省 5.66 题（95%CI −6.82…−4.51）；
  相对**贪心固定短表**，只省 **0.96 题**（95%CI −1.98…+0.05，跨 0），平衡准确率无差异。
- **动态选题本身不如固定排序**：同样 10 题，平衡准确率 89.5% vs 92.2%。
- 召回 ≥95% 时动态停止在 0/10 种子（预算 20）和 0/9 组合（预算 40）都不可行；
  固定短表需要 11–18 题。召回 ≥98% 没有任何可复现方案。
- 给停止加最小题量下限能提升特异度，但题量会超过贪心固定短表。

详细分析见 `PHASE2_RESEARCH_REPORT.md`，实现细节见 `DEVELOPMENT_REPORT.md`。

## 已知限制

- 条件分布 `P(x_j | 已答)` 用互信息最高的 3 道已答题的条件分布平均近似，
  不是完整联合分布。
- 概率未经校准，停止阈值在验证集上枚举；测试集上动态停止的召回平均 89.8%，
  低于 90% 目标。
- 动态停止的题量优势幅度不稳定（10 个种子里 2 个反而多问）。
- 所有结论均为内部验证；Phase 1 的测试集已被使用过，本轮不能称为外部验证。
