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
| 停止 | `StoppingRule` | 概率上限/下限触发停止，或达到题量预算后按阈值判定 |

状态定义为 `(answered_mask, observed_scores)`：未答题目在向量中是 `NaN`，
与真实 0 分严格区分。回放时通过 `AnswerGuard` 只允许读取已提问的题目。

## 目录

```
phase2_cost_sensitive/
├── src/p2/
│   ├── config.py                 常量、网格、种子
│   ├── partial_response_model.py 部分答卷条件模型
│   ├── question_selector.py      关联表、互信息、期望信息增益
│   ├── stopping_policy.py        停止规则
│   ├── simulator.py              策略接口与逐步回放
│   ├── baselines.py              贪心/L1 固定题序、Phase 1 树、上下界早停
│   └── evaluation.py             轨迹、停止参数扫描、约束式选择
├── scripts/train.py              训练并保存模型
├── scripts/evaluate.py           成本—性能评估与四组消融
├── tests/test_phase2.py          契约测试
└── outputs/                      模型、CSV、报告数据
```

## 运行

```powershell
cd phase2_cost_sensitive
$env:PYTHONIOENCODING = 'utf-8'
python scripts/train.py            # 约 3 秒
python scripts/evaluate.py         # 约 5–6 分钟
python -m pytest -q                # 10 个用例
```

数据路径默认指向 `../phase1_audit/outputs/analysis_ready.csv`，
可用环境变量 `SCL90_ANALYSIS_READY` 覆盖。

## 数据与标签

- 14,371 份完整答卷，90 题，0–4 编码。
- 标签沿用 Phase 1 冻结的 R0：总分 ≥70 或 PST>43 或任一主因子均分 ≥1。
- 划分按答卷模式分组，70/15/15，固定种子；重复模式不跨集合。
- 原始数据与逐人回放记录不进入版本库。

## 主要结果（10 种子均值）

召回 ≥90%、特异度 ≥80% 约束下：

| 方法 | 平均题量 | 召回 | 特异度 | 平衡准确率 |
| --- | ---: | ---: | ---: | ---: |
| 动态选题 + 动态停止 | **4.34** | 89.8% | 83.2% | 86.5% |
| 固定 L1 短表 | 10.00 | 91.7% | 86.9% | 89.3% |
| 固定 AUC 短表 | 6.20 | 91.4% | 80.8% | 86.1% |

- 动态停止省题，但平衡准确率低 2.8 个百分点；相对固定 AUC 短表则互有胜负。
- **动态选题本身不如固定排序**：同样 10 题，平衡准确率 89.5% vs 92.2%。
- 召回 95% 约束下，动态停止 10 个种子全部不可行；固定短表需要约 18 题。

详细分析见 `PHASE2_RESEARCH_REPORT.md`，实现细节见 `DEVELOPMENT_REPORT.md`。

## 已知限制

- 条件分布 `P(x_j | 已答)` 用互信息最高的 3 道已答题的条件分布平均近似，
  不是完整联合分布。
- 概率未经校准，停止阈值在验证集上枚举，测试集只报告实际达成值。
- 所有结论均为内部验证；Phase 1 的测试集已被使用过，本轮不能称为外部验证。
