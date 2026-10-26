# Phase 2.1 开发与验证记录

## 环境

| 项 | 值 |
|---|---|
| Python | 3.14.7 |
| numpy / pandas / scikit-learn | 2.5.2 / 3.0.6 / 1.9.1 |
| 分支 | `research/phase2-1-stop-policy-audit`（从 `research/phase2-cost-sensitive-selection` 创建） |
| 数据 | `个人研究/scl90/phase1_audit/outputs/analysis_ready.csv`（14,371 × 90） |
| 缓存 | `phase2_cost_sensitive/outputs/{traj_cache_20261021, rob_cache_*, ext_cache_*}.npz`，只读复用，未覆盖 |

## 测试

```
python -m pytest phase2_1_stop_audit/tests -q
# 19 passed
```

| 文件 | 用例数 | 覆盖内容 |
|---|---|---|
| `tests/test_stop_semantics.py` | 12 | 预算优先于早停；早停标签不被 `thr` 重判；S0/S1/S2 在程序语义上真正关闭；`min_items`；0 题早停；`apply_stop` 与逐步 `decide` 全网格对拍；超轨迹长度钳制 |
| `tests/test_policy_eval.py` | 7 | `mode_grid` 只枚举该模式可用的超参；`sweep_policy` 的约束筛选；`select_constrained` 排序；`evaluate_policy` 的题量统计与三类停止率；`classify_target` 的四种情形 |

关键用例 `test_budget_takes_precedence_over_early_stop` 同时断言：Phase 2 的 `legacy_decide(0.65, 3, rule)` 返回 `("STOP", 1)`，而 `apply_stop_legacy` 对同一状态判 0——这是 P0 缺陷的最小复现，也是新实现必须通过的判据。

`test_evaluate_policy_reports_zero_item_rate` 首次写错断言（构造的第三行 `[0.50, 0.90]` 在第 1 题就触发 `hi` 早停，导致 `zero_item` 不是 2/3）。修正输入为 `[0.50, 0.70, 0.70]` 后，断言 `zero_item=2/3, early_pos=1/3, early_neg=1/3, cost_mean=2/3` 通过。记录在此以说明该用例确实能区分不同停止原因。

## 各阶段验收

### P0 停止逻辑审计

| 验收条件 | 结果 | 证据 |
|---|---|---|
| 能复现"离线标签与运行时标签不一致" | 通过 | 对抗配置 `hi=0.55, lo=0.05, thr=0.70` 回放一致率 51.67%（30/60 条逐题不一致） |
| 能量化偏差覆盖的配置比例 | 通过 | 16,506 个配置中 2,536 个预测有差异；`outputs/p0_config_diff.csv` |
| 能判断已报告数字是否受影响 | 通过 | 10 个种子 × 2 套阈值网格，新旧实现选中配置与测试指标完全相同；`outputs/p0_selection_replay.csv` |
| 修正实现与逐步判定等价 | 通过 | `apply_stop` vs `decide` 全网格对拍（200×21 随机轨迹 × 4 模式 × 5 预算 × 3 组超参） |

### P1 四种停止策略

| 验收条件 | 结果 |
|---|---|
| S0/S1/S2 的动作在语义上关闭，而不是用 `hi=1.01` 模拟 | 通过：`allow_positive` / `allow_negative` 布尔开关，`test_s0_never_early_stops` / `test_s1_never_stops_negative` / `test_s2_never_stops_positive` 覆盖 |
| 四策略共用同一选题轨迹 | 通过：同一 `PS` 只替换 `StopRule` |
| 补一组固定题序对照 | 通过：`FS` 轨迹来自同一缓存的 `FS_va/FS_te`，四策略同样跑一遍 |
| 与 Phase 2 的选参规则一致 | 通过：`select_constrained` 排序键 `(cost_mean, -recall, -specificity)` 与 `p2.evaluation.select_stop` 相同 |

### P2 召回目标与四情形分类

| 验收条件 | 结果 |
|---|---|
| 90/95/98% × K 网格 | 通过：`RECALL_TARGETS`、`BUDGET_GRID=(5,6,8,10,12,15,20,30,40)` |
| 区分四种情形 | 通过：`classify_target` 输出 `val_infeasible / test_below_target / test_meets`，报告 §1 与 §3 按类分述 |
| 不把"验证集无解"与"方法失败"混为一谈 | 通过：95% 下动态四模式全部标为 `val_infeasible`，单独成段 |

### P3 概率校准

| 验收条件 | 结果 |
|---|---|
| 校准样本与选参、测试隔离 | 通过：验证集按 `pattern_hash` 再切两半，calib 只拟合校准器，eval 只选参，test 只评估 |
| 至少两种校准方法 | 通过：Platt（`LogisticRegression(C=1e6)`）与 Isotonic |
| 无校准对照 | 通过：同一 eval 子集上选参，排除切分差异 |

### P4 公平化固定短表

| 验收条件 | 结果 |
|---|---|
| 消除"验证集用两次"的不对称 | 通过：内层 5 折按 `pattern_hash` 分组，折外预测选 K 与阈值 |
| 与 Phase 2 的固定基线可比 | 通过：题序 `order_auc` 与 `B1_fixed_lr` 相同，只有选参协议不同 |

### P5 稳健性与错误机制

| 验收条件 | 结果 |
|---|---|
| ≥10 种子配对 | 通过：10 个种子，逐种子配对后 bootstrap 10,000 次 |
| 按完整作答模式分组防泄漏 | 通过：全程 `stratified_group_split(y, pattern_hash)` |
| 标签口径敏感性 | 通过：R0 / R_inclusive / R_strict 三口径 |
| 全零答卷影响 | 通过：726 份全零答卷全部落在训练集，测试集 0 份，指标变化 0.00pp |
| CI | 通过：`outputs/p5_paired_ci.csv`、`p5_dynamic_vs_fair_fixed.csv` |
| 停止时机分布 | 通过：`outputs/p5_stop_timing.csv` |
| FN 看"仅一个因子刚过线" | 通过：82 例 FN 中 72 例单成分阳性 |
| FP 看"提问过少/概率偏差" | 通过：221 例 FP 中 86.9% 只问 ≤3 题、99.1% 提前判阳 |

## 本轮修复的缺陷

1. `p2.evaluation.apply_stop` 用统一 `thr` 重判早停标签 → 新实现按触发侧判定。
2. `StoppingRule.decide` 预算判定在早停之后 → 新实现预算优先。
3. `evaluate.py:112` / `robustness.py:87` 调用 `sweep_stop` 未传 `thrs`，实际使用 0.35–0.60 而非脚本声明的 0.30–0.70 → 本轮两套网格都跑，作为敏感性分析记录，**未修改 Phase 2 的归档代码**（约束要求不覆盖已归档成果）。
4. 动态轨迹首列恒为 0.4229（全遮蔽先验），`LO_GRID` 含 0.45/0.50 时会造成全样本 0 题早停 → 新实现保留该行为但按早停侧判标签，并在报告中披露。

## 未决问题

1. 40 步之外（60/75/90 题）的 95% 可行性未测。
2. 按答题步分层校准的可能性未探索。
3. 固定短表的题序只复用了 `order_auc`，未尝试重造题序。

## 文件清单

```
phase2_1_stop_audit/
├── PHASE2_1_RESEARCH_REPORT.md
├── DEVELOPMENT_VERIFICATION.md
├── src/p21/
│   ├── config.py
│   ├── stop_semantics.py
│   └── policy_eval.py
├── scripts/
│   ├── audit_stop_consistency.py
│   ├── audit_selection_replay.py
│   ├── p0_replay_check.py
│   ├── run_p1_p2.py
│   ├── run_p3_calibration.py
│   ├── run_p4_fair_fixed.py
│   ├── run_p5_robustness.py
│   └── compare_p4_vs_dynamic.py
├── tests/
│   ├── conftest.py
│   ├── test_stop_semantics.py
│   └── test_policy_eval.py
└── outputs/
    ├── p0_cache_audit.csv / p0_config_diff.csv / p0_audit_summary.json
    ├── p0_selection_replay.csv / p0_selection_replay_summary.csv
    ├── p0_replay_check.csv / p0_replay_summary.csv
    ├── p1_policy_summary_rob.csv / p1_policy_summary_ext.csv
    ├── p3_calibration.csv
    ├── p4_fair_fixed.csv
    ├── p5_paired_ci.csv / p5_error_mechanism.csv / p5_stop_timing.csv
    ├── p5_zero_respondent.csv / p5_dynamic_vs_fair_fixed.csv
```
