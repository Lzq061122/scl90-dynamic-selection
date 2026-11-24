# DEVELOPMENT_VERIFICATION — 开发与验收记录

日期：2026-11-24
分支：`research/phase3-c0-c1-positive-heterogeneity`（基线 `e82d326`）
目录：`phase3_positive_heterogeneity/`

---

## 1. 运行环境

| 项 | 值 |
|---|---|
| Python | 3.14.7（`C:\Python314\python.exe`） |
| numpy | 2.5.2 |
| pandas | 3.0.6 |
| scikit-learn | 1.9.1 |
| scipy | 1.18.1 |
| matplotlib | 3.11.2 |
| 平台 | Windows 10/11，CPU 运行（无 GPU） |
| 并行设置 | `OMP_NUM_THREADS=1`、`OPENBLAS_NUM_THREADS=1`（`config.apply_determinism_env`） |

注：无独立虚拟环境；使用系统 Python。`phase3_policy_learning/.venv-approx`
（torch）与本轮无关，未使用。

## 2. 严格执行顺序

| # | 动作 | 命令 | 结果 |
|---|---|---|---|
| 1 | 仓库审计 | `git branch -a`、`git log`、`git ls-tree origin/...`、只读读取历史产物 | `DATA_AND_PROTOCOL_AUDIT.md` |
| 2 | 数据只读核验 | `python scripts/run_audit.py` | `outputs/audit_data.json`：SHA256 匹配、14,371 行、0–4、6,302 阳性；划分逐条复现 |
| 3 | 协议冻结 | `EXPERIMENT_SPEC.md` v1.0（口径已在 `config.py`/`pipeline.py` 固定） | 网格、选参规则、H1–H4 门槛 |
| 4 | 代码实现 | `src/p3c/*`（8 模块）+ `scripts/*`（7 脚本） | — |
| 5 | 测试 | `python -m pytest phase3_positive_heterogeneity/tests -q` | **49 passed**（见 §3） |
| 6 | C0 | `python scripts/run_c0.py` | 9 张表 + `historical_fn_audit.csv` 15/15 PASS |
| 7 | C1 | `python scripts/run_c1.py` + `python scripts/run_c1_oracle.py` | 6 张表 + Oracle 诊断 |
| 8 | 图 | `python scripts/make_figures.py` | 5 张 PNG |
| 9 | 裁决 | `python scripts/run_decision.py` | `outputs/research_decision.json` → CONDITIONAL_GO |

实际墙钟（单机 CPU）：C0 ≈ 6 分钟（含 4 个种子的 EIG 轨迹构建），
C1 ≈ 12 分钟（含 3 个模型族、5 种策略消融、4 种重加权变体），
Oracle 诊断 ≈ 3 分钟。轨迹缓存在 `outputs/cache/`，二次运行 C0/C1 约 1–2 分钟。

## 3. 测试

```
python -m pytest phase3_positive_heterogeneity/tests -q
49 passed, 8 warnings in 2.87s
```

| 文件 | 用例数 | 覆盖内容（对应任务书第九节） |
|---|---:|---|
| `test_labels_groups.py` | 9 | R0 与亚组一致性、互斥与完整覆盖、**阈值边界条件**（69/70、43/44、因子均分恰 1.0）、全零判阴、配置与 `scl90ml.config` 一致 |
| `test_split_leakage.py` | 6 | 与冻结实现逐条一致、**同模式不跨集合**、划分规模、测试集与历史归档逐条一致、同模式标签/分组一致、其它种子同样分组 |
| `test_engine.py` | 8（含 6 组参数化共 12 项） | 停止语义与慢速参考实现逐个对拍、预算优先于早停、`min_items` 阻断、**0 题判定被禁止**、**未答题不进入状态矩阵**、重复提问报错、提前停止反事实的**题量计数**、未纠正时返回 NaN |
| `test_metrics.py` | 11 | 亚组召回/漏报率计算、零样本与极小样本、Wilson/Newcombe/Katz 区间、Fisher 与卡方选择、Holm 校正、聚类 bootstrap、**汇总与逐种子一致性** |
| `test_orders_rules.py` | 10 | 题序 0/1 基转换、随机序、L1 序覆盖、贪心序唯一性、列联表归一化、EIG 只选未答题且可复现、选参规则（最小题量可行解）、阈值选择、规则往返 |

8 条 warning 全部来自 sklearn 1.9 对 `penalty="l1"` 的弃用提示（Phase 2 冻结实现
沿用该写法以保持与历史一致），不影响结果。

## 4. 数据完整性

| 文件 | 运行前 SHA256 | 运行后 SHA256 | 结论 |
|---|---|---|---|
| `Data_collegestudent.csv` | `73a5aaa00cbc02f2…` | `73a5aaa00cbc02f2…` | 未改动 |
| `analysis_ready.csv` | `0889d014bc969eb8…` | `0889d014bc969eb8…` | 未改动 |

- 历史阶段目录（`phase2_cost_sensitive/`、`phase2_1_stop_audit/`、`phase2_2_fair_baseline/`、
  `outputs/`、`model/`、`src/`）**未被写入**；本轮只读。
- 本轮所有产物集中在 `phase3_positive_heterogeneity/`。
- 逐样本派生表 `outputs/sample_margins.csv` 与 `outputs/cache/` 已在
  `.gitignore` 中排除，不进入版本库（避免提交可识别/敏感逐样本记录）。

## 5. 与协议的偏离（已记录，未静默修改）

| 编号 | 偏离 | 影响评估 |
|---|---|---|
| D1 | 新实验强制 `min_items ≥ 1`，历史最优配置为 `min_items=0` | 由于 `lo ≤ 0.40 < 全遮蔽先验 0.4229`，该偏离在历史配置上**不改变任何样本**；`test_zero_items_never_asked_when_rule_disallows` 固化了该约束 |
| D2 | 新实验用 sklearn 1.9.1 重新拟合 HGB；冻结 pickle 仅用于 C0-3 重放 | 冻结模型与重训模型的先验一致（0.422914173115411），但预测不逐位一致；历史复现用冻结模型完成，新实验内部一致 |
| D3 | EIG 选题器重新实现（批量锁步）；条件分布近似与 Phase 2 同构 | 用冻结模型对拍：概率轨迹**逐位一致**（最大绝对差 0），因此不是"另一个算法" |
| D4 | 历史操作点作为固定参照单独报告（`operating_point=historical_fixed`），不在测试集重选 | 与 `val_selected` 并列出现在 `subgroup_metrics.csv`/`overall_metrics.csv` |
| D5 | 预注册的 H4 原表述为"≥30% 可在 ≤10 题内纠正"，实现时细化为"≤10 题内纠正的比例" | 更严格而非更宽松；同时新增 Oracle 诊断作为**探索性上界**，不参与判定 |
| D6 | 新增 `run_c1_oracle.py`（决定性因子覆盖率 + Oracle 续问上界） | 属于 C1-3/C1-4 允许的诊断性分析，明确标注"不可部署"；不改变 H1–H4 判定 |

## 6. 未运行 / 被阻断的部分

| 项 | 状态 | 原因 |
|---|---|---|
| 真正的长期价值学习（DQN/Q-learning）在真实数据上的结果 | **NOT_RUN** | 本轮任务明确不要求；`dev/phase3-constrained-replay` 上只有合成任务与零更新回放 |
| `p3/greedy.py` 的动态风险 Greedy 进入公平比较 | **NOT_RUN** | 该实现位于另一分支/worktree，自述为"非 RL 验证层"，无真实数据冻结结果；纳入会违反"不得临时引入未验证算法" |
| 外部验证集 | **BLOCKED** | 无外部数据授权/可得性 |
| 真实自适应施测（顺序效应、疲劳、退出） | **BLOCKED** | 只有静态答卷，无法做真实干预 |
| 98% 召回目标 | **NOT_RUN** | Phase 2.1 已显示所有方法 0 可行，本轮不重复 |

## 7. 产物清单

```text
phase3_positive_heterogeneity/
├── README.md                          复现入口
├── EXPERIMENT_SPEC.md                 预注册协议（v1.0）
├── DATA_AND_PROTOCOL_AUDIT.md         仓库/数据/历史产物审计
├── C0_HETEROGENEITY_REPORT.md         C0 报告
├── C1_ERROR_MECHANISM_REPORT.md       C1 报告
├── RESEARCH_FEASIBILITY_REPORT.md     立项判断（CONDITIONAL GO）
├── DEVELOPMENT_VERIFICATION.md        本文件
├── src/p3c/                           config,data,groups,models,orders,engine,metrics,pipeline,(+__init__)
├── scripts/                           run_audit, run_c0, run_c1, run_c1_oracle, run_decision, make_figures, bench_env
├── tests/                             5 个测试文件，49 项
└── outputs/
    ├── 必需交付：group_distribution.csv, historical_fn_audit.csv, subgroup_metrics.csv,
    │            subgroup_risk_comparison.csv, threshold_margin_analysis.csv,
    │            selection_ablation.csv, early_stop_counterfactual.csv,
    │            simple_mitigation_results.csv, research_decision.json
    ├── 补充：overall_metrics.csv, operating_points.csv, group_reachability.csv,
    │         group_by_split.csv, group_descriptives.csv, duplicate_impact.csv,
    │         components_overlap.csv, components_pairwise.csv, model_capability.csv,
    │         selection_information_diagnostics.csv, oracle_continuation_diagnostic.csv,
    │         c1_matching_diagnostics.csv, c1_regression.csv, audit_data.json
    ├── figures/ 5 张 PNG
    └── cache/   轨迹与题序缓存（gitignore）
```

## 8. 复现命令（从仓库根目录）

```bash
# 1) 数据与划分核验（只读）
python phase3_positive_heterogeneity/scripts/run_audit.py
# 2) 测试
python -m pytest phase3_positive_heterogeneity/tests -q
# 3) C0（约 6 分钟，首次；之后有缓存约 1 分钟）
python phase3_positive_heterogeneity/scripts/run_c0.py
# 4) C1（约 12 分钟）
python phase3_positive_heterogeneity/scripts/run_c1.py
python phase3_positive_heterogeneity/scripts/run_c1_oracle.py
# 5) 图与裁决
python phase3_positive_heterogeneity/scripts/make_figures.py
python phase3_positive_heterogeneity/scripts/run_decision.py
```

所有脚本都用绝对路径定位 `analysis_ready.csv`（见 `config.py`），
若数据位置变化，设置环境变量或在 `config.py` 改路径即可；
不依赖当前工作目录。

## 9. 已知问题

1. `scripts/_probe_*.py`、`scripts/bench_env.py` 是开发期一次性探针
   （历史复现、增益对拍、吞吐基准），保留用于审计可追溯性，不属于正式管线。
2. EIG 轨迹生成是主要耗时项（25 候选 × 5 取值 × 40 步）；缓存键包含
   种子/策略/步数/候选池，改动配置会生成新缓存而不会误用旧轨迹。
3. `group_distribution_raw.csv` 是 `run_audit.py` 的中间产物，与
   `group_distribution.csv` 内容一致（后者多两列百分比）。
