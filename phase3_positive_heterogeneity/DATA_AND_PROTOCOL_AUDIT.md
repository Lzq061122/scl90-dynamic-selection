# DATA_AND_PROTOCOL_AUDIT — 仓库、数据与历史产物审计

审计日期：2026-11-24。审计人：本轮开发组（AI）。
审计原则：**只读**。不改历史代码、不改历史结果、不改原始数据；不依据文件名或
历史汇报假定实验已完成；发现不一致时先记录再核实，不按有利口径取舍。

---

## 1. 仓库与分支状态

| 项 | 值 |
|---|---|
| 本地仓库 | `E:\...\心理组\scl90-dynamic-selection` |
| 审计时所在分支 | `research/phase2-2-fair-baseline-audit` |
| 审计时 HEAD | `e82d326` research(phase2.2): 公平基线审计与固定短表重估 |
| 未跟踪文件 | `RESEARCH_REPORT.md`、`prompt/`（历史未提交，本轮未修改） |
| 工作区脏状态 | 无已跟踪文件改动（`git status --short` 仅上述未跟踪项） |
| 远端分支 | `origin/research/phase3-sequential-policy-learning`、`origin/research/phase3-abc-design-review`、`dev/phase3-constrained-replay` 等 |
| 关联 worktree | `../scl90-phase3-dev`（分支 `dev/phase3-constrained-replay`，HEAD `a8626c0`） |
| 本轮新建分支 | `research/phase3-c0-c1-positive-heterogeneity`（基线 `e82d326`） |

说明：本轮以**本地当前研究分支 HEAD** 为基线建立子分支；远端
`origin/research/phase3-sequential-policy-learning` 与 `origin/research/phase3-abc-design-review`
只做**只读审计**（`git ls-tree` / `git show`），不合并进本轮分支，避免把尚未冻结的
Phase 3 脚手架混入本轮产物。

## 2. 数据资产（只读核验）

| 用途 | 路径 | 字节 | SHA256 | 行 × 列 |
|---|---|---|---|---|
| 原始导出 | `个人研究\scl90\scl90-research\Data_collegestudent.csv` | 4,632,933 | `73a5aaa0…` | 14,372 × 113 |
| 清洗后分析用 | `个人研究\scl90\phase1_audit\outputs\analysis_ready.csv` | 5,449,052 | `0889d014…` | 14,371 × 122 |

本轮只读 `analysis_ready.csv`，并在 `scripts/run_audit.py` 中校验 SHA256
（`sha_matches_frozen = true`）、行数（14,371）、题项取值域（0–4 整数、无缺失）。

核验结果（`outputs/audit_data.json`）：

- 有效答卷 14,371；R0 阳性 6,302（43.85%）；阴性 8,069；
- 唯一作答模式 13,280；全零答卷 726；重复模式组 112 个、涉及 1,203 条记录；
- 数据划分按模式分组后，**跨集合共享同一模式的样本数为 0**。

## 3. R0 标签实现

| 位置 | 内容 | 本轮关系 |
|---|---|---|
| `src/scl90ml/config.py` | `C1_TOTAL_THRESHOLD=70`、`C2_PST_THRESHOLD=43`、`C3_FACTOR_THRESHOLD=1.0`、九因子题号 | 冻结口径，逐字复用 |
| `src/scl90ml/data.py::compute_r0_labels` | C1/C2/C3 与 Y 的权威实现 | 逐位对拍（`tests/test_labels_groups.py`） |
| `phase2_cost_sensitive/src/p2/labels.py` | R0 / R_inclusive / R_strict 三版本 | 仅用于确认 R0 是两个边界变体的中位口径，本轮不改 |

本轮不引入任何标签变体；`R_inclusive`/`R_strict` 只在历史报告中作为敏感性存在。

## 4. 历史实验产物清单（Phase 1–2.2）

| 阶段 | 报告 | 代码 | 结果 |
|---|---|---|---|
| Phase 1（PoC） | `SCL90_Dynamic_Selection_PoC_Report.md`、`RESEARCH_REPORT.md`、`data_audit.md` | `src/scl90ml/*`、`train.py`、`evaluate.py` | `outputs/*.csv`、`model/*.joblib`、`outputs/split_manifest.json` |
| Phase 2 | `phase2_cost_sensitive/PHASE2_RESEARCH_REPORT.md` | `phase2_cost_sensitive/src/p2/*` | `outputs/errors_phase2.csv`、`error_summary.json`、`traj_cache_20261021.npz`、`rob_cache_*.npz`、`phase2_model.joblib` |
| Phase 2.1 | `phase2_1_stop_audit/PHASE2_1_RESEARCH_REPORT.md`、`DEVELOPMENT_VERIFICATION.md`、`AI_HANDOFF.md` | `phase2_1_stop_audit/src/p21/*` | `outputs/p0_*`、`p1_*`、`p3_*`、`p4_*`、`p5_*` |
| Phase 2.2 | `phase2_2_fair_baseline/PHASE2_2_RESEARCH_REPORT.md`、`EXPERIMENT_SPEC.md`、`PROTOCOL_AUDIT.md` | `phase2_2_fair_baseline/src/p22/*` | `outputs/fair_*.csv`、`supp_fixed_early_stop.csv`、`p3_ablation.csv` |

历史划分（`outputs/split_manifest.json`）：种子 20261021，70/15/15，
train 10,060（阳性 4,412）、val 2,156（945）、test 2,155（945）。

本轮据此复现划分，并**逐条**与历史 `errors_phase2.csv` 的测试集 `record_id`
对拍：完全一致（见 §6）。

## 5. Phase 3 已有研究目标与设计（只读）

- `origin/research/phase3-sequential-policy-learning`：
  - `EXPERIMENT_DESIGN.md`：Phase 3 的受约束回放环境、策略族（固定序 / EIG / 动态 Greedy /
    长期价值）与预算纪律草案；
  - `DECISION_MODEL_V0_2.md`：决策模型 v0.2 的口径讨论稿。
  两者都是**设计文档**，不含实验结果。
- `origin/research/phase3-abc-design-review`（本地副本 `_phase3_review/`）：
  10 份审查文档（A 任务契约、B 数据可行性、C 实验协议、证据审查、术语登记、
  历史聚合结果重算、只读数据核验、源码 blob 清单）。其 `README.md` 明确写：
  “研究设计完成；环境/策略实现和正式实验尚未执行”。本轮把该目录当作
  **设计参考**，不当作已完成实验的证据。

## 6. 历史 82/72 漏报的可追溯性（C0-3 核心）

### 6.1 证据链

| 环节 | 文件 | 作用 |
|---|---|---|
| 逐样本预测 | `phase2_cost_sensitive/outputs/errors_phase2.csv`（2,155 行） | record_id / y_true / y_pred / proba / cost / total / pst / max_factor_mean |
| 汇总 | `phase2_cost_sensitive/outputs/error_summary.json` | n_test=2155, fn=82, fp=220 |
| 概率轨迹 | `phase2_cost_sensitive/outputs/traj_cache_20261021.npz`（PS_te 2155×21） | 每步阳性概率 |
| 冻结模型 | `phase2_cost_sensitive/outputs/phase2_model.joblib` | 含 `PartialResponseModel` 与 `AssociationTables` |
| 报告表述 | `PHASE2_RESEARCH_REPORT.md` §8.2、`PHASE2_1_RESEARCH_REPORT.md` §8.2、`RESEARCH_REPORT.md` L424 | 82 例 FN、72 例单条件 |

### 6.2 复核结果（`outputs/historical_fn_audit.csv`）

| 检查 | 结果 |
|---|---|
| 测试集记录与历史逐条一致 | 2,155 / 2,155（PASS） |
| FN 数 | 82（PASS） |
| FP 数 | 220（PASS） |
| 测试集召回 | 0.913228（PASS） |
| FN 平均题量 | 10.0122（PASS） |
| FN 中“仅满足一项条件” | 72（PASS） |
| FN 平均总分 / 平均最大因子均分 | 46.329 / 1.2176（PASS，报告记 46.3 / 1.218） |
| 归档概率与轨迹自洽 | 最大绝对差 0.0（PASS） |
| 停止规则可完全恢复成本与预测 | **是**，恢复参数 `hi=0.60, lo=0.05, thr=0.35, min_items=0, max_items=20`（S3） |
| FN 中提前判阴占比 | 0.7805 = 64/82（PASS） |
| 冻结模型 + 本轮引擎独立重放 | FN = 82（PASS；轨迹逐位一致，最大绝对差 0.0） |

结论：**82 / 72 可精确复现**，不是近似复现。复现路径为
原始答卷 → 冻结模型 → EIG 轨迹（逐位一致）→ 恢复出的停止规则 → 逐样本预测。
因此 `72/82` 可以作为本轮的研究起点，但仍只是**单一操作点、单一划分**的观察。

### 6.3 无法核实的部分

1. Phase 2 当时的 sklearn 版本与运行日志未归档；本轮用 sklearn 1.9.1 重新拟合的
   模型预测与冻结模型**不逐位一致**（先验相同，但树结构可能不同），因此
   “从零重训能否得到同一模型”无法证实。本轮改用“冻结模型重放”关闭该缺口。
2. `errors_phase2.csv` 未记录停止原因，停止原因由恢复出的规则重算得到（与报告
   64/18 一致）。
3. 报告中“221 例 FP”等个别数字与归档不一致，见 §7。

## 7. 发现的不一致（记录并核实，不擅自取舍）

| 编号 | 位置 | 报告值 | 归档/复算值 | 判断 |
|---|---|---|---|---|
| I1 | `PHASE2_1_RESEARCH_REPORT.md` §8.3；`PHASE2_RESEARCH_REPORT.md` §7 | FP 221 例；平均 2.96 题；86.9% 只问 ≤3 题；平均总分 27.67 | FP **220**；平均 **2.886** 题；**87.27%** ≤3 题；平均总分 **27.65** | 报告数字与归档差 1 例、题量差 0.07；属报告笔误或来自另一操作点。本轮一律以归档逐样本文件为准，并保留该差异 |
| I2 | `PHASE2_1_RESEARCH_REPORT.md` §8.1 | 表内停止时机分布（481/282/226/15/60/12/0；0/0/323/84/464/148/0） | 与 `errors_phase2.csv` **完全一致** | 表本身可靠 |
| I3 | 同上，§8.1 结论句 | “平均 4.17 题，中位数 4，p90 = 12” | 与归档配置复算：**4.38 题、中位数 3、p90 = 10** | 该句描述的是 Phase 2.1 修正语义后重跑的另一个操作点，与本节表格不是同一次运行；**同一小节混用了两次运行** |
| I4 | `phase2_cost_sensitive/outputs/final_comparison.csv` | D_dynamic_stop 平均题量 4.335（10 种子均值） | Phase 2.1 修正语义重跑为 4.17 | 口径差异（旧早停语义 vs 预算优先语义），非错误；本轮在 `overall_metrics.csv` 中同时给出 `historical_fixed` 与 `val_selected` 两个操作点 |
| I5 | `data_audit.md` §7“成分重叠” | 仅 C1 0 人；仅 C2 84；仅 C3 2839；两条及以上 3379 | 复算一致（G1=0, G2=84, G3=2839, S2+S3=880+2499=3379） | 一致 |
| I6 | `RESEARCH_REPORT.md`（仓库根，未跟踪）L424/L703 | FN 82、72 单成分阳性，证据指 `error_summary.json` / `errors_phase2.csv` | 一致 | 一致，但该文件未提交，不作为可追溯来源 |

**处理原则**：本轮所有历史对照只使用**逐样本归档文件**（`errors_phase2.csv` +
`traj_cache` + 冻结模型），不使用报告文字中的汇总数字。

## 8. 是否已存在动态 Greedy / 长期价值学习实现

| 实现 | 位置 | 状态 | 本轮是否纳入 |
|---|---|---|---|
| 固定 Greedy 题序 | `phase2_cost_sensitive/src/p2/baselines.py::greedy_forward_order`；`phase2_2` 复用 | 已完成，有结果 | 纳入（本轮在 train 内重新生成，避免跨阶段选参泄漏） |
| EIG 动态选题 | `phase2_cost_sensitive/src/p2/question_selector.py` | 已完成，有结果 | 纳入（本轮重实现并逐位对拍） |
| **真正的动态风险 Greedy** | `scl90-phase3-dev/phase3_policy_learning/src/p3/greedy.py` | 代码存在，仅在合成/受限回放上验收；**无真实数据冻结结果** | **未纳入**（见下） |
| 表格 Q-learning（长期价值） | `phase3_policy_learning/src/p3/toy.py` + `scripts/toy_value.py` | 只在 2 个合成任务（XOR、简单控制）上训练；**不读真实数据** | 未纳入 |
| 真实适配器零更新回放 | `phase3_policy_learning/scripts/real_adapter_check.py` | 32 条轨迹，动作由位置脚本决定；README 明示“只证明接线与执行纪律” | 未纳入 |

不纳入的理由（同时是 `NOT_RUN` 记录）：该实现位于另一分支/worktree，
其自述为“不训练 RL/DQN 的受约束回放环境与非 RL 验证层”，且没有可比的
真实数据结果文件；把它并入本轮会违反“不得为完成本轮任务而临时开发/引入
复杂新算法”和“不得假设实验已完成”两条要求。

## 9. 本轮协议冻结与已知偏离

| 项 | 冻结内容 | 偏离/说明 |
|---|---|---|
| 标签 | 完全沿用 R0 | 无偏离 |
| 划分 | `stratified_group_split`，种子 20261021/22/23/24 | 主划分逐条复现历史测试集 |
| 预算 | K ∈ {5,10,20,40}，轨迹生成到 40 步 | 无偏离 |
| 停止 | S3 双向早停，`min_items ≥ 1` | **偏离 D1**：历史最优配置为 `min_items=0`。本轮禁止 0 题判定；由于 `lo ≤ 0.40 < 先验 0.4229`，该偏离在历史配置上不改变任何样本 |
| 模型 | HGB（Phase 2 冻结超参）+ logit + ET | **偏离 D2**：新实验用 sklearn 1.9.1 重新拟合；冻结 pickle 仅用于 C0-3 重放 |
| EIG | 两两列联表 top-3 条件分布、候选池 25 | **偏离 D3**：重新实现（批量锁步）；已用冻结模型逐位对拍历史轨迹（最大绝对差 0） |
| 选参 | 只用验证集，字典序规则见 `EXPERIMENT_SPEC.md` §5.1 | 无偏离 |
| 历史操作点 | 作为固定参照（`historical_fixed`）单独报告 | **偏离 D4**：不再在测试集上重选 |

## 10. 复现命令

```bash
python phase3_positive_heterogeneity/scripts/run_audit.py     # 数据与划分核验
python phase3_positive_heterogeneity/scripts/run_c0.py        # C0
python phase3_positive_heterogeneity/scripts/run_c1.py        # C1
python phase3_positive_heterogeneity/scripts/run_decision.py  # 裁决 JSON
python phase3_positive_heterogeneity/scripts/make_figures.py  # 图
python -m pytest phase3_positive_heterogeneity/tests -q       # 测试
```
