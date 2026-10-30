# Phase3 验证报告（机制层与真实层分开）

生成时间：整改第三轮，工作树 `scl90-phase3-dev`，分支 `dev/phase3-constrained-replay`，
基线 `bfc698de784e6a144a45070254388a81caa6a8d6`。

结论先行：**机制层全过（165 项）；真实层按审查顺序整改了资源额度、墙钟硬检查、截断隔离、
遮蔽预测器、约束式选参与校准接入，真实烟测本轮未获授权、未重跑，因此不宣称 Phase3 存在学习收益。**

## 0. 环境

| 项 | 值 |
| --- | --- |
| Python | 3.14.7 (CPython)，`C:\Python314\python.exe` |
| 平台 | Windows 11 (10.0.26300) |
| numpy / pandas | 2.5.2 / 3.0.6 |
| scikit-learn / scipy | 1.9.1 / 1.18.1 |
| pytest | 9.1.1 |
| 数据文件 | `个人研究\scl90\phase1_audit\outputs\analysis_ready.csv` |
| 数据 SHA256 | `0889d014bc969eb8030ff4c30fa3088c304d402c7e8426a20db9f89929ea1f0c` |

环境自检：`python phase3_policy_learning/scripts/verify_environment.py --out phase3_policy_learning/outputs/synthetic --data <csv>`
→ 退出码 **0**，`hard_failures: []`。

## 1. 机制层（已运行）

```powershell
$env:PYTHONPATH="src;phase2_cost_sensitive/src;phase2_1_stop_audit/src;phase2_2_fair_baseline/src;phase3_policy_learning/src"
python -m pytest -q phase3_policy_learning/tests
```

结果：**165 passed**，退出码 0。逐文件覆盖：

| 文件 | 用例 | 覆盖的验收条目 |
| --- | --- | --- |
| `tests/test_env.py` | 19 | 0 分 vs 未答；ASK 只改一位且费用 1；bool/小数/字符串/负数/越界/重复/terminal 后拒绝且状态不变；`B=0/1/40/90`（含 `DEFAULT_BUDGET=40` 且第 41 次 ASK 被屏蔽）；最后一题后必须显式 STOP；外部数组不被污染；STOP 条件惩罚；0 题停止 |
| `tests/test_scoring.py` | 10 | R0 与 `scl90ml.data.compute_r0_labels` 逐位对拍（400 份随机答卷）；total=70、pst 43 vs 44、因子和等于题数边界；附加 7 题只进 total/pst；混淆矩阵与 NA 语义 |
| `tests/test_stop.py` | 9 | 预算优先；`p` 恰等 `hi/lo/thr`；预算点同时跨阈值；0 题停止；与 p21 `StopRule(mode="S3")` 全概率网格逐点对拍；与 `apply_stop` 批量对拍 |
| `tests/test_runner.py` | 7 | 逐步执行、每步收费、终止原因记录、即时预测 |
| `tests/test_assoc.py` | 6 | q 表归一、已答条件、未答不泄漏、边际与联合一致性 |
| `tests/test_greedy.py` | 7 | 每步重算 L/U、期望损失按 q 加权、并列取最小题号、`U ≤ 0` 不获停止权 |
| `tests/test_eig.py` | 5 | 熵、期望信息增益、并列取最小 |
| `tests/test_model_cache.py` | 17 | 概率界、批量与单条一致、确定性、改评估标签不改参数 hash 与预测、缓存往返、指纹不符拒绝；空状态返回 fit 先验；`predict_matrix` 全 NaN 行用先验；随机遮蔽后 3 题状态有信息量；`mask_config` 进参数 hash；遮蔽抽样与标签无关 |
| `tests/test_exact.py` | 9 | 2–4 题穷举与递归最优值精确对拍；`γ=1`、terminal bootstrap=0；XOR 协同任务上一步 Greedy 与长期最优分离；Greedy 不因 `U ≤ 0` 停止 |
| `tests/test_split.py` | 6 | 四块互斥且覆盖全体、无组跨集合、inner 只从 train 切出、确定性 |
| `tests/test_leakage.py` | 5 | 同可见前缀不同隐藏后缀/标签 → 概率、EIG、Greedy、ASK 奖励、`reset` 状态完全相同；state 不含行号/哈希 |
| `tests/test_audit.py` | 10 | schema、缺列、越界、R0 对拍、SHA 不符即失败、JSON 可序列化 |
| `tests/test_limits.py` | 4 | `max_asks=1` 硬上限并报 `stopped_by="asks"`；`max_episodes=1` 报 `"episodes"`；注入假时钟报 `"wall"`；完成态 `asks_used` 等于各策略实际揭示之和（排除全答参考）；`reference_asks_theoretical` 与 `subjects_sampled` 对账 |
| `tests/test_calibration.py` | 7 | Brier/log loss/可靠性分箱；按题数分层与边际基线；空输入 |
| `tests/test_stop_selection.py` | 6 | 约束下最省题；无解报 `infeasible` 不静默放宽；约束胜过原始奖励；`min_items=1` 强制至少问一题；评估次数等于网格 |
| `tests/test_review_round2.py` | 9 | 批量扫描与逐步 `decide` 在含 `min_items` 时逐前缀一致；被截断前缀不全判；`Ledger.plan` 只分配完整预算；墙钟到点后矩阵调用次数停止增长；逐 episode 循环到点即退；主/次/开发工作点写进 `config.constraints`；`max_predictions` 为独立上限 |
| `tests/test_review_round3.py` | 9 | 预计算额度在执行前检查（超限时矩阵调用 0 次）；`reserve_predictions` 的 15/16/17 边界；自适应题序逐受测者逐题检查墙钟；中断轨迹（首题后、末题前、最后一次预测）以 `partial_episodes` / `partial_asks` 单列而完整指标为 NA；拟合前已过期则不再新开拟合 |
| `tests/test_smoke.py` | 12 | 只 fit 一次、`outer_test="not_used"`、策略齐全、80 组网格、每方法独立工作点、`min_items=1` 敏感性、额度上限、同 seed 确定、混淆基线按标签条件奖励 |
| `tests/test_scripts.py` | 8 | 三个 CLI 入口的退出码与产物；`--expect-sha256` 不符时退出码 1 且不写报告 |

## 2. 真实数据只读审计（已运行）

```powershell
python phase3_policy_learning/scripts/audit_data.py --data <analysis_ready.csv> --out phase3_policy_learning/outputs/audit --expect-sha256 0889d014bc969eb8030ff4c30fa3088c304d402c7e8426a20db9f89929ea1f0c
```

退出码 **0**，`hard_failures: []`：

| 项 | 值 |
| --- | --- |
| 行 / 列 / 题 | 14,371 / 122 / 90 |
| R0 阳性 / 阴性 / 阳性率 | 6,302 / 8,069 / 0.4385220235195881 |
| R0 两种算法对拍 | `mismatch_vs_reference = 0` |
| 越界作答 | 0 行 |
| 唯一答卷模式 / 重复记录 | 13,280 / 1,091 |
| split fit / inner_val / outer_val / outer_test | 8,551 / 1,509 / 2,156 / 2,155 |
| 各块阳性率 | 0.43855 / 0.43870 / 0.43831 / 0.43852 |

**口径校正（审查指出）**：`HISTORICAL_RECOUNT.json` 的既有证据是
**112 个重复作答模式组、涉及 1,203 条、其中 1,091 条为冗余记录**；
首版报告写的「完全同行 1,123 组 / 1,203 条」是错误表述，本报告以
112 组 / 1,203 条 / 1,091 条冗余为准。二者不冲突：14,371 − 13,280 = 1,091。

## 3. 真实受限烟测

### 3.1 放行的一次诊断（代码 `cc0cb90`，已完成）

限定复核（`REVIEW_cc0cb90.md`）放行一次 256 行诊断，已于代码 `cc0cb90` 上执行：

| 项 | 值 |
| --- | --- |
| 退出码 / 墙钟 | 0 / 3,316.8 s（上限 7,200 s） |
| `stopped_by` / `complete` | `completed` / `true` |
| 评价受测者（抽样 / 执行） | 256 / 256 |
| episode / `asks_used` / `predicted_reveals` | 2,560 / 33,814 / 87,040 |
| `partial_episodes` / `partial_asks` | 0 / 0 |
| 空状态概率 vs fit 先验 | 0.43854519939188397 = 0.43854519939188397 |
| 模型参数 hash | `94166ad125f9326a3973706bb159a173ea643fcb22b1a6a00ad481b610b20aa6` |
| `skipped_policies` | `fixed_balanced`、`fixed_desc`（0.95 召回下无可行配置） |

自适应方法恢复工作：`eig` 用 4.05 题（召回 0.9417 / 特异 0.8162）、
`dynamic_greedy` 用 6.38 题（0.9667 / 0.8015）；校准 Brier 0.114 / 0.129，
固定 fit 先验基线 0.244。

完整命令、逐方法选参、结果表、校准与口径说明见 `DIAGNOSTIC_cc0cb90.md`。
该诊断只检查管线与校准，**不构成方法优劣、强基线或正式实验结论**；
`fixed_balanced` / `fixed_desc` 不可行是预注册约束下的合法输出，未降门槛补跑。

### 3.2 整改前基线（历史，不可与当前口径比较）

上一轮结果记录如下，仅作为整改前基线：

| 项 | 值（整改前，已不再代表当前实现） |
| --- | --- |
| 拟合次数 | 1（`fit` 8,551 行，`HistGradientModel`，`max_iter=300`） |
| 外层 test | `not_used` |
| 已用 ASK | 51,200 / 200,000（本轮口径已改为「执行前分配」，此数不可直接对比） |
| 停止原因 | `completed` |
| 模型参数 hash | `95330859d0af92dff74a8b85b8e4c5095b2967684529514be2901ca3a03cca21` |
| 选中停止器 | `hi=0.65, lo=0.02, thr=0.30, max_items=40, min_items=0`（自然升序 + 最大平均奖励） |

该轮结果暴露的问题（已在本轮修复，见第 4 节）：
- `diagnostics.empty_state_probability = 5.864319000214818e-05` 而 `train_prior = 0.43854519939188397`：
  HistGradientBoosting 把全缺失行当缺失值走默认分支，所有「先看概率再决定是否问第一题」的策略在第 0 题判阴。
- 固定序 / EIG / 动态 Greedy 全部 `mean_asks=0`，无法评估相对差异。
- 旧报告把 `asc/balanced/desc` 当作已复现的 AUC/L1/Greedy 强基线，属**过度声明**；
  强基线缺口尚未补齐，本轮不声称已复现。

**注意字段不兼容**：上表产出于 `reference_asks` / `stopped_by ∈ {asks, episodes, wall, completed}`
那一版口径；当前实现已改为 `reference_asks_theoretical` + `reference_rows_used` +
`subjects_sampled` / `subjects_used`，并新增 `predictions` 停止原因与 `partial_episodes`。
两者不可逐字段比较，也不可把旧数字迁移到新报告里。

## 4. 本轮整改（对应审查阻断一/阻断二）

### 4.1 资源额度与退出原因（阻断一）

- 新增 `Ledger`：`asks` / `episodes` / `predicted_reveals` 三类计数各自独立，
  `predicted_reveals` 另有独立上限 `max_predictions`（默认冻结为 `200000`）；
  **每个策略执行前**按剩余额度分配**完整预算** `(episodes, budget)`，剩余 ASK 不够一整条预算即放弃该方法，
  不缩短策略预算。
- **执行前预留**：`Ledger.reserve_predictions(n)` 先判断 `predicted_reveals + n` 是否超限，
  够才累加；不够直接判 `predictions` 停止并且**不构造、不预测**。因此 `cap=1` 时整块矩阵调用为 0，
  而不是先算完 16 次揭示再报超限。所有批量路径（选参前缀、固定序、固定 K）都走同一预留。
- `stopped_by ∈ {asks, episodes, wall, predictions, completed}`，且 `complete` 只在完全没有截断时为真；
  被额度跳过的策略登记在 `skipped_policies`，`val_infeasible` 只登记方法、不改全局停止原因。
- 口径：
  - `asks_used`：评估阶段真实揭示事件（含固定序/固定 K 的批量揭示）；
  - `predicted_reveals`：inner-val 选参与敏感性对照的前缀揭示，另设上限，不占 `max_asks`；
  - `reference_asks_theoretical = 90 × subjects_sampled` 与 `reference_rows_used` 单列，
    `reference_asks_counted=false`，不冒充环境 ASK；
  - `subjects_sampled`（抽样行数）与 `subjects_used`（真正执行过 episode 的行数）分开报告；
  - `partial_episodes` / `partial_asks`：被资源截断、未走完预算的 episode 及其已揭示题数，
    以 `prediction=-1`、`complete=false` 保留在 run 里，不进入任何完整指标。
- 墙钟用可注入 `clock`，在拟合前后、每方法、每受测者、每题、每次选题调用与每次有界矩阵调用前后检查；
  自适应题序生成（`_adaptive_probability_matrix`）内部同样逐受测者逐题检查，
  到点用 `WallClockExpired` 中止，**不再开启下一次调用**。拟合本身不可中断，
  是软时限的最大可超时粒度；若进入拟合前就已到期，直接返回中止报告，不新开拟合。
- 回归用例 `tests/test_limits.py`（3 类上限）、`tests/test_review_round2.py`
  （`plan` 只给完整预算、假时钟断言矩阵调用次数停止增长、逐 episode 循环到点即退）
  与 `tests/test_review_round3.py`（执行前预留、自适应内部截止、partial 计数、拟合前早退）。

### 4.2 遮蔽预测器与空状态先验（阻断二，前半）

- `masked_rows(X, y=None, *, k_grid, repeats, seed)`：fit 分区内随机保留
  `k ∈ {0,1,5,10,20,40}` 题，其余置 NaN；抽样只依赖 `X` 与 seed，**不读标签**。
- `HistGradientModel.fit` 先遮蔽再拟合；`mask_config` 写入 `params()` 与参数 hash。
- 空状态（未答任何题）一律返回 fit 集阳性率先验；`probabilities_batch` / `predict_matrix`
  对全 NaN 行同样填先验，保证单条与批量一致。

### 4.3 约束式停止选参与敏感性（阻断二，后半）

- `select_constrained`：每个方法在**自己的** inner-val 前缀矩阵上，用同一 80 组网格，
  过滤 `recall ≥ min_recall` 且 `specificity ≥ min_specificity`，再按
  `(最省题, 更高召回, 更高特异, hi, lo, thr)` 取第一个可行配置；无可行解返回
  `status="infeasible"`，由调用方登记为 `skipped`，不静默放宽、不伪造结果。
- 工作点预注册三档：`primary = 0.95/0.80`（主分析）、`secondary = 0.90/0.80`（次分析）、
  `dev = 0.80/0.80`（仅开发诊断，不追称预注册），默认 `primary`，
  实际取值写入 `config.constraints` 并由 `--workpoint` / `--min-recall` / `--min-specificity` 控制。
  同时保留自然升序 + 最大平均奖励的**共享阈值**作为消融对照（`stop_selection.shared`）。
- **更正**：先前报告里「真实 inner 256 行在 0.80/0.80 下 58 个可行配置」来自一次性开发探针，
  探针脚本与产物未入库、未留 SHA 与命令记录，**不构成可引用证据**，本报告撤回该数字；
  若需引用，必须在正式受限 run 中重新产出并附 manifest。
- `min_items=1` 敏感性：同网格同约束下单独再选一次（`stop_selection.sensitivity_min_items`），
  只作对照，不入搜索；逐步、批量与选参三处共用 `stop.decide`。

### 4.4 校准诊断（已接入烟测路径）

- 新增 `src/p3/calibration.py`：Brier、log loss、等宽可靠性分箱，可按题数分层并给边际基线。
- 已接入 `smoke.py`：每个方法复用自己的 inner-val 前缀矩阵，按题数 `0/1/5/10/20/40` 汇总，
  输出 `calibration.by_method`；另用 **fit 集阳性率的常数预测器** 单独计算
  `calibration.fit_prior_baseline`（Brier / log loss），不把「同集最优常数」冒充 fit 基线。
- 作用域标注 `calibration.scope = "inner_val_only"`：这些数字是**开发诊断**，
  同一批 inner 数据同时用于选参，不能当作外部验证证据；outer test 全程不读。
- 真实数据上的校准数字见 `DIAGNOSTIC_cc0cb90.md` 第 6 节：仍标 `inner_val_only`，
  与选参共用同一批 inner，属**开发诊断**，不是独立验证。

## 5. 已知限制（不得当作 PASS）

1. 只跑过一次 256 行、单一种子、单次拟合的受限诊断（第 3.1 节），
   没有 512 行全量烟测、没有重复运行、没有置信区间；`fixed_balanced` / `fixed_desc`
   在 0.95 召回下不可行，方法集合不齐，因此结果表不能用于方法优劣排序。
2. 强基线缺口未补齐：`fixed_asc/balanced/desc` 是简单固定序，不是 `p22` 的 AUC/L1/Greedy 排序复现。
3. `λ_FN = λ_FP = c = 1` 只是机制参数：此时 `L(s) ≤ 1` 而问一题花 1，
   一步动态 Greedy 的 `U ≤ 0` 属尺度必然，不能据此判断方法无收益。
4. 单一人群、单一数据文件、单一种子、单一 λ 配置；未做多折、未做 q 表多类校准报告。
5. 三档工作点里 `dev = 0.80/0.80` 只用于开发诊断；合成小数据上该门槛可能整体不可行
   （如实登记为 `infeasible`），单元测试用较低门槛验证机制，不代表真实门槛被放宽。
6. 计数的物理边界：`predicted_reveals` 统计的是前缀矩阵的计算揭示，不是环境逐步 ASK；
   两者不可相加当作总成本。

## 6. 未做（按派单与审查禁止项）

未训练 RL/DQN；未做正式多折；未大规模搜索；未修改 R0 定义或标签；未上传逐人资料；
未从 test 选配置；未改历史代码、结果、模型、报告；未新增前端、服务或部署；
未在放行的 256 行诊断之外追加运行、扩样或重调工作点。
