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

结果：**272 passed, 3 skipped**，退出码 0。跳过的三个文件依赖 torch，只在
`phase3_policy_learning/.venv-approx` 里运行（那里 **32 passed**）；其余用例全部在全局解释器下通过。
逐文件覆盖：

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
| `tests/test_smoke.py` | 15 | 只 fit 一次、`outer_test="not_used"`、策略齐全（含三条强固定序）、80 组网格、每方法独立工作点、`min_items=1` 敏感性、额度上限、同 seed 确定、混淆基线按标签条件奖励、`order_fingerprint` 与题序生成耗时入报告、强序走同一停止器与预算、强序不可用时登记而不崩溃 |
| `tests/test_scripts.py` | 12 | 五个 CLI 入口的退出码与产物；`--expect-sha256` 不符时退出码 1 且不写报告；q 诊断只输出 `random_mask` 聚合指标；`smoke_baselines.py` 在剔除 `PYTHONPATH` 的干净子进程里也能导入（曾漏加 `p22` 等路径而启动即退）；配对分析对拍通过才写结果、对拍失败退出码 1 且不写 |
| `tests/test_paired.py` | 12 | 证据读取拒绝重复/缺字段 ID；组作为抽样单位（组内记录一起进出）；常数差与全零差的已知结果；同 seed 确定性；缺类 draw 记 `draws_invalid` 且区间为 `NA` 而非 0；混合标签组不拆分并标 `stratified=false`；个体级只作敏感性；输入文件哈希前后不变；全样本缺类时指标为 `NA` |
| `tests/test_bounded_run.py` | 2 | 进程级超时包装：长命令到点被终止并记 `timed_out=true`、`exit_code=124`；快命令不误报 |
| `tests/test_report_fields.py` | 4 | 结果表字段：`role` 区分五主比较与辅助、`n_subjects`、`median/p95`、`tp/fn/tn/fp`、`zero_ask_rate`、`hit_budget_rate` 与 `constraints` 一致 |
| `tests/test_q_independence.py` | 10 | 独立题在无关作答后保持自身边际（连乘旧版复现 0.9411758 的反例被击穿）；无已答=边际；完全关联塌缩到观测值；矛盾作答仍归一；top-3 平均与 `conditioning_items` 一致；0 与未答不同；稀疏表无 NaN/负权重；`q_matrix` 已答行清零 |
| `tests/test_strong_orders.py` | 14 | 三条强序覆盖 1..n 唯一、同 seed 确定、与 `p22` 三条例程逐位对齐、Greedy 前 k 来自贪心其余按 fit AUC 补齐、组不跨折、改 fit 外数据不影响、指纹随 seed/行数/贪心深度变、指纹含 p22/p3 源码 SHA 与 fit 行号哈希（内容相同而行号不同即不同指纹）、折内单类时该序不可用（默认抛错，允许跳过则只保留可用序） |
| `tests/test_q_diagnostics.py` | 10 | 探针确定且只依赖 shape 与 seed、目标不在已答集、n=0 用边际、手算 log loss/Brier、配对差等于均值差、分层计数守恒、`scope` 可标注策略路径、空清单零计数、重复状态只计 `n_unique_states` 且 `independent_units="subject"` |
| `tests/test_evidence_replay.py` | 6 | 取证重放导出两方法逐人证据（ID 唯一、两条路径 `complete` 一致、`asks` 不超预算）；模型哈希不符即停且不写证据；题序指纹不符即停；聚合对拍不符即停；输出目录已存在则拒绝（退出码 2）；数据 SHA 不符则拒绝（退出码 2） |
| `tests/test_evidence_export.py` | 5 | 证据目录创建且拒绝覆盖；模型/划分/题序/停止器在策略运行前落盘且可加载；逐人行能重建报告里的 `tp/fn/tn/fp` 与 `total_asks`；开关打开与关闭的 `results`/`limits`/`stop_selection` 逐字段相同；`paired_input.json` 能被 `paired.load_evidence` 读取且与报告聚合一致 |
| `tests/test_toy.py` | 11 | 两任务联合分布归一；XOR 标签=两位奇偶；精确最优 −0.02/−0.01 与一步风险 Greedy −0.21/−0.01 手算对拍；XOR 差距 .19、控制任务差距 0；环境奖励/终止/重复 ASK/题量屏蔽；置换保分布、预设置换互不相同且非恒等；3 seed 学习者错误率 0 且 regret ≤ .005 |
| `tests/test_toy_script.py` | 4 | 脚本写出 `report.json` 与 `q_tables.json` 且 ASK 不超上限；目录已存在即拒绝；episode 总数超冻结上限即拒绝；干净子进程（剔除 `PYTHONPATH`）可运行 |
| `tests/test_approx.py` | 6 | 180 维编码；0 分与未答编码不同；分值 /4；ASK 掩码屏蔽已答项与预算之后的题；探针只放行三题；`Budget` 先到停且不重置 |
| `tests/test_approx_net.py`（需 torch） | 10 | 非法动作 Q=1e6 也不可选；terminal 不 bootstrap；只有执行动作获得 target；target 无梯度；checkpoint 往返后输出与动作一致；一次更新改变被训练输出且参数有限；隐藏后缀不影响动作；评估不更新；预算阻断更新；target 按间隔同步 |
| `tests/test_approx_probe.py`（需 torch） | 3 | `--real-input` 拒绝；输出目录已存在即拒绝；报告结构、四项检查、预算不超上限、checkpoint 存在 |
| `tests/test_real_adapter.py` | 8 | 1-based 题号与 0-based 动作只在适配处转换、STOP 90/91 不是第 91/92 题；前 16 条 3 题、后 16 条 40 题的计划；交替 POS/NEG；两套 λ 的终止奖励手算；0 分与未答在编码上不同；episodes/ASK/transition/gradient 四道上限各自生效；`FrozenLearner` 把学习调用变成错误 |
| `tests/test_real_adapter_check.py`（需 torch） | 8 | 合同参数缺项即退出码 2；`--seed/--subjects/--budget/--max-asks/--max-transitions/--wall-seconds` 任一超出冻结值即拒绝且不建目录；缺输入/目录已存在/数据 SHA 不符/Source-report 身份不符分别退出；完整回放 32 episode、688 ASK、0 更新 0 梯度 0 转移、指纹前后一致 |
| `tests/test_real_protocol.py` | 5 | 两候选各自 5,000 episode / 200,000 ASK / 205,000 transition / 25,000 update，合计等于共享信封；候选共享冻结网络与两套 λ；单候选超信封即 `ProtocolError`；`training_authorized=true` 被拒；资产清单区分 present/missing/not_applicable |
| `tests/test_real_protocol_script.py` | 3 | prepare-only CLI 写出协议与清单（`executed.training=false`、`gradient_updates=0`）；已存在文件与缺失目录拒绝；干净子进程 `--help` 可运行 |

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

### 4.5 强固定题序与 q 修正（本轮，仅代码与合成验收）

- `src/p3/strong_orders.py`：`orders_for_fit` 直接把 fit 分区交给 `p22.orders` 的
  `rank_items_by_auc` / `l1_order_train_cv` / `greedy_order_inner`，参数沿用 `p22.config`
  （`L1_CS`、`N_FOLDS=5`、`GREEDY_INNER_VAL_FRAC=0.20`、贪心 40 步），返回 1-based 全排列；
  折内单类时该序不可用（默认抛 `OrderUnavailable`，烟测允许跳过并登记）。
- 烟测新策略 `fixed_auc` / `fixed_l1` / `fixed_greedy` 复用同一预测器、同一 `q`、同一停止器、
  同一预算与工作点，只改变提问顺序；报告新增 `config.order_fingerprint`、`config.greedy_steps`、
  `limits.order_generation_seconds`。
- `src/p3/assoc.py` 的 `q_for` 改为 p2 语义（互信息取至多 3 个已答项、条件分布算术平均再归一）；
  旧连乘实现保留为 `q_for_product`，`test_q_independence.py` 用它复现 0.9411758 的反例并证明已击穿。
- `src/p3/q_diagnostics.py` + `scripts/q_diagnostics.py`：随机 mask 探针、多类 log loss/Brier、
  可靠性分箱、与 fit 边际的配对差，按已答题数/目标题/罕见度分层；输出不含逐人答卷。
- 资源：强序生成是 LR/CV/贪心成本，单列计时；15 个策略时 512 行必然超过 5,000 episode 上限，
  正式对照前需先裁剪或重新报备额度。
- 缓存指纹 `orders_fingerprint_detail` 记录 fit 内容哈希、`fit_index_sha256`（行号，防止把别的种子的
  order 当同一次 fit 复用）、`p22_source_sha256`（`orders.py` + `config.py`）、`p3_source_sha256`；
  算法版本串 `p22.orders/auc+l1+greedy/1`。真实数据上的指纹值见 `DIAGNOSTIC_1e338b9.md`。
- 强序生成的计算量级（真实 8.5k 行、40 步）：AUC 1 次全特征打分；L1 = 4C×5 折 + 全量 = 21 次 LR；
  固定 Greedy ≈ 40 × 平均 70 ≈ 2,800 次 LR（每次 1–40 特征）。这是三条强序中最重的一项，
  须与 `max_predictions` 分开预留。
- q 诊断的 `overall` 另报 `n_unique_states` / `n_subjects` / `independent_units="subject"`：
  重复作答模式产生的相同状态不当作独立人群。

## 4.6 执行包装与放行后的真实运行（`83f6832`）

对应审查裁定 `reviews/REVIEW_1cc05a1_NEXT_RUN.md`。本轮代码改动只服务于"把成本管住"和
"把成本记清"，不改变任何策略算法或停止语义：

- `scripts/run_bounded.py`：整次进程由**外层可终止进程**监管（`subprocess` + 超时杀进程树），
  这样强序的 2,841 次 LR 拟合也落在 7,200 s 之内，不再被当作"单次不可中断拟合"豁免。
- `src/p3/strong_orders.py`：`orders_for_fit_with_stats` 通过临时替换 `p22_orders.LogisticRegression`
  实测计数（不改 p22 源码），报告 `l1_lr_fits` / `greedy_lr_fits` / `lr_fits` / `lr_fits_upper_bound`
  与分项耗时。
- `src/p3/smoke.py`：结果行新增 `role`、`n_subjects`、`median_asks`、`p95_asks`、`tp/fn/tn/fp`、
  `zero_ask_rate`、`hit_budget_rate`；`config` 写 `order_fingerprint_detail`，`limits` 写强序计数。
- 执行字节为 `83f6832`（`1e338b9` 加 smoke CLI 的 `p22` 路径修复——独立进程不继承 pytest 的
  `sys.path`，首次启动即 `ModuleNotFoundError`；失败记录留在 `outputs/smoke-1e338b9/bound.prestart-import-failure.json`）。
- 实测（256 行，`primary` 0.95/0.80）：进程 4,409.59 s 未超时，`stopped_by=completed`，
  3,072 episodes、37,094 ASK、148,480 预计算揭示、LR 拟合 **2,841**（与上界相等）、
  强序生成 24.00 s。五条主比较中只有 `eig` 同时满足 AND（召回 0.9500 恰等阈值、特异 0.8162），
  `dynamic_greedy` 在 inner 无可行配置（`val_infeasible`），其余三条各缺一项。
  完整表与边界见 `phase3_policy_learning/DIAGNOSTIC_1e338b9.md`，本报告不重复。

## 4.7 配对区间分析：事实边界（未产生真实区间）

对应裁定 `reviews/REVIEW_eda3947_PAIRED_SCOPE.md`（`bb4c45e`）。先核对原运行产物：

- `outputs/smoke-1e338b9/` 只有 `report.json`（178,750 B，`results` 为每策略一行聚合）、
  `results.csv`（13 行）、`bound.json`、首次 import 失败记录；无 `.pkl`/`.npy`/模型/前缀概率缓存。
- `save_model` 只在 `src/p3/cache.py` 定义，**没有任何脚本调用**；`model_params_hash` 是哈希，
  不是可加载对象。
- `calibration` 只存分层聚合，不含逐人概率。

因此逐人向量与模型**均未落盘**，按裁定第 4 节属于「均未保存 → 交付缺口」，
不重新 fit 冒充原产物、不用聚合表反推配对。缺口与证据收集方案见
`phase3_policy_learning/EVIDENCE_GAP_eda3947.md`。

本轮交付的是**后处理工具**（未在真实数据上产生区间）：
`src/p3/paired.py`（组级分层 bootstrap、对拍、无效 draw 计数、个体级敏感性）与
`scripts/paired_analysis.py`（对拍失败退出码 1、输出只含聚合），配套 14 项测试。
工具在合成证据上验证；真实 2,000 draw 等待逐人证据与单独放行。

逐人证据的补齐路径已由 `reviews/DECISION_82377a1_EVIDENCE_REFIT.md`（`ac79ede`）授权：
仅允许一次明确标注的取证性 `HGB` 重新拟合，随后重放 `eig` 与 `fixed_auc` 两人。
实现为 `scripts/evidence_replay.py`，冻结字段只从原报告读取，`HGB.fit ≤ 1`、`LR.fit = 0`，
模型哈希 / 题序指纹 / 两组聚合任一不符即停。执行记录见 4.8 节。

## 4.8 取证性重放与配对区间（`b07e557`）

按 `reviews/DECISION_82377a1_EVIDENCE_REFIT.md`（`ac79ede`）执行一次、且只执行一次：

- 重放脚本 `scripts/evidence_replay.py`，全部冻结字段（train seed、模型参数、遮蔽配置、
  p₊/p₋、两人工作点、模型哈希、题序指纹）只从 `outputs/smoke-1e338b9/report.json` 读取；
- `HGB.fit = 1`、`LR.fit = 0`、无 inner 重扫、无阈值重选；
- 模型与逐人证据在任何聚合之前落盘，标注「新取证产物，非原运行产物」。

对拍结果全部精确通过：模型哈希 `94166ad1…0aa6`、题序指纹 `cd867dd9…ed45`、
`eig` 114/6/111/25（1431 题）、`fixed_auc` 117/3/105/31（1405 题）、
各 256 条完整轨迹、0 partial。资源：episodes 512、环境 ASK 2836、前缀揭示 10240、
耗时 408.39 s（外层 900 s 未触发）。执行提交 `b07e557`、工作树干净，
算法来源 `83f6832` 与执行提交在 manifest 中分开记录。
`b07e557` 后来因叠加审查方裁定 `ac79ede` 而变为 `de3ca9a`（仅父提交不同，
`evidence_replay.py` 字节哈希同为 `5800ac51…c37b`），manifest 保留的是执行当时的 SHA。

随后 `scripts/paired_analysis.py` 跑 2000 / 2000 个有效 draw（seed `20261031`，
组级按标签分层，0.14 s）：

| 指标（`eig` − `fixed_auc`） | 点估计 | 95% 区间 |
| --- | --- | --- |
| 平均题数 | +0.1016 | [−0.9025, +1.0234] |
| 召回 | −0.0250 | [−0.0667, +0.0083] |
| 特异度 | +0.0441 | [0.0, +0.0882] |

三个区间全部跨过或触到 0，因此**当前条件性事后分析未显示可明确归因的优势**；
区间仍容许有意义的正负差异，证据不足以确定方向。不能据此说两者相同或等效，
也不能说真实差异只是噪声——本研究没有预设等效/非劣界并做相应检验。
点估计的取舍方向（召回略低、特异略高、题数略多）与第 3.1 节一致，但方向一致不是确认。
完整口径、复现命令与局限见 `phase3_policy_learning/DIAGNOSTIC_PAIRED_b07e557.md`。

必须单独指出：本次 256 个受测者恰好分属 256 个作答模式组（组大小恒为 1），
组级重采样在这批样本上**退化为个体级**，不能按组级口径夸大方差保守性。

## 4.9 第二轮前的证据导出开关（默认关闭）

`src/p3/evidence.py` + `run_smoke(..., evidence_dir=...)`：拟合后立刻写 `model.pkl`
（含先验/参数/哈希），策略运行前写 `meta.json`（划分索引与 SHA、模式组与全零落点、
题序及 SHA、每方法停止器与可行性、q 版本），随后按方法追加 `per_person.jsonl`，
结束时生成 `paired.py` 可读的 `paired_input.json`。目录已存在即拒绝。

开关只加文件、不改计算：测试逐字段比对打开与关闭的 `results`/`limits`/`stop_selection`，
并用逐人行重建报告里的 `tp/fn/tn/fp` 与 `total_asks`。这样第二划分不需要再取证重训。

## 4.10 第二划分稳定性检查（`720eb35`，seed 20261031）

按 `reviews/REVIEW_685630f_SECOND_SPLIT.md`（`e58b485`）执行一次冻结的第二划分检查：
256 行、primary .95/.80、15 方法、一次拟合、episode 2,560、ASK 32,191、前缀揭示 138,240、
外层 2998 s（上限 7200）、`stopped_by=completed`、partial 0。

先跑的 q 预检（1,536 probe / 256 人，HGB.fit=0）：log loss 0.7680 vs 边际 0.9318、
Brier 0.4100 vs 0.4870，两项都优于基线，未出现非法概率，主 run 放行。

主结果的关键不是名次而是**可行性漂移**：

| 主方法 | inner 可行配置（80 组） | outer 平均题数 / 召回 / 特异 |
| --- | --- | --- |
| `fixed_auc` | 19 | 8.67 / .9492 / .7609 |
| `fixed_l1` | 20 | 10.97 / .9492 / .8841 |
| `fixed_greedy` | 31 | 6.11 / .9492 / .7971 |
| `eig` | **0** | 未产出 |
| `dynamic_greedy` | **0** | 未产出 |

`fixed_asc` / `fixed_balanced` / `fixed_desc` 在新 inner 上同样不可行。第一划分里 `eig` 可行、
`fixed_asc` 可行，第二划分两者都不可行——同一个 0.95/0.80 工作点给出不同可行集合。
因 `eig` 不可行，本轮**不生成**配对区间（配对差标 NA），`paired_input.json` 未写。

第二 eval 与第一 eval 重叠 8 人、与第一 fit 重叠 135 人；两次 256 人都由单例组构成，
不能相加成 512 个独立受测者。完整口径见 `phase3_policy_learning/DIAGNOSTIC_SECOND_SPLIT.md`。

## 4.11 合成任务上的最小长期价值学习（`toy.py`，不读真实数据）

冻结范围见 `reviews/CLOSEOUT_00e77f4_SYNTHETIC_VALUE_SCOPE.md`。两个任务、固定 toy 奖励
（ASK −0.01、错判 −1、正确 0、γ=1、terminal 不 bootstrap）、最多 3 次 ASK、表格 Q-learning、
ε=0.1、学习率 1/访问次数、初始 Q=0。**精确递归与一步风险 Greedy 只作独立参照**，不参与训练、
不初始化 Q、不用于选动作。

先由精确工具独立确认两个手算值（有测试锁定）：

| 任务 | 精确最优 | 一步风险 Greedy | 差距 |
| --- | --- | --- | --- |
| 信息协同（XOR） | −0.02 | −0.21 | 0.19 |
| 简单控制 | −0.01 | −0.01 | 0 |

XOR 的一步策略只能问 Z（−0.01）后按 .8 概率判，留下 20% 错判（−0.20）；问 A 或 B 的一步增益为负，
所以短视规则停在那里。精确解问 A、B 两题即可确定奇偶。

三个预置 seed、每 (seed, 任务) 10,000 episode，合计 60,000 episode / 89,706 ASK，0.52 s：

| seed | 置换 | XOR 值 / 精确 / 一步 | 控制值 / 精确 / 一步 | 错误率 | regret |
| --- | --- | --- | --- | --- | --- |
| 0 | (2,3,1) | −0.0200 / −0.0200 / −0.2100 | −0.0100 / −0.0100 / −0.0100 | 0 | 0 |
| 1 | (3,1,2) | −0.0200 / −0.0200 / −0.2100 | −0.0100 / −0.0100 / −0.0100 | 0 | 0 |
| 2 | (1,3,2) | −0.0200 / −0.0200 / −0.2100 | −0.0100 / −0.0100 / −0.0100 | 0 | 0 |

三种置换都非恒等，所以"先问第一、二题"的硬编码在 XOR 上不可能直接得分。冻结策略是按已知联合分布
**精确**评估的（不是抽样），错误率与成本都等于精确最优；Q 表（81 行/格）与每 seed 明细已落盘。

这只证明**该实现能在已知小任务上从经验学到长期价值**：不证明泛化、不证明 SCL-90 上存在多步收益、
不证明满足 .95/.80 工作点。toy 的一步 Greedy 允许"一步收益 ≤0 就停止"，与本项目真实路径
"共享 S3 停止器、不因 U≤0 另获停止权"不是同一系统，两者的数值不可互相移植。

**执行总账更正**：上表是单个批次的数字。实际跑了两次完整批次（`outputs/toy-value-run2`
与 `outputs/toy-value-a29c49b`），合计 **120,000 episode / 179,412 训练 ASK**，
超出"一批 60,000 episode"的授权范围。第二次虽是确定性重复，仍如实计入预算；
不撤销数值、不重跑掩盖，两份产物都保留。后续预算须覆盖预验、调试、提交后复跑与失败尝试，
不能按输出目录各自重新获得额度。

## 4.12 90 题函数近似入口与受限合成探针（`approx.py`，不读真实答卷）

按 `reviews/REVIEW_a881aaf_REAL_LEARNING_DRAFT.md`（`b8c9a53`）第 7 节，本轮只做入口与机制探针。

- 入口：状态 180 维 `[mask(90), masked_score(90)/4]`；动作 92 = 90 ASK + STOP_POS + STOP_NEG；
  网络 180→64 ReLU→92，online/target 同构；平方损失、Adam `lr=1e-3`、batch 64、replay 20,000、
  每 4 个转移一次梯度、target 每 500 次同步、ε 由 1 线性降到 .1。
- 三条语义写死在实现里：只对实际执行的动作算 TD；next max 只在合法动作中取且 terminal 不 bootstrap；
  非法动作进不了候选。
- 后端在任务独立环境验证：`phase3_policy_learning/.venv-approx`（`torch 2.15.0+cpu`、`numpy 2.5.4`、
  `pytest 9.2.0`）；全局解释器仍无 torch，因此主套件跳过两个 torch 文件。
- 探针（只跑一次）：4,998 episode、6,192 ASK、2,706 次梯度、3.75 s，未触发任何上限；
  四项入口检查（0 分 vs 未答、非法动作、checkpoint 往返、target 无梯度）全部通过。
  每格 Q 值有限，checkpoint 全部落盘。
- 边界：探针把 toy 三题填进 90 题、屏蔽其余 87 个 ASK，只证明接口与数值路径可用；
  **不证明**小预算下学到近最优，也不构成真实数据上的任何结论。`--real-input` 默认拒绝。

详见 `APPROX_ENTRY_b8c9a53.md`。

## 4.13 真实适配器接线与唯一一次零更新回放（`d477337`）

按 `reviews/ACTIVE_DISPATCH_REAL_ADAPTER.md`（`1c88921`）执行。该派单只放行**一次**零梯度真实回放，
真实神经训练、HGB.fit、LR.fit、inner 选参、新 outer 评价均未授权。

实现位置：`src/p3/real_adapter.py`（动作/题号转换、四道预算、交替停止脚本、`FrozenLearner`）、
`src/p3/real_protocol.py`（两候选 prepare-only 信封、资产清单）、
`scripts/real_adapter_check.py`（零更新回放入口）、`scripts/real_protocol.py`（prepare-only 入口）。

唯一一次完成的回放（`phase3_policy_learning/outputs/real-adapter-check-d477337/`）：

```powershell
phase3_policy_learning\scripts\run_bounded.py --timeout 300 --out bound.json -- `
  .venv-approx\Scripts\python.exe phase3_policy_learning/scripts/real_adapter_check.py `
  --data <analysis_ready.csv> --meta outputs/second-split/evidence/meta.json `
  --source-report outputs/second-split/report.json `
  --expect-sha256 0889d014bc969eb8030ff4c30fa3088c304d402c7e8426a20db9f89929ea1f0c `
  --seed 20261103 --subjects 32 --budget 40 --max-asks 1280 --max-transitions 1312 `
  --wall-seconds 300 --out outputs/real-adapter-check-d477337
```

- 外层 `exit=0`、`elapsed=4.436 s`（脚本自报 1.974 s），未触发 300 s 时限。
- 资源：episodes 32、ASK **688**、transitions 0、gradients 0、updates 0、target syncs 0、replay 0、
  `forbidden_calls=0`；`stopped_by="episodes"`（跑满冻结条数，属完成而非截断）。
- 参数指纹前后逐位一致（`598dc84a…ade`），优化器状态为空。
- 初始化检查点已落盘：`agent.pt` 144,461 B、`sha256=2f215fb8…c42fe`、`target == online` 为真；
  加载后权重指纹与回放前一致，对新状态给出与同 seed 新网络相同的 Q 值（测试覆盖）。
- 24 项 `checks` 全真：数据/元数据/来源报告身份三方一致、fit 行数与 `fit_index_sha256` 对齐、
  先验对齐、`BALANCED_ORDER` 头部对齐、32 条互不相同、ASK 计数等于计划、
  两套 λ 的终止奖励与独立重算 `max_abs_reward_delta = 0.0`、记录全部 complete。
- 脚本化动作（交替 POS/NEG）下的混淆计数：`tp=7, fn=5, fp=9, tn=11`（12 正 / 20 负）。
  这是接线结果，**不是策略质量**：动作由位置决定，与模型输出无关。

首启失败已登记（不掩盖）：`d044f00` 的一次尝试在**身份核对阶段**因代码误把
`split.fit` 当作嵌套字典而崩溃（`AttributeError: 'int' object has no attribute 'get'`），
`exit=1`、耗时 1.975 s、**0 episode / 0 ASK / 未创建输出目录**；修正为读 `manifest.fit_index_sha256`
与 `manifest.fit_rows` 后重跑一次。该失败记录保留在
`outputs/real-adapter-check-d044f00/bound.json`。

执行总账（两次完整回放）：第 1 次在 `57b570e`（rebase 前 `1672892`）完成，32 episode / 688 ASK、
检查全真，但**未保存 `agent.pt`**（派单 C 节要求）；补齐持久化后在 `d477337` 重跑一次，
同样 32 episode / 688 ASK、参数指纹与混淆计数逐字段相同。合计 64 episode / 1,376 ASK / 0 更新，
未扩额、未改冻结参数；第 2 次是为补齐缺失产物，不是新增授权。

资产清单（`outputs/real-protocol-80770d9/protocol.json`）：6 项 present（`report.json`、`results.csv`、
`evidence/meta.json`、`evidence/model.pkl`、`evidence/per_person.jsonl`、`evidence/summary.json`，各带 SHA）；
`q_diagnostics` 与 5 条 infeasible 策略（`fixed_asc/fixed_balanced/fixed_desc/eig/dynamic_greedy`）
记 `not_applicable`，未为难看的清单补训练或改工作点。

两候选 prepare-only 配置：各 5,000 episode / 200,000 ASK / 205,000 transition / 25,000 update，
合计 10,000 / 400,000 / 410,000 / 50,000；`training_authorized=false`、
`status="pending approval; not executable"`。布局与优化参数与 4.12 节一致，两候选只差 λ（(40,10) 与 (80,10)）。

详见 `REAL_ADAPTER_DELIVERY_1672892.md`。

## 5. 已知限制（不得当作 PASS）

1. 只跑过一次 256 行、单一种子、单次拟合的受限诊断（第 3.1 节与 4.6 节），
   没有 512 行全量烟测、没有重复运行；`fixed_balanced` / `fixed_desc` /
   `dynamic_greedy` 在 0.95 召回下不可行，方法集合不齐，因此结果表不能用于方法优劣排序。
   第 4.8 节的配对区间只覆盖 `eig` 与 `fixed_auc` 两人，且只重采样评估抽样。
2. 强基线已补到**代码层并在真实数据上运行过一次**：`fixed_auc` / `fixed_l1` / `fixed_greedy`
   复用 `p22.orders` 在 fit 分区生成题序，与 p22 逐位对齐有合成测试；但只有一次 256 行、
   单一工作点，不能据此称"最强基线已复现"。`fixed_asc/balanced/desc` 依旧只是简单序。
3. `q(k|s,j)` 已由连乘改为 p2 的两两条件平均（独立题不再被重复强化），EIG 与动态 Greedy 共用；
   随机 mask 诊断已在真实 inner 上运行一次（Brier 0.3802 vs 边际 0.4475，log loss 0.7180 vs 0.8510），
   但第 3.1 节旧表仍由旧 q 产出，不可与新版混比；策略路径上的条件分布质量只作 inner 开发诊断。
4. `λ_FN = λ_FP = c = 1` 只是机制参数：此时 `L(s) ≤ 1` 而问一题花 1，
   一步动态 Greedy 的 `U ≤ 0` 属尺度必然，不能据此判断方法无收益。
5. 单一人群、单一数据文件、单一种子、单一 λ 配置；未做多折。
6. 三档工作点里 `dev = 0.80/0.80` 只用于开发诊断；合成小数据上该门槛可能整体不可行
   （如实登记为 `infeasible`），单元测试用较低门槛验证机制，不代表真实门槛被放宽。
7. 计数的物理边界：`predicted_reveals` 统计的是前缀矩阵的计算揭示，不是环境逐步 ASK；
   两者不可相加当作总成本。强序生成（LR/CV/贪心）是第三类成本，单列在
   `limits.order_generation_seconds`，既不是 ASK 也不是前缀揭示。
8. 策略数从 12 增至 15 后，512 行 × 15 = 7,680 episodes 超过 5,000 上限，**必然截断**；
   正式对照前必须先裁剪策略或重新报备 episode 额度，不能沿用旧额度直接跑。
9. EIG 与 fixed_auc 的配对区间已由一次取证性重放产生（第 4.8 节），但三项区间
   （平均题数、召回、特异）都跨过或触到 0，因此这批数据未显示可明确归因的优势；
   区间仍容许有意义的正负差异，证据不足以确定方向（非显著不等于等效）。
   该重放仍是一次拟合、单一种子，且 256 人分属 256 个组，组级口径未实际生效。
10. 第二划分下 `eig` 与 `dynamic_greedy` 在 0.95/0.80 上 **infeasible**，`fixed_asc` 亦然，
   因此第二划分没有配对区间，也没有可比的 EIG 行。可行集合随划分变化这一事实本身
   就是稳定性风险，不能用第一划分的可行集合代表系统配置。
11. 第 4.11 节的合成学习只覆盖 3 个预置 seed、两个三题任务、固定 toy 奖励与 10,000 episode/格。
    它证明的是"表格 Q-learning 在该小任务上能从经验学到精确最优"，既不证明泛化到更长视野、
    也不证明 SCL-90 存在可学的多步价值；真实数据上的学习预算尚未放行。
    该节的"一步 Greedy"允许在一步收益 ≤0 时停止，与真实路径的共享 S3 停止器不是同一系统。
12. 第 4.12 节的函数近似入口**只到机制层**：没有真实数据接入层、没有奖励尺度接线、
    只验证 CPU 单进程，探针也未达到一次 target 同步（同步路径由单元测试覆盖）。
    5,000 episode 的探针不评估策略质量；"网络 loss 下降"或"训练 reward 高"都不能当作量表证据。
13. 第 4.13 节的零更新回放只证明**接线与执行纪律**：32 条轨迹的动作由位置脚本决定，
    混淆计数与奖励与之对应，与网络输出无关；它既不证明该网络在本任务上可学到有用策略，
    也不构成任何真实学习效果结论。两候选真实训练的预算只是 prepare-only 信封，
    尚未获批；`scripts/approx_probe.py --real-input` 仍默认拒绝。
    回放发生过一次前置失败（`d044f00`，身份核对阶段崩溃、0 ASK），已如实登记，未用重试掩盖。

## 6. 未做（按派单与审查禁止项）

未训练 RL/DQN；未做正式多折；未大规模搜索；未修改 R0 定义或标签；未上传逐人资料；
未从 test 选配置；未改历史代码、结果、模型、报告；未新增前端、服务或部署；
未在放行的 256 行诊断之外追加运行、扩样或重调工作点。
本轮已执行的运行，全部来自单独裁定：`83f6832` 的一次 q 诊断与一次 256 行主对照、
`b07e557` 的一次取证性重放与一次 2,000 draw 配对、`720eb35` 的一次第二划分检查、
`a881aaf` 的两次合并批合成表格学习（总账见 4.11 节）、`b8c9a53` 的一次受限合成探针
（仅 toy 三题嵌入 90 题，未读答卷）、`57b570e`（rebase 前 `1672892`）的一次零梯度真实回放
（32 episode / 688 ASK / 0 更新）。
没有扩到 512 行、没有多折、没有第三 seed、没有按结果回调配置；
**没有在真实答卷上训练任何函数近似策略**；
`smoke-cc0cb90/`、`smoke-1e338b9/` 等旧产物目录保留未覆盖。
唯一的例外是收口裁定（`reviews/CLOSEOUT_00e77f4_SYNTHETIC_VALUE_SCOPE.md`）单列放行的
**纯合成**表格 Q-learning 批次（3 seed / 60,000 episode / 89,706 ASK / 0.52 s），
它不读 `analysis_ready.csv`，也不构成 SCL-90 证据。
