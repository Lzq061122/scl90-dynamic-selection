# Phase3 验证报告（机制层与真实层分开）

生成时间：整改第二轮，工作树 `scl90-phase3-dev`，分支 `dev/phase3-constrained-replay`，
基线 `bfc698de784e6a144a45070254388a81caa6a8d6`。

结论先行：**机制层全过（147 项）；真实层按审查顺序整改了资源额度、遮蔽预测器、
约束式选参与报告口径，真实烟测本轮未获授权、未重跑，因此不宣称 Phase3 存在学习收益。**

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

结果：**147 passed**，退出码 0。逐文件覆盖：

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
| `tests/test_limits.py` | 4 | `max_asks=1` 硬上限并报 `stopped_by="asks"`；`max_episodes=1` 报 `"episodes"`；注入假时钟报 `"wall"`；完成态 `asks_used` 等于各策略实际揭示之和（排除全答参考） |
| `tests/test_calibration.py` | 7 | Brier/log loss/可靠性分箱；按题数分层与边际基线；空输入 |
| `tests/test_stop_selection.py` | 6 | 约束下最省题；无解报 `infeasible` 不静默放宽；约束胜过原始奖励；`min_items=1` 强制至少问一题；评估次数等于网格 |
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

**本轮未运行**（审查明确不授权重跑）。上一轮结果记录如下，仅作为整改前基线：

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

## 4. 本轮整改（对应审查阻断一/阻断二）

### 4.1 资源额度与退出原因（阻断一）

- 新增 `Ledger`：`asks` / `episodes` / `predicted_reveals` 三类计数各自独立，
  **每个策略执行前**按剩余额度分配 `(episodes, prefix)`，分配失败即停后续工作。
- `stopped_by ∈ {asks, episodes, wall, completed}`，且 `complete` 只在完全没有截断时为真；
  被额度跳过的策略登记在 `skipped_policies`。
- 口径：
  - `asks_used`：评估阶段真实揭示事件（含固定序/固定 K 的批量揭示）；
  - `reference_asks = 90 × subjects_used` 单列，`reference_asks_counted=false`，不冒充环境 ASK；
  - `predicted_reveals`：inner-val 选参与敏感性对照的前缀揭示，单独报告，不占 `max_asks`。
- 墙钟用可注入 `clock`，覆盖拟合、选参、预测与回放；到点即停并记 `wall`。
- 回归用例 `tests/test_limits.py` 覆盖 `max_asks=1`、`max_episodes=1`、假时钟三种击穿。

### 4.2 遮蔽预测器与空状态先验（阻断二，前半）

- `masked_rows(X, y=None, *, k_grid, repeats, seed)`：fit 分区内随机保留
  `k ∈ {0,1,5,10,20,40}` 题，其余置 NaN；抽样只依赖 `X` 与 seed，**不读标签**。
- `HistGradientModel.fit` 先遮蔽再拟合；`mask_config` 写入 `params()` 与参数 hash。
- 空状态（未答任何题）一律返回 fit 集阳性率先验；`probabilities_batch` / `predict_matrix`
  对全 NaN 行同样填先验，保证单条与批量一致。

### 4.3 约束式停止选参与敏感性（阻断二，后半）

- `select_constrained`：每个方法在**自己的** inner-val 前缀矩阵上，用同一 80 组网格，
  过滤 `recall ≥ min_recall` 且 `specificity ≥ min_specificity`，再按
  `(mean_asks, -mean_reward)` 取最省题配置；无可行解返回 `status="infeasible"`，
  由调用方登记为 `skipped`，不静默放宽、不伪造结果。
- 预注册门槛 `STOP_MIN_RECALL = STOP_MIN_SPECIFICITY = 0.80`；同时保留
  自然升序 + 最大平均奖励的**共享阈值**作为消融对照（`stop_selection.shared`）。
- 可行性实测（开发诊断，非选参依据）：真实 inner 256 行在 0.80/0.80 下有 58 个可行配置，
  最省题者 `mean_asks ≈ 24.66`、`recall ≈ 0.872`、`specificity ≈ 0.871`。
- `min_items=1` 敏感性：同网格同约束下单独再选一次（`stop_selection.sensitivity_min_items`），
  只作对照，不入搜索。

### 4.4 校准诊断

- 新增 `src/p3/calibration.py`：Brier、log loss、等宽可靠性分箱，可按题数分层并给边际基线。
  用于定位退化是模型层还是阈值层；本轮仅提供工具与单元测试，未在真实数据上出新结论。

## 5. 已知限制（不得当作 PASS）

1. 真实烟测未在本轮重跑，第 3 节表格是整改前基线，**不能代表当前实现**。
2. 强基线缺口未补齐：`fixed_asc/balanced/desc` 是简单固定序，不是 `p22` 的 AUC/L1/Greedy 排序复现。
3. `λ_FN = λ_FP = c = 1` 只是机制参数：此时 `L(s) ≤ 1` 而问一题花 1，
   一步动态 Greedy 的 `U ≤ 0` 属尺度必然，不能据此判断方法无收益。
4. 单一人群、单一数据文件、单一种子、单一 λ 配置；未做多折、未做 q 表多类校准报告。
5. `0.80/0.80` 门槛在合成小数据上可能整体不可行（如实登记为 `infeasible`），
   单元测试用较低门槛验证机制，不代表真实门槛被放宽。

## 6. 未做（按派单与审查禁止项）

未训练 RL/DQN；未做正式多折；未大规模搜索；未修改 R0 定义或标签；未上传逐人资料；
未从 test 选配置；未改历史代码、结果、模型、报告；未新增前端、服务或部署；
未重跑真实烟测。
