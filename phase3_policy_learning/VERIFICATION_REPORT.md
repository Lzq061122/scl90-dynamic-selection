# Phase3 验证报告（机制与真实烟测分开）

生成时间：本轮工作树 `scl90-phase3-dev`，分支 `dev/phase3-constrained-replay`，基线
`bfc698de784e6a144a45070254388a81caa6a8d6`。

结论先行：**机制层全过；真实层完成了受限烟测（管线可运行、上限与分区纪律被遵守），
但共同预测器在「未回答任何题」时输出退化，导致停止器阈值选择落在 0 题停止上。
本报告不宣称 Phase3 存在学习收益。**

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
→ 退出码 **0**，`hard_failures: []`，`outputs/synthetic.json`。

## 1. 机制层（已运行）

命令：

```powershell
$env:PYTHONPATH="src;phase2_cost_sensitive/src;phase2_1_stop_audit/src;phase2_2_fair_baseline/src;phase3_policy_learning/src"
python -m pytest -q phase3_policy_learning/tests
```

结果：**123 passed**，退出码 0。逐文件覆盖：

| 文件 | 用例 | 覆盖的验收条目 |
| --- | --- | --- |
| `tests/test_env.py` | 19 | 0 分 vs 未答；ASK 只改一位且费用 1；bool/小数/字符串/负数/越界/重复/terminal 后拒绝且状态不变；`B=0/1/40/90`（含 `DEFAULT_BUDGET=40` 且第 41 次 ASK 被屏蔽）；最后一题后必须显式 STOP；外部数组不被污染；STOP 条件惩罚；0 题停止 |
| `tests/test_scoring.py` | 10 | R0 与 `scl90ml.data.compute_r0_labels` 逐位对拍（400 份随机答卷）；total=70、pst 43 vs 44、因子和等于题数边界；附加 7 题只进 total/pst；混淆矩阵与 NA 语义 |
| `tests/test_stop.py` | 9 | 预算优先；`p` 恰等 `hi/lo/thr`；预算点同时跨阈值；0 题停止；与 p21 `StopRule(mode="S3")` 全概率网格逐点对拍；与 `apply_stop` 批量对拍 |
| `tests/test_runner.py` | 7 | 逐步执行、每步收费、终止原因记录、即时预测 |
| `tests/test_assoc.py` | 6 | q 表归一、已答条件、未答不泄漏、边际与联合一致性 |
| `tests/test_greedy.py` | 7 | 每步重算 L/U、期望损失按 q 加权、并列取最小题号、`U ≤ 0` 不获停止权 |
| `tests/test_eig.py` | 5 | 熵、期望信息增益、并列取最小 |
| `tests/test_model_cache.py` | 11 | 概率界、批量一致、确定性、改评估标签不改参数 hash 与预测、缓存往返、指纹不符拒绝、指纹敏感度 |
| `tests/test_exact.py` | 9 | 2–4 题穷举与递归最优值精确对拍；`γ=1`、terminal bootstrap=0；XOR 协同任务上一步 Greedy 与长期最优分离；Greedy 不因 `U ≤ 0` 停止 |
| `tests/test_split.py` | 6 | 四块互斥且覆盖全体、无组跨集合、inner 只从 train 切出、确定性 |
| `tests/test_leakage.py` | 5 | 同可见前缀不同隐藏后缀/标签 → 概率、EIG、Greedy、ASK 奖励、reset 状态完全相同；state 不含行号/哈希 |
| `tests/test_audit.py` | 10 | schema、缺列、越界、R0 对拍、SHA 不符即失败、JSON 可序列化 |
| `tests/test_smoke.py` | 11 | 只 fit 一次、`outer_test="not_used"`、9 个策略齐全、80 组停止网格、额度上限、同 seed 确定、混淆基线按标签条件奖励、诊断字段 |
| `tests/test_scripts.py` | 8 | 三个 CLI 入口的退出码与产物；`--expect-sha256` 不符时退出码 1 且不写报告 |

未纳入本轮的子项（如实记录）：B 文档提到的 q 表分层校准（多类 log loss / Brier / 校准曲线）
不在本单验收范围内，本轮未跑。

## 2. 真实数据只读审计（已运行）

```powershell
python phase3_policy_learning/scripts/audit_data.py --data <analysis_ready.csv> --out phase3_policy_learning/outputs/audit --expect-sha256 0889d014bc969eb8030ff4c30fa3088c304d402c7e8426a20db9f89929ea1f0c
```

退出码 **0**，`hard_failures: []`，`outputs/audit.json`：

| 项 | 值 |
| --- | --- |
| 行 / 列 / 题 | 14,371 / 122 / 90 |
| R0 阳性 / 阴性 / 阳性率 | 6,302 / 8,069 / 0.4385220235195881 |
| R0 两种算法对拍 | `mismatch_vs_reference = 0` |
| 越界作答 | 0 行 |
| 唯一答卷模式 / 重复记录 | 13,280 / 1,091 |
| split fit / inner_val / outer_val / outer_test | 8,551 / 1,509 / 2,156 / 2,155 |
| 各块阳性率 | 0.43855 / 0.43870 / 0.43831 / 0.43852 |

口径说明：本目录的「重复记录」按**答卷模式相同**计数（14,371 − 13,280 = 1,091），
与早期按「完全同行分组」得到的 1,123 组 / 1,203 条不是同一口径，不冲突。

## 3. 真实受限烟测（已运行）

```powershell
python phase3_policy_learning/scripts/smoke_baselines.py --data <analysis_ready.csv> --seed 20261030 --max-subjects 512 --max-episodes 5000 --max-asks 200000 --wall-seconds 7200 --expect-sha256 0889d014bc969eb8030ff4c30fa3088c304d402c7e8426a20db9f89929ea1f0c --out phase3_policy_learning/outputs/smoke --csv phase3_policy_learning/outputs/smoke.csv
```

退出码 **0**，`outputs/smoke.json` + `outputs/smoke.csv`。

| 项 | 值 |
| --- | --- |
| 拟合次数 | 1（`fit` 分区 8,551 行，`HistGradientModel`，`max_iter=300`） |
| 外层 test | `not_used`（`test_partition_used: false`） |
| inner-val 用于选阈值 | 256 行（80 组网格） |
| 评估集 | `outer_val` 512 行（= `max_subjects`） |
| 已用 ASK | 51,200 / 200,000 |
| 用时 | 2.0 s / 7,200 s |
| 停止原因 | `completed` |
| 模型参数 hash | `95330859d0af92dff74a8b85b8e4c5095b2967684529514be2901ca3a03cca21` |
| 选中停止器 | `hi=0.65, lo=0.02, thr=0.30, max_items=40, min_items=0` |

报告内嵌 `manifest`（派单要求的数据/代码/运行时身份）：

| 键 | 值 |
| --- | --- |
| `data_sha256` | `0889d014bc969eb8030ff4c30fa3088c304d402c7e8426a20db9f89929ea1f0c`（与 `--expect-sha256` 一致） |
| `data_bytes` / `data_rows` | 5,449,052 / 14,371 |
| `python_version` / `platform` / `numpy_version` / `sklearn_version` | 3.14.7 / Windows-11-10.0.26300 / 2.5.2 / 1.9.1 |
| `git_commit` | 生成时 HEAD（须与提交后再核对一次） |

策略对照（评估集 512 例，`λ_FN=λ_FP=1`，`c=1`，`B=40`）：

| policy | mean_asks | mean_reward | recall | specificity | balanced_acc |
| --- | --- | --- | --- | --- | --- |
| fixed_asc | 0 | −0.9798 | 0.000 | 1.000 | 0.500 |
| fixed_balanced | 0 | −0.9798 | 0.000 | 1.000 | 0.500 |
| fixed_desc | 0 | −0.9798 | 0.000 | 1.000 | 0.500 |
| fixedK_10 | 10 | −10.7339 | 0.255 | 0.997 | 0.626 |
| fixedK_20 | 20 | −20.5914 | 0.400 | 0.997 | 0.698 |
| fixedK_30 | 30 | −30.3632 | 0.636 | 0.993 | 0.815 |
| fixedK_40 | 40 | −40.2703 | 0.745 | 0.979 | 0.862 |
| eig | 0 | −0.9798 | 0.000 | 1.000 | 0.500 |
| dynamic_greedy | 0 | −0.9798 | 0.000 | 1.000 | 0.500 |
| all_positive | 0 | −1.0158 | 1.000 | 0.000 | 0.500 |
| all_negative | 0 | −0.9798 | 0.000 | 1.000 | 0.500 |
| all_ask_r0 | 90 | −90.0000 | 1.000 | 1.000 | 1.000 |

## 4. 已知限制（不得当作 PASS）

1. **混合基线口径已修正**：`all_positive` / `all_negative` 的奖励原先对全部样本填同一惩罚，
   已改为按标签条件计算，与停止器终评一致（`mean_reward` 由 −2.2803 变为 −0.9798）。
2. **空状态预测退化**：`diagnostics.empty_state_probability = 5.864319000214818e-05`，
   而 `train_prior = 0.43854519939188397`。全缺失输入被 `HistGradientBoostingClassifier`
   当作缺失值走默认分支，输出远离先验。由于 `min_items=0` 且 `lo=0.02`，
   所有「先看概率再决定是否问第一题」的策略都在第 0 题判阴。
   - 受影响：fixed_asc / fixed_balanced / fixed_desc / eig / dynamic_greedy。
   - 不受影响：fixedK_*（强制先问 K 题）、all_ask_r0（强制问满 90 题）。
   - 归因：**预测器未校准未答状态**，不是停止器语义或环境隔离的偏差（机制测试与 p21 逐点对拍通过）。
3. 因此本轮无法评估 EIG 与动态 Greedy 相对固定序的差异；「无收益」不能推出「长期无收益」。
4. 单一人群、单一数据文件、单一种子、单一 λ 配置；未做多折、未做 q 表分层校准。

## 5. 待决定项（交回审查）

1. 是否允许在下一轮以**预注册方式**修改空状态概率口径（例如空状态直接用 train 先验回退，
   或在训练集中显式加入随机 mask 样本），以恢复第一题之后的信息获取；本轮未改，以免改变方法定义。
2. 是否把 `min_items` 纳入停止器搜索网格（当前固定 0），作为独立对照而非事后调参。
3. 是否需要在 `inner-val` 上报告 `p(s)` 的 Brier / 校准，以定位退化是模型层面还是阈值层面。

## 6. 未做（按派单禁止项）

未训练 RL/DQN；未做正式多折；未大规模搜索；未修改 R0 定义或标签；未上传逐人资料；
未从 test 选配置；未改历史代码、结果、模型、报告；未新增前端、服务或部署。
