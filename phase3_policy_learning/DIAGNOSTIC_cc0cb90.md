# 受限真实诊断（代码 HEAD `cc0cb90`）

本轮诊断由限定复核（`REVIEW_cc0cb90.md`）放行，只运行一次，只检查管线与校准，
不构成方法优劣、强基线、正式实验或 RL 结论。产物保留在本地
`phase3_policy_learning/outputs/smoke-cc0cb90/`（`report.json`、`results.csv`），
本文件只记录脱敏聚合证据。

## 1. 运行身份

| 项 | 值 |
|---|---|
| 代码 HEAD | `cc0cb90e5e297edecb5b84d39c6c5d4deb3a328d` |
| 解释器 | CPython 3.14.7 |
| 平台 | Windows-11-10.0.26300-SP0 |
| numpy / scikit-learn | 2.5.2 / 1.9.1 |
| 数据 SHA256 | `0889d014bc969eb8030ff4c30fa3088c304d402c7e8426a20db9f89929ea1f0c` |
| 数据规模 | 5,449,052 字节，14,371 行 |
| 模型参数哈希 | `94166ad125f9326a3973706bb159a173ea643fcb22b1a6a00ad481b610b20aa6` |
| 拟合次数 | 1（`run_smoke` 唯一拟合点，`model_params_hash` 单值） |
| 墙钟 | 3,316.8 s（上限 7,200 s） |
| 退出码 | 0 |

命令（输入路径经环境变量提供，未写入聚合报告）：

```powershell
python phase3_policy_learning/scripts/smoke_baselines.py `
  --data "$env:SCL90_ANALYSIS_READY" --workpoint primary --seed 20261030 --budget 40 `
  --max-subjects 256 --max-episodes 5000 --max-asks 200000 --max-predictions 200000 `
  --wall-seconds 7200 `
  --expect-sha256 0889d014bc969eb8030ff4c30fa3088c304d402c7e8426a20db9f89929ea1f0c `
  --out phase3_policy_learning/outputs/smoke-cc0cb90/report.json `
  --csv phase3_policy_learning/outputs/smoke-cc0cb90/results.csv
```

## 2. 划分与类计数

| 分区 | 行数 | 用途 |
|---|---|---|
| fit | 8,551 | 唯一拟合分区，`p_pos = 0.43854519939188397`，`p_neg = 0.561454800608116` |
| inner_val | 1,509（实际用 256） | 停止器选参 + 开发校准诊断 |
| outer_val | 2,156（实际用 256） | 回放报告 |
| outer_test | 2,155 | **未读取**（`test_partition_used = false`） |

评价集阳性率 0.46875（120 阳 / 136 阴）；inner 用集阳性率 0.41796875。

遮蔽配置（只依赖 X 与 seed，与标签无关）：`k_grid = [0,1,5,10,20,40]`、
`repeats = 1`、`seed = 20261102`。

空状态校准已确认：`diagnostics.empty_state_probability = 0.43854519939188397`
与 `train_prior` **完全相等**，即零题状态返回 fit 先验而不是 HGB 的缺失分支。

## 3. 资源账本

| 项 | 值 |
|---|---|
| 评价受测者（抽样 / 实际执行） | 256 / 256 |
| 已执行 episode | 2,560（10 个可运行方法 × 256） |
| `asks_used`（真实揭示） | 33,814 |
| `predicted_reveals`（预测前预留的揭示额度） | 87,040 |
| `partial_episodes` / `partial_asks` | 0 / 0（无中断） |
| `stopped_by` | `completed` |
| `complete` | `true` |
| `skipped_policies` | `fixed_balanced`、`fixed_desc` |
| 全答参考理论成本 | 23,040 题（90 × 256），`reference_asks_counted = false` |
| 全答参考实际行数 | 256 |

`predicted_reveals = 87,040` 的构成：

- 51,200 = inner 选参 5 个方法 × 256 行 × 40 题预留（`fixed_asc/balanced/desc` 走前缀矩阵，
  `eig/dynamic_greedy` 走逐题自适应矩阵，两者都按 `256 × budget` 这一上界预留）；
- 35,840 = outer-val 上 `fixed_asc`（256 × 40 = 10,240）与 `fixedK_10/20/30/40`
  （2,560 + 5,120 + 7,680 + 10,240 = 25,600）。

口径说明：该字段记录的是**预测前预留的额度**，不是"已计算完的前缀元数"。
固定序与固定 K 的预留恰好等于实际计算量；两个自适应方法的 20,480 是上界，
其实际计算按每题需要逐次进行，通常不达上界。本次未触发任何上限，
所以不存在"已预留但未执行"的残留；若发生中断，该字段会包含已预留而未能执行的额度，
届时须与 `asks_used`、`partial_asks` 分开解读。

`asks_used = 33,814` **不含**全答 R0 的 23,040 参考题数（`all_ask_r0` 的题数单列在
`reference_asks_theoretical`，`results.csv` 中该行 `total_asks` 亦为参考成本）。

## 4. 停止器选参（inner 开发诊断）

统一网格 80 组（`hi ∈ {.65,.75,.85,.95}`、`lo ∈ {.02,.05,.08,.10}`、`thr ∈ {.3,.4,.5,.6,.7}`），
约束 `min_recall = 0.95`、`min_specificity = 0.80`，并列规则按题量、召回、特异、配置 ID。

| 方法 | 状态 | 可行配置 | (hi, lo, thr) | inner mean_asks | inner recall | inner specificity |
|---|---|---|---|---|---|---|
| eig | ok | 80 / 80 | (.65, .10, .30) | 3.66 | 0.9533 | 0.8389 |
| dynamic_greedy | ok | 31 / 80 | (.65, .05, .30) | 6.13 | 0.9626 | 0.8188 |
| fixed_asc | ok | 2 / 80 | (.85, .02, .30) | 21.45 | 0.9626 | 0.8456 |
| fixed_balanced | **infeasible** | 0 / 80 | — | — | — | — |
| fixed_desc | **infeasible** | 0 / 80 | — | — | — | — |

共享阈值消融（自然升序、最大化平均奖励、不施加约束）：`(.65, .10, .50)`，
inner 平均奖励 −8.814。它只作为"完全共享工作点"的对照，不用于主结果。

`min_items = 1` 敏感性：在 `fixed_asc` 上选中 `(.85, .02, .30, min_items=1)`，
`mean_asks` 仍为 21.45 —— 该工作点的最优解本来就要求多题，强制最少 1 题不改变结果。
这只说明本数据上该敏感性为空操作，不构成对最少题量语义的验证（语义由 165 项测试覆盖）。

`fixed_balanced` 与 `fixed_desc` 在 0.95 召回下无任何配置可行，按预注册规则保留
`infeasible`，未降到 `secondary` / `dev`，也未重调 λ。

## 5. 结果（256 行评价集，10 个可运行方法）

| 方法 | 题数（均值 / p90） | 平均奖励 | 召回 | 特异 | 平衡准确率 | 停止原因（预算/阳/阴） |
|---|---|---|---|---|---|---|
| eig | 4.05 / 7.5 | −4.291 | 0.9417 | 0.8162 | 0.8789 | 3 / 137 / 116 |
| dynamic_greedy | 6.38 / 13 | −6.598 | 0.9667 | 0.8015 | 0.8841 | 7 / 142 / 107 |
| fixed_asc | 21.66 / 40 | −21.887 | 0.9667 | 0.7941 | 0.8804 | 67 / 122 / 67 |
| fixedK_10 | 10 | −10.363 | 0.8167 | 0.8235 | 0.8201 | 256 / – / – |
| fixedK_20 | 20 | −20.352 | 0.8333 | 0.8162 | 0.8248 | 256 / – / – |
| fixedK_30 | 30 | −30.278 | 0.8833 | 0.8382 | 0.8608 | 256 / – / – |
| fixedK_40 | 40 | −40.165 | 0.9500 | 0.8824 | 0.9162 | 256 / – / – |
| all_positive | 0 | −0.946 | 1.0000 | 0.0000 | 0.5000 | 256 / – / – |
| all_negative | 0 | −1.069 | 0.0000 | 1.0000 | 0.5000 | 256 / – / – |
| all_ask_r0（参考成本） | 90 | −90.0 | 1.0000 | 1.0000 | 1.0000 | 256 / – / – |

**这些数字不能用于方法优劣排序**：`fixed_balanced` / `fixed_desc` 不可行，方法集合不齐；
固定 K 与自适应方法优化目标不同；评价集只有 256 行、来自单一划分，
其置信区间远宽于本表呈现的差异；`all_ask_r0` 是参考成本而非策略。
按放行范围，本轮只验证"管线可按冻结额度跑完并如实记账"。

## 6. 校准（inner 开发诊断，非独立验证）

按 0/1/5/10/20/40 题分层记录 inner 前缀概率，共 1,536 条记录/方法。

| 预测器 | Brier | log loss |
|---|---|---|
| 固定 fit 先验（常数 0.43855） | 0.2437 | 0.6805 |
| 同集边际常数（0.41797） | 0.2433 | 0.6796 |
| eig 实际路径 | 0.1142 | 0.3435 |
| dynamic_greedy 实际路径 | 0.1290 | 0.3957 |
| fixed_asc 实际路径 | 0.1416 | 0.4289 |
| fixed_balanced 前缀 | 0.1461 | 0.4423 |
| fixed_desc 前缀 | 0.1464 | 0.4424 |

两条常数基线都明显劣于模型路径，说明部分答卷信息确实进入了概率。
`fixed_balanced` / `fixed_desc` 只因选参不可行而未执行，其前缀校准仍可报。

本轮**未做** q 多类校准、未接入 AUC/L1/Greedy 强基线；两者仍是正式对照前的缺口。

## 7. 与上一轮失败原因的对照

上一版真实烟测中 `fixed_asc` / `eig` / `dynamic_greedy` 一律在第 0 题判阴
（`empty_state_probability = 5.86e-05`，远低于先验 0.4385），自适应方法题数为 0。
本轮同一数据、同一划分种子下，零题概率等于 fit 先验，自适应方法分别用 4.05 与 6.38 题，
召回 0.94 / 0.97——修复作用在预测器，不在停止器或环境。

## 8. 未关闭项

- 无可行工作点的两个固定序方法（`fixed_balanced`、`fixed_desc`）在 0.95/0.80 下不可用；
  这是预注册约束下的合法输出，不据此调整工作点。
- `min_items = 1` 敏感性在本数据上与原工作点同解，未提供额外区分度。
- 强基线（AUC / L1 / 固定 Greedy 序）与 q 多类校准未纳入本轮。
- 单次拟合不可中断，仍是软时限的最大可超时粒度（本轮实际 3,316.8 s，未触及）。
