# 真实学习接入交付包（零更新回放）

执行 SHA：`d477337`（含派单 C 节要求的初始化检查点；此前 `57b570e`（rebase 前 `1672892`）
的一次执行未保存 `agent.pt`，见 3.1 总账）
协议与资产清单修复：`e0060b1`（rebase 前 `80770d9`，只影响 prepare-only 入口）
派单：`reviews/ACTIVE_DISPATCH_REAL_ADAPTER.md`（`1c88921`）
日期：2026-11-01

本文件只记录**接线与执行纪律**。任何数字都不构成真实学习效果、方法优劣或临床结论。

---

## 1. 授权范围与实际执行

| 项目 | 授权 | 实际 |
| --- | --- | --- |
| 真实零梯度回放 | 一次 | 一次完成（另有一次前置失败，见 §3） |
| 真实神经训练（梯度/优化器） | 不允许 | 0 |
| HGB.fit / LR.fit | 0 | 0 |
| inner 选参 / 新 outer 评价 | 不允许 | 0 |
| 第三划分 / 512 扩样 / secondary / 多折 | 不允许 | 0 |

## 2. 实现清单

| 文件 | 作用 |
| --- | --- |
| `src/p3/real_adapter.py` | 1-based 题号 ↔ 0-based 动作、STOP 90/91 映射、两道题计划（前 16 条 3 题 / 后 16 条 40 题）、交替 POS/NEG 停止脚本、两套 λ 的终止奖励与独立重算、四道预算、`FrozenLearner` |
| `src/p3/real_protocol.py` | 两候选 prepare-only 信封、`validate_protocol`、只读资产清单 |
| `src/p3/approx.py`（改动） | `Budget` 增 transitions/gradients 与 `charge_transition`/`may_update`；`td_targets` 让 terminal 严格等于 reward，非 terminal 且全屏蔽的 next 动作直接报错 |
| `scripts/real_adapter_check.py` | 零更新回放入口（合同参数 + 冻结上限校验）；初始化后先把网络与来源写入 `agent.pt`，再逐条回放 |
| `scripts/real_protocol.py` | prepare-only 协议与资产清单入口（从不训练） |

### 预算接线

- 四道上限互相独立：episodes 32、ASK 1,280、transitions 1,312、gradients 0（墙钟 300 s）。
- `check()` 顺序 episodes → asks → transitions → wall；更新前先 `check()` 再 `may_update()`，
  因此 `max_gradients=0` 时不会出现"检查放行但更新已发生"。
- CLI 的 `--seed/--subjects/--budget/--max-asks/--max-transitions/--wall-seconds` 是对冻结合同的复述，
  任一取值偏离即退出码 2，**不能当作扩额开关**。

## 3. 唯一一次完成的零更新回放

产物：`outputs/real-adapter-check-d477337/`（私有，gitignore）。该次回放是派单要求的
**唯一一次执行**的补齐版：首次 `57b570e` 的执行缺少派单 C 节要求的「初始化后保存检查点」，
因此按同一冻结参数重跑一次并补上 `agent.pt`，两次结果逐字段一致（见 3.1）。

| 指标 | 值 |
| --- | --- |
| 外层退出码 / 时限 | `0` / `4.436 s`（脚本自报 1.974 s，上限 300 s） |
| episodes / ASK | 32 / **688** |
| transitions / gradients / updates / target syncs | 0 / 0 / 0 / 0 |
| replay buffer | 0 |
| 参数指纹（前 = 后） | `598dc84a1b61d3386893b4dae81ca696e43a06dd02ed1d69239dcd24bc3e5ade` |
| 优化器状态 | 空 |
| `forbidden_calls` | 0（学习调用一次都没被触发） |
| `stopped_by` | `episodes`（跑满冻结条数，属完成） |
| 24 项 `checks` | 全部为真 |
| `agent.pt` | 144,461 B / `2f215fb8…c42fe`，`target == online` 为真 |

身份核对（三方）：数据 SHA `0889d014…f0c` 与期望值、`meta.data_sha256` 一致；
fit 行数 8,551 与 `fit_index_sha256 = 0fc9d643…a1a98e` 与冻结报告 `manifest` 一致；
`p_pos = 0.43854519939188397` 与 meta 先验一致；`BALANCED_ORDER` 头部一致；
`model_params_hash = 5fbd5a9f…08fcf9` 与来源报告一致。

奖励对拍：两套 λ 逐条与独立实现比对，`max_abs_reward_delta = 0.0`。

脚本化动作下的混淆计数（**与模型输出无关**，动作由位置决定）：

| λ（FN, FP） | tp | fn | fp | tn | 平均终止奖励 |
| --- | --- | --- | --- | --- | --- |
| 40, 10 | 7 | 5 | 9 | 11 | −19.2610 |
| 80, 10 | 7 | 5 | 9 | 11 | −33.5126 |

### 前置失败（如实登记）

`d044f00`（rebase 后为 `e91677e`）的一次尝试在身份核对阶段崩溃：代码误把冻结报告的 `split.fit`（整数）当作嵌套字典，
`AttributeError: 'int' object has no attribute 'get'`，`exit=1`、1.975 s，
**0 episode / 0 ASK / 未创建输出目录**。修正为读 `manifest.fit_index_sha256` 与 `manifest.fit_rows`
后重跑一次完成；失败快照保留在 `outputs/real-adapter-check-d044f00/bound.json`。

### 3.1 执行总账（两次完整回放，如实登记）

| 执行 | 代码 SHA | 结果 | 缺口 |
| --- | --- | --- | --- |
| 第 1 次 | `57b570e`（rebase 前 `1672892`） | 32 episode / 688 ASK / 0 更新 / 检查全真 | 未保存 `agent.pt`（派单 C 节要求） |
| 第 2 次（补齐） | `d477337` | 32 episode / 688 ASK / 0 更新 / 检查全真 / `agent.pt` 144,461 B | 无 |

两次合计 **64 episode / 1,376 ASK / 0 更新**，均在冻结参数（seed 20261103、32 条、budget 40、
ASK ≤1,280、transition ≤1,312、300 s）内；第二次不是新增授权，而是补齐第一次缺失的持久化产物，
其 ASK 数与参数指纹与第一次逐字段相同（688、`598dc84a…e5ade`、混淆计数 7/5/9/11、奖励 −19.2610 / −33.5126）。

## 4. 基线/分区资产清单

来源：`outputs/real-protocol-80770d9/protocol.json`（只读扫描，未创建或移动任何资产）。

| 资产 | 状态 | 大小 | SHA-256 |
| --- | --- | --- | --- |
| `report.json` | present | 176,421 B | `9799c1cc…46e7a1` |
| `results.csv` | present | 2,071 B | `eda40608…1a69b76` |
| `evidence/meta.json` | present | 5,890 B | `9be3ed26…eae482` |
| `evidence/model.pkl` | present | 1,074,884 B | `ec8e1ecb…fdc822` |
| `evidence/per_person.jsonl` | present | 284,011 B | `b37881e9…128c06f7` |
| `evidence/summary.json` | present | 264 B | `bfa6723d…746bb4` |
| `q_diagnostics` | not_applicable | — | 由独立 q 探针产出，不在该目录 |
| `fixed_asc` / `fixed_balanced` / `fixed_desc` / `eig` / `dynamic_greedy` | not_applicable | — | 该划分 primary 下无可行停止配置 |

未为了让清单完整而补训练、改工作点或改用 secondary。

## 5. 两候选真实训练配置（prepare-only，未获批）

同一第二划分、同一 180→64→92 网络与优化参数，只差 λ：

| 候选 | λ(FN, FP) | episodes | ASK | transitions | updates |
| --- | --- | --- | --- | --- | --- |
| candidate-1 | 40, 10 | 5,000 | 200,000 | 205,000 | 25,000 |
| candidate-2 | 80, 10 | 5,000 | 200,000 | 205,000 | 25,000 |
| 合计信封 | — | 10,000 | 400,000 | 410,000 | 50,000 |

`training_authorized = false`、`status = "pending approval; not executable"`。
`validate_protocol` 会拒绝任何超出信封的单候选、也会拒绝被改成 `true` 的授权位。

## 6. 未来最小可执行调用（当前默认拒绝训练）

1. 先跑 prepare-only，确认信封与资产：`real_protocol.py --run-dir outputs/second-split --out <path>.json`。
2. 训练入口尚未开放；获得新裁定后，应在同一完整派单里完成"训练 + 必要内部评价 + 证据保存"，
   不再逐阶段申请。届时约束固定为：只用 fit 分区采样、网络与优化参数不变、
   两候选预算互不挪用、inner 仅选一次、outer 只在锁定后评分、`outer_test` 不读、全程逐条落盘。

## 7. 未闭合项

1. 真实训练未授权；两候选仍不可执行。
2. 回放的动作是脚本化的，混淆计数不代表策略行为；网络输出只被要求"合法、有限、可复现"。
3. `target` 同步路径在本轮真实回放中未触发（`syncs=0`），仅由单元测试覆盖。
4. 单 CPU、单进程、32 条记录；未做吞吐或内存外推。
5. q 诊断与资产清单分属两次只读运行，未合并成单一证据包。

## 8. 复现命令

```powershell
C:\Python314\python.exe -m pytest phase3_policy_learning/tests -q
.\phase3_policy_learning\.venv-approx\Scripts\python.exe -m pytest `
  phase3_policy_learning/tests/test_approx_net.py `
  phase3_policy_learning/tests/test_approx_probe.py `
  phase3_policy_learning/tests/test_real_adapter.py `
  phase3_policy_learning/tests/test_real_adapter_check.py -q
```

回放与协议入口见 `VERIFICATION_REPORT.md` 第 4.13 节。
