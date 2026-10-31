# 90 题函数近似 Q 学习入口：准备与受限合成探针

日期 2026-10-31。依据 `reviews/REVIEW_a881aaf_REAL_LEARNING_DRAFT.md`（裁定 `b8c9a53`）第 7 节：
本轮**只允许**入口代码准备与受限合成探针，不训练任何真实答卷。

## 1. 授权与范围

- 允许：状态编码、92 动作掩码、单动作 TD 更新、target 同步、受限训练入口、计数器、
  私有 checkpoint；用两个 toy 任务的三题填入 90 题编码做机制探针。
- 禁止（本轮未做）：真实 SCL-90 训练、DQN、额外基线、outer-test 读取、扩样、多折、
  结构或学习率搜索。
- 真实输入没有可用开关：`approx_probe.py` 的 `--real-input` 一旦出现就打印拒绝原因并以 2 退出，
  报告里固定 `real_input_authorized=false`。

## 2. 入口结构（`src/p3/approx.py`）

| 组件 | 冻结取值 |
| --- | --- |
| 状态 | 180 维 = `mask(90) ‖ masked_score(90)/4`；未答分数填 0，mask 保留 |
| 动作 | 92 = 90 个 ASK（1..90）+ `STOP_POS(90)` + `STOP_NEG(91)` |
| ASK 掩码 | 已答项与 `N ≥ budget` 后全部屏蔽；`allowed_items` 可再收窄（探针用前三题） |
| 网络 | 180 → 64 ReLU → 92，online 与 target 同构 |
| 损失/优化 | 平方损失，Adam `lr=1e-3`，`betas=(0.9,0.999)`，`eps=1e-8` |
| 回放 | 容量 20,000，每 4 个环境转移至多一次梯度更新 |
| target | 每 500 次梯度更新同步一次，参数 `requires_grad_(False)` |
| 探索 | `ε` 从 1.0 线性降到 0.1，前 2,000 episode；之后固定 0.1 |
| 预算 | `Budget` 先到停：episodes → asks → wall，任一到顶不再启动新工作 |

三条语义约束写死在实现里，而不是靠调用方自觉：

1. **只对实际执行的动作计算 TD 损失**（`gather` 单列），未执行动作不产生监督信号。
2. **next-state max 只在合法动作上取**（`masked_fill(~mask, -inf)`）；terminal 的 target 直接是
   reward，不做 bootstrap。
3. **非法动作不可选**：`select` 先在合法集合内做 ε-greedy 或 argmax，非法动作 Q 再高也进不了候选。

checkpoint 保存 `online`/`target`/`config`/`counters`，加载后同一状态的输出与动作一致。

## 3. 依赖与独立环境

本轮在任务独立环境验证了一套后端，没有改动全局 Python：

- 环境：`phase3_policy_learning/.venv-approx`（Python 3.14 venv，被 `.gitignore` 忽略）。
- 版本：`torch 2.15.0+cpu`、`numpy 2.5.4`、`pytest 9.2.0`。
- 全局解释器（`C:\Python314\python.exe`）仍**没有** torch；主测试套件里依赖 torch 的
  两个文件整体跳过，不影响其余 256 项。

## 4. 受限合成探针

命令（只跑了一次，不重复）：

```powershell
phase3_policy_learning/.venv-approx/Scripts/python.exe phase3_policy_learning/scripts/approx_probe.py `
  --out-dir phase3_policy_learning/outputs/approx-probe `
  --episodes 5000 --asks 15000 --wall-seconds 300 --seeds 0,1,2
```

上限（写死在 `approx.py`，脚本拒绝超出）：≤5,000 episode、≤15,000 ASK、300 s。

实际消耗：

| 项目 | 实际 | 上限 |
| --- | --- | --- |
| episode | 4,998（6 格 × 833） | 5,000 |
| ASK | 6,192 | 15,000 |
| 梯度更新 | 2,706 | 未单列上限，受 episode 派生 |
| 墙钟 | 3.75 s | 300 s |
| 退出原因 | 无（`stopped_by=null`，自然跑完 6 格） | — |

逐格结果（toy 三题填入 90 题，其余 87 个 ASK 屏蔽）：

| 任务 | seed | episode | ASK | 梯度 | Q 范围 | 参数有限 |
| --- | --- | --- | --- | --- | --- | --- |
| xor | 0 | 833 | 1,011 | 446 | [−0.8512, 0.3277] | 是 |
| control | 0 | 833 | 1,011 | 446 | [−0.9167, 0.3435] | 是 |
| xor | 1 | 833 | 1,039 | 453 | [−0.8286, 0.2529] | 是 |
| control | 1 | 833 | 1,039 | 453 | [−0.9600, 0.2667] | 是 |
| xor | 2 | 833 | 1,046 | 454 | [−0.9331, 0.2631] | 是 |
| control | 2 | 833 | 1,046 | 454 | [−0.8599, 0.2653] | 是 |

四项入口检查全部通过（报告 `checks`）：

| 检查 | 结果 |
| --- | --- |
| `zero_vs_unanswered_encoding`（0 分与未答编码不同） | true |
| `illegal_action_blocked`（非法动作 Q=1e6 也不可选） | true |
| `checkpoint_roundtrip`（保存/加载后同状态输出一致） | true |
| `target_has_no_grad`（target 参数无梯度） | true |

探针自身没有触发 target 同步（每格 446–454 次更新 < 500），因此同步路径由单元测试
`test_target_sync_copies_the_online_weights_at_the_interval` 用 `sync_every=2` 单独覆盖。

源 SHA（`report.json` 的 `manifest.source_sha256`）：

- `approx.py`：`9873bc4fd85d7e392b115a8ff336a6591e09992afd42ddc74e0da20a11682f36`
- `approx_probe.py`：`a14dd4249b26f9f18029cff6e114fe648596757dc057728f204de04b658ec2bf`
- `toy.py`：`06961a60f602c30d0f4ff9de6cc3b1884cffa1b14e456368f143409a10452ad6`

运行发生在 HEAD = `b8c9a53`、工作树含未提交的本轮改动；产物目录
`phase3_policy_learning/outputs/approx-probe/` 被 `.gitignore` 忽略，不入库。

## 5. 测试

| 文件 | 项数 | 运行环境 | 覆盖 |
| --- | --- | --- | --- |
| `tests/test_approx.py` | 6 | 主解释器 | 编码维度、0 与未答不同、分数 /4、动作掩码、预算先到停 |
| `tests/test_approx_net.py` | 10 | `.venv-approx` | 非法动作屏蔽、terminal 不 bootstrap、只有执行动作有 target、target 无梯度、checkpoint 往返、一次更新改变输出且参数有限、隐藏后缀不影响动作、评估不更新、预算阻断更新、target 同步 |
| `tests/test_approx_probe.py` | 3 | `.venv-approx` | 拒绝真实输入、拒绝覆盖、报告结构与预算 |

- 主套件（`C:\Python314\python.exe -m pytest phase3_policy_learning/tests -q`）：
  **256 passed, 2 skipped**（跳过的是两个依赖 torch 的文件）。
- 独立环境：`pytest tests/test_approx_net.py tests/test_approx_probe.py -q` → **13 passed**。

## 6. 资产清单与未闭合项

已具备：入口模块、探针脚本、上述测试、一次探针报告与 6 个 checkpoint。

未闭合：

1. **真实数据接入层未实现**——按裁定只准备入口，不含 CSV 读取、R0 标签、split 绑定与逐人导出；
   这些必须在后续执行协议里单独接线，并且默认拒绝启动。
2. **只验证了 CPU 单进程**；没有 GPU、多进程或确定性开关的验证，也没有跨机器复现。
3. **探针不评估"学到了近最优"**：5,000 episode 的小预算不用于比较策略质量，
   也没有与 toy 的精确解做数值对照（那是表格学习器 `SYNTHETIC_VALUE_a29c49b.md` 的结论，
   不是本入口的结论）。
4. **奖励尺度未接线**：真实任务的 `ASK=-1`、`-λ_FN/p_+`、`-λ_FP/p_-` 与两个候选
   `(40,10)`、`(80,10)` 仍只是协议文字，入口只消费调用方给的标量 reward。
5. **target 同步仅在单元测试里触发**，探针未达到 500 次更新。
6. 真实批次预算（两候选各 ≤5,000 episode 等）尚未放行，本轮未消耗任何真实训练额度。

## 7. 结论边界

- 可以说：入口的编码、动作掩码、单动作 TD、target 同步、checkpoint 与预算先到停，
  在 90 题形状上可运行，并由测试与一次受限合成探针覆盖。
- 不能说：网络在 90 题真实答卷上可学、有收益、满足工作点，或优于任何固定序/EIG/动态 Greedy。
- `toy` 的三题结果只是接口证据，与 SCL-90 的题量、奖励尺度与人群结构无关。
