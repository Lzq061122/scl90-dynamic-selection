# Phase3 SPEC（受约束回放环境 + 非 RL 验证）

本文件固定本轮实现的契约，供复核对照。任何偏离必须显式记录，不得静默改变。

## goal

新增 `phase3_policy_learning/`：在既有 SCL-90 仓库上实现

1. 受约束的部分可观察回放环境（ASK / STOP_POS / STOP_NEG）；
2. 防泄漏的观测快照与数据隔离（split 先于 mask 与轨迹，外层 test 不读）；
3. 真正动态的风险下降 Greedy（每状态重算 U）；
4. 与固定序、EIG、固定 K、全阳/全阴/全答 R0 的公平对照；
5. 先合成机制验收，再受限真实烟测。**不训练 DQN / 不做 RL**。

## scope

- 只新增 `phase3_policy_learning/`（`src/p3/`、`tests/`、`scripts/`、文档、`.gitignore`）。
- 只读复用 `src/scl90ml/`、`phase2_1_stop_audit/src/p21/`、`phase2_cost_sensitive/src/p2/`、`phase2_2_fair_baseline/src/p22/`。
- 不改 `src/`、`phase2_*`、`research/`、`model/`、历史 `outputs/`。
- 主预算 B=40；另测 B=0/1/90 边界。
- 真实层只用 `analysis_ready.csv`，且只在 train 内部分出 fit / inner-val，外层 val 仅用于评估，test 不读。

## 环境契约

- 状态 `s = (mask, values, N)`：`mask[i]=1` 表示第 `i+1` 题已问，`values[i] ∈ {0..4}`，
  未答为 `UNANSWERED=-1`，`N = sum(mask)`。mask 必须保留，`0 分` 与 `未答` 不同。
- 动作集合：`ASK(j)`（j 为 1..90，仅未答且 `N < B` 合法）、`STOP_POS`、`STOP_NEG`。
- 非法动作（越界 / 重复 / bool / 小数 / 字符串 / 预算耗尽 / terminal 后再 step）一律抛
  `ActionError`，不静默纠正，且不改变环境状态。
- `N = B` 时 ASK 全部屏蔽，策略必须显式 STOP。

## 奖励

- ASK：`-c`，`c = 1`。
- STOP：`-λ_FN · 1[y=1, ŷ=0] / p_+ - λ_FP · 1[y=0, ŷ=1] / p_-`。
- `γ = 1`，terminal bootstrap = 0，无折扣。

## 动态风险 Greedy

- `L(s) = min(C_FN · p(s), C_FP · (1 - p(s)))`，`C_FN = λ_FN / p_+`，`C_FP = λ_FP / p_-`。
- `U(j|s) = L(s) - Σ_k q_train(k|s,j) · L(s ⊕ (j,k)) - 1`，每步重算，并列取最小题号。
- 是否 STOP 由共同停止器决定；`U ≤ 0` **不额外获得停止权**。

## 共同停止器（p21 S3 语义）

- 预算优先：`N >= max_items` 直接按 `p >= thr` 分类。
- 否则 `p >= hi` → 阳性、`p <= lo` → 阴性（等号进入对应分支）。
- `min_items = 0`，允许 0 题停止并如实报告。
- 固定 K 对照：前 K 题只 ASK，第 K 题后按 `p >= thr` 停止。
- 工作点**按方法各自选择**：同一 80 组网格、同一约束（`recall ≥ 0.80`、`specificity ≥ 0.80`），
  各自在训练侧 inner-val 前缀上取最省题配置；无可行解记 `infeasible`，不放宽阈值。
  「自然升序 + 最大平均奖励」的共享阈值只作消融对照。
- 主方案 `min_items=0`；另报 `min_items=1` 敏感性，仅作对照，不入搜索。

## 预测器与额度口径

- 共同预测器 fit 分区内随机遮蔽训练（`k ∈ {0,1,5,10,20,40}` 题可见），抽样只依赖特征与种子，不读标签。
- 未答任何题（全缺失行）统一返回 fit 集阳性率先验；单条与批量预测一致。
- 额度分三类计数：`asks_used`（真实揭示）、`predicted_reveals`（选参与敏感性前缀计算）、
  `reference_asks = 90 × 受测者数`（全答参考成本，不计入 `max_asks`）。
- 每策略**执行前**分配 `(episodes, prefix)`；分配失败即停后续工作，
  `stopped_by ∈ {asks, episodes, wall, completed}`，被跳过的策略登记在 `skipped_policies`。

## 验收（机制层）

1. 0 分与未答可区分；ASK 只揭示一题并收费 1；重复/越界/负数/bool/小数题号与 terminal 后 step 全部拒绝且状态不变；外部修改 snapshot 不污染环境。
2. 同可见前缀、不同隐藏后缀或不同真实标签时，观测、EIG 选题、Greedy 选题、ASK 奖励与 reset 状态完全一致；仅终止评分可变；覆盖 reset / 状态 / 奖励 / 模型缓存，不只测 guard。
3. `B=0/1/90`、零题 STOP、`p` 恰等 `hi/lo/thr`、预算点同时跨阈值、最后一题后显式 STOP；逐步与批量停止对拍一致。
4. 2–4 题小环境穷举与独立递归最优解一致；`γ=1`、terminal bootstrap=0；XOR 协同信息例显示一步 Greedy 与长期最优分离。
5. R0 两种独立算法逐位一致；分组 split 先于 mask 与轨迹；组无重叠；改评估标签不改预测或参数 hash；错误缓存指纹拒绝。
6. 动态 Greedy 每状态重算 L/U、只用 train 的 q、不读取未答真值；`U ≤ 0` 不停止；并列确定、动作池一致。
7. 全阳/全阴与手算混淆矩阵一致；不可行指标为 NA，不得写成 FN=0。
8. 真实烟测：≤512 受测者、一次共同预测器拟合、≤5,000 episode、≤200,000 ASK、≤7,200 秒，先到停，不自行扩额度。
9. 额度硬上限：`max_asks=1` 与 `max_episodes=1` 必须真实截断并报对应 `stopped_by`，不得以墙钟或完成态掩盖。
10. 遮蔽训练使空状态概率等于 fit 先验，且随机遮蔽抽样与标签无关；`mask_config` 进入参数 hash。
11. 约束式选参：不可行时不静默放宽（`status="infeasible"`）；`min_items=1` 时工作点至少问一题。

## failure modes

- 数据 SHA 不符 → 记录失败并停止，不改用其他副本。
- 依赖/导入异常 → 先核对产物，不换数据。
- 缓存指纹不符 → 拒绝加载。
- 机制失败 → 不得用真实训练掩盖，不得写“整体通过”。
- 预算/额度触顶 → 先到停并记录 `stopped_by`。
- 非法动作 → 抛错，不静默修正。

## priorities

正确性 > 速度；可复现 > 指标好看；最小改动；先到停；宁可交“合成通过、真实未验证”，不伪造。

## non-goals

- 不训练 RL/DQN，不做正式多折或大规模搜索。
- 不改历史代码/结果/模型/报告，不改 R0 定义与标签。
- 不上传逐人资料，不从 test 选配置。
- 不做额外架构重构、前端、服务或部署。
- 不以“模型能跑”“guard 存在”宣称研究通过。
