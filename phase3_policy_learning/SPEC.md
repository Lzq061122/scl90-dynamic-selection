# Phase3 SPEC（受约束回放环境 + 非 RL 验证）

本文件固定本轮实现的契约，供复核对照。任何偏离必须显式记录，不得静默改变。

## goal

新增 `phase3_policy_learning/`：在既有 SCL-90 仓库上实现

1. 受约束的部分可观察回放环境（ASK / STOP_POS / STOP_NEG）；
2. 防泄漏的观测快照与数据隔离（split 先于 mask 与轨迹，外层 test 不读）；
3. 真正动态的风险下降 Greedy（每状态重算 U）；
4. 与固定序、强固定序（AUC/L1/Greedy）、EIG、固定 K、全阳/全阴/全答 R0 的公平对照；
5. `q(k|s,j)` 按 p2 两两条件平均语义实现，并提供多类诊断（随机 mask 探针）；
6. 先合成机制验收，再受限真实烟测。**不训练 DQN / 不做 RL**。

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
- 工作点预注册三档：`primary = 0.95/0.80`（主分析）、`secondary = 0.90/0.80`（次分析）、
  `dev = 0.80/0.80`（仅开发诊断，不得追称预注册）；默认 `primary`。
- 工作点**按方法各自选择**：同一 80 组网格、同一约束，各自在训练侧 inner-val 前缀上
  按 `(最省题, 更高召回, 更高特异, hi, lo, thr)` 取第一个可行配置；无可行解记 `infeasible`，不放宽阈值。
  「自然升序 + 最大平均奖励」的共享阈值只作消融对照。
- 主方案 `min_items=0`；另报 `min_items=1` 敏感性，仅作对照，不入搜索。
- 逐步回放、批量扫描、选参评估共用 `stop.decide` 同一实现；前缀被资源截断（未达 `max_items`
  且未触发阈值）的 episode 记 incomplete，不产生强制分类。

## q(k|s,j) 语义

- 无已答项时 `q` 等于 fit 分区无条件边际。
- 有已答项时，按互信息（并列取较小题号）取至多 3 个已答项，对各自的条件分布取**算术平均**再归一；
  这是 p2 `answer_distribution` 的语义，不再使用连乘写法。
- 旧连乘实现保留为 `q_for_product` 仅供对照，EIG 与动态 Greedy 一律使用修正后的 `q_for`。
- 条件分布分母为 0 时回退边际；`k` 与未答（-1）严格区分。

## 强固定题序（AUC / L1 / 固定 Greedy）

- 三条序只在 fit 分区上生成，输入为本场 `seed` 的 fit 行；inner、outer val/test 一概不参与。
- 算法、参数（`L1_CS`、`N_FOLDS`、`GREEDY_INNER_VAL_FRAC`）与折划分直接复用 `p22.orders`，不另写。
- 返回 1-based 全排列，覆盖 1..n 且无缺号；Greedy 先生成 `greedy_steps=40` 题，其余按 fit AUC 序补齐，
  并列按 fit AUC 排名与题号确定。
- 折内只有单一类别时该序**不可用**：默认抛 `OrderUnavailable`，烟测允许跳过并登记 `order_unavailable`，
  不伪造题序。
- 生成指纹 `orders_fingerprint`（算法版本、fit 行数/列数、fit 内容哈希、fit 行号哈希与 min/max、
  `p22_source_sha256`（`orders.py` + `config.py`）、`p3_source_sha256`、seed、贪心深度、折数、正类数）
  写入报告 `config.order_fingerprint`；明细可由 `orders_fingerprint_detail` 复现。
  生成耗时单列 `limits.order_generation_seconds`，不得与 `predicted_reveals` 混算。
- 回放共用同一预测器、同一 `q`、同一停止器、同一预算与工作点；强序只改变提问顺序。

## 预测器与额度口径

- 共同预测器 fit 分区内随机遮蔽训练（`k ∈ {0,1,5,10,20,40}` 题可见），抽样只依赖特征与种子，不读标签。
- 未答任何题（全缺失行）统一返回 fit 集阳性率先验；单条与批量预测一致。
- 额度分三类计数：`asks_used`（真实揭示）、`predicted_reveals`（选参与敏感性前缀计算，
  另有独立上限 `max_predictions`，默认冻结为 `200000`）、
  `reference_asks_theoretical = 90 × subjects_sampled` 与 `reference_rows_used`（全答参考成本，
  `reference_asks_counted = false`，不计入 `max_asks`）。
- `max_predictions` 是**执行前预留**：`reserve_predictions(n)` 先判 `predicted_reveals + n`
  是否超限，够才累加并允许预测；不够则整块拒绝，矩阵调用次数为 0。
- `subjects_sampled`（抽样行数）与 `subjects_used`（真正执行过 episode 的行数）分别报告；
  `partial_episodes` / `partial_asks` 单列被截断的 episode 及其已揭示题数，不进入完整指标。
- 每策略**执行前**分配**完整预算** `(episodes, budget)`；剩余 ASK 不够一条完整预算时放弃该方法，
  不缩短策略预算。到上限即停后续工作，
  `stopped_by ∈ {asks, episodes, wall, predictions, completed}`，被跳过的策略登记在 `skipped_policies`。
- 墙钟在每个方法、每个受测者、每题、每次选题与每次有界矩阵调用前后检查；自适应题序生成内部同样检查。
  到期不开启下一次工作；进入拟合前已到期则直接返回中止报告，不新开拟合。
  拟合本身不可中断，是软时限的最大可超时粒度。

## 验收（机制层）

1. 0 分与未答可区分；ASK 只揭示一题并收费 1；重复/越界/负数/bool/小数题号与 terminal 后 step 全部拒绝且状态不变；外部修改 snapshot 不污染环境。
2. 同可见前缀、不同隐藏后缀或不同真实标签时，观测、EIG 选题、Greedy 选题、ASK 奖励与 reset 状态完全一致；仅终止评分可变；覆盖 reset / 状态 / 奖励 / 模型缓存，不只测 guard。
3. `B=0/1/90`、零题 STOP、`p` 恰等 `hi/lo/thr`、预算点同时跨阈值、最后一题后显式 STOP；逐步与批量停止对拍一致。
4. 2–4 题小环境穷举与独立递归最优解一致；`γ=1`、terminal bootstrap=0；XOR 协同信息例显示一步 Greedy 与长期最优分离。
5. R0 两种独立算法逐位一致；分组 split 先于 mask 与轨迹；组无重叠；改评估标签不改预测或参数 hash；错误缓存指纹拒绝。
6. 动态 Greedy 每状态重算 L/U、只用 train 的 q、不读取未答真值；`U ≤ 0` 不停止；并列确定、动作池一致。
7. 全阳/全阴与手算混淆矩阵一致；不可行指标为 NA，不得写成 FN=0。
8. 真实烟测：≤512 受测者、一次共同预测器拟合、≤5,000 episode、≤200,000 ASK、≤7,200 秒，先到停，不自行扩额度。
9. 额度硬上限：`max_asks=1`、`max_episodes=1`、`max_predictions=1` 必须真实截断并报对应 `stopped_by`，不得以墙钟或完成态掩盖。
10. 遮蔽训练使空状态概率等于 fit 先验，且随机遮蔽抽样与标签无关；`mask_config` 进入参数 hash。
11. 约束式选参：不可行时不静默放宽（`status="infeasible"`）；`min_items=1` 时工作点至少问一题；
    主/次/开发三档工作点可从 `config.constraints` 读出。
12. 截断隔离：资源中断与策略预算终止分开；不完整 episode 的分类与奖励不进完整指标，
    另有 `partial_episodes` / `partial_asks` 计数（中断行保留为 `prediction=-1`、`complete=false`）。
13. 墙钟到点后不再调用矩阵预测或选题（假时钟断言调用次数停止增长，不只断言 `stopped_by`）；
    自适应题序生成内部同样受检；拟合前已到期不得新开拟合。
14. 校准诊断接在 fit/inner 路径上，输出按题数分层的 Brier/log loss/可靠性分箱，
    并另报固定 fit 先验基线；不读 outer test。
15. 预计算额度执行前检查：`max_predictions=1` 时矩阵调用为 0、`reserve_predictions` 在
    `cap = n-1 / n / n+1` 上分别拒绝、恰好接受、接受。
16. q 语义：独立题在无关作答后保持自身边际（旧连乘的 0.9411758 反例被击穿）；无已答等于边际；
    完全关联塌缩到观测值；矛盾作答仍归一；0 与未答不同；EIG 与动态 Greedy 使用同一份 q。
17. 强固定题序：三条序覆盖 1..n 唯一、与 `p22.orders` 逐位对齐、组不跨折、改 fit 外数据不影响、
    指纹随 seed/行数/贪心深度变化；回放走同一停止器与同一预算，只改变提问顺序。
18. q 诊断：随机 mask 探针只依赖 shape 与 seed、目标题不在已答集、`n=0` 用边际、
    多类 log loss/Brier 可手算、与 fit 边际的配对差等于均值差、分层计数守恒。
19. 强序不可用（折内单类）时如实登记 `order_unavailable`，不伪造题序也不静默丢基线。
20. 整次运行的墙钟由**外部可终止进程**监管（`scripts/run_bounded.py`）：到期终止进程树并记
    `timed_out=True`、`exit_code=124`，不把强序的约 2,841 次 LR 拟合链当成"单次不可中断拟合"豁免；
    内部 Ledger 的逐步检查同时保留，二者不是替代关系。
21. 强序的 LR 拟合**实测计数**（不是推算）与 AUC/L1/Greedy 分段耗时写进 `limits.order_lr_stats`，
    并给出理论上界；默认参数下上界为 `4C×5 折 + 1 + Σ(90-i)`。
22. 结果行带 `role`（`primary` 五条 / `auxiliary` 十条），并报 `tp/fn/tn/fp`、`median/p90/p95` 题数、
    `zero_ask_rate`、`hit_budget_rate`、`n_subjects`；未跑完的方法进 `skipped_policies` 而非伪造数值。
23. q 诊断单列：`n ≤ 1536` 探针（`--max-probes`），`inner` 子集与探针数写进 manifest 指纹，
    单次墙钟上限 300 秒；q 相对边际的 Brier 与 log loss 同时更差、或出现非有限/非法概率时，
    报告并暂停主对照，不在同一 inner 上改 q 后继续。
24. 配对区间只做后处理：输入必须是本地逐人证据（`subject`/`group`/`label`/两方法 `pred` 与 `asks`），
    先逐项对拍原聚合（`tp/fn/tn/fp/total_asks`），不一致即退出码 1 且不写结果；
    不从聚合表反推配对，也不重新拟合模型冒充原产物。
25. 组级重采样以"完全作答模式组/可靠同人组"为单位，组内记录一起进出；按真实 `y` 分层，
    每层保持原组抽样数；组含多标签时退回全组抽样并在结果里标注 `stratified=false`；
    缺正例或缺负例的 draw 记 `draws_invalid`，不填 0；默认 2,000 draw、seed 20261031、墙钟 ≤300 秒。
26. 区间只作事后探索性分析：冻结比较方向 `eig_minus_fixed_auc`，同时报两方法绝对指标与点估计，
    个体级重采样单列为敏感性且不替代组级；不因区间宽追加次数、不改阈值/奖励/题序，
    也不把 bootstrap 复制当成新增受测者。
27. 逐人证据也可以来自**明确标注的取证性重放**（`reviews/DECISION_82377a1_EVIDENCE_REFIT.md` 授权的一次性例外）：
    冻结字段（`train_seed`、模型参数、mask、先验、per-method 停止器、`model_params_hash`、
    `order_fingerprint`）全部从原报告读取；`HGB.fit` 恰好一次、`LR.fit=0`、不重跑 inner 选参、
    不重算 q 诊断；模型与逐人证据在汇总前落盘并标注"新取证产物，非原运行产物"；
    模型哈希、题序指纹、两组 `tp/fn/tn/fp/total_asks` 任一不符即停（退出码 1）且不重试。
28. 普通烟测可**自带**逐人证据（`--evidence-dir`，默认关闭）：拟合后立即持久化可加载模型，
    策略运行前持久化划分索引/组/全零落点/题序及 SHA/每方法停止器，随后按方法追加
    `subject,group,label,pred,asks,complete` 行并在结束时生成 `paired.py` 可读的配对输入；
    目录已存在即拒绝（不覆盖）。开关打开与关闭的 `results`/`limits`/`stop_selection` 必须逐字段相同，
    逐人行必须能重建报告里的 `tp/fn/tn/fp` 与 `total_asks`。
29. 合成长期价值机制验证（`src/p3/toy.py` + `scripts/toy_value.py`，不读任何真实答卷）：
    两个精确可解任务（信息协同 XOR、简单控制）与固定 toy 奖励（ASK −0.01、错判 −1、正确 0、γ=1、
    terminal 不 bootstrap）；表格 Q-learning 只看可观测状态，ε=0.1、学习率 1/访问次数、初始 Q=0；
    精确解与一步风险 Greedy 是**独立参照**，不得用来初始化 Q 或选动作；每 seed 用固定非恒等置换
    重编号，报告映射；全局上限（≤60,000 episode、≤180,000 ASK、300 s）在代码里强制，输出目录唯一。
    验收：XOR 的一步值与精确值必须有 .19 的差距、控制任务两者一致；3 个 seed 的冻结策略在精确评估下
    错误率 0 且 regret ≤ .005；Q 表、配置、源 SHA、每 seed 的回报/错误/题量全部落盘。
    通过只证明学习机制在该小任务上可行，不构成 SCL-90 收益证据，也不得与真实 S3 停止器口径混用。
30. 90 题函数近似入口（`src/p3/approx.py` + `scripts/approx_probe.py`，**只做准备，不训真实答卷**）：
    状态 180 维 `[mask(90), masked_score(90)/4]`（未答填 0、mask 保留，0 分与未答必须不同）；
    动作 92 = 90 ASK + STOP_POS + STOP_NEG，ASK 严格掩码（已答与预算之后屏蔽）。
    候选固定为 180→64 ReLU→92、online/target 同构、平方损失、Adam `lr=1e-3`、batch 64、
    replay 20,000、每 4 个转移至多一次梯度、target 每 500 次同步、ε 由 1 线性降到 .1；
    不搜索结构或学习率。
    验收：非法动作 Q 再高也不可选；TD 只对实际执行动作计算、未执行动作无监督信号；
    next max 只在合法动作中取且 terminal 不 bootstrap；target 参数无梯度并在同步后与 online 一致；
    checkpoint 加载前后同状态输出与动作一致；一次有效更新确实改变被训练输出且参数有限；
    替换隐藏后缀或标签不改变当前动作；评估不更新；预算先到停（episodes → asks → wall）。
    真实输入必须由**单独显式开关**启动且默认拒绝；本轮该开关只打印拒绝原因并退出，
    合成探针限额 ≤5,000 episode、≤15,000 ASK、300 s，写死在模块里。
    探针通过只证明入口机制可用，不证明小预算下学到近最优，也不构成任何 SCL-90 证据。

31. 真实适配器接线（`src/p3/real_adapter.py` + `scripts/real_adapter_check.py`）：
    1-based 题号与 0-based 动作只在适配层转换，`STOP_POS=90` / `STOP_NEG=91` 不是第 91/92 题；
    四道预算互相独立（episode / ASK / transition / gradient），**更新前**先查额度，
    `max_gradients=0` 时不得出现"检查放行但已更新"；
    `FrozenLearner` 把 `remember`/`maybe_update`/`backward`/`optimizer.step`/`sync_target`
    变成异常，回放后 `updates=gradients=transitions=syncs=0`、replay 为空、参数指纹逐位不变；
    初始化后**先**把 online/target 权重、配置与来源写入 `agent.pt` 并记录其 SHA；
    加载该文件必须复原同一权重指纹，并在新状态上给出与同 seed 新网络相同的 Q 值；
    terminal 的 TD target 严格等于 reward，非 terminal 且 next 动作全屏蔽直接报错。
    CLI 参数是对冻结合同的复述（seed 20261103、32 条、budget 40、ASK 1,280、transition 1,312、300 s），
    任一偏离即退出码 2，参数不能成为扩额开关；输出目录已存在、数据 SHA 不符、来源报告身份不符均拒绝。

32. 真实训练协议（`src/p3/real_protocol.py` + `scripts/real_protocol.py`，**prepare-only**）：
    两候选各 5,000 episode / 200,000 ASK / 205,000 transition / 25,000 update，
    合计 10,000 / 400,000 / 410,000 / 50,000；单候选超信封或合计不符即 `ProtocolError`；
    `training_authorized` 必须为 `false`、`status="pending approval; not executable"`；
    入口只写 JSON，`executed.training=false`、`gradient_updates=0`，不扫描 inner、不评 outer。

33. 资产清单（`asset_inventory`）：只读扫描冻结产物，逐项给出 `present`（含字节数与 SHA）
    / `missing` / `not_applicable`（附原因：q 诊断在独立运行、该划分 primary 下无可行停止配置），
    **不得**为了填满清单补训练、改工作点或改用 secondary。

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
