# phase3_policy_learning

SCL-90 Phase3 的受约束回放环境与非 RL 验证层。**不训练 RL/DQN，不做正式多折或大规模搜索。**

本目录只新增代码，只读复用 `src/scl90ml/`、`phase2_1_stop_audit/src/p21/`、
`phase2_cost_sensitive/src/p2/`、`phase2_2_fair_baseline/src/p22/`，不修改历史代码、结果、
模型与报告。

## 1. 它做什么

1. `src/p3/env.py`：单份完整答卷上的部分可观察回放环境，动作只有 `ASK(j)` / `STOP_POS` / `STOP_NEG`，
   策略只能看到已揭示的题与 `mask`，看不到未答项、行号、模式哈希、真实标签或人口学。
2. `src/p3/stop.py`：共同停止器，沿用 p21 的 S3 语义（预算优先，`p >= hi` 判阳、`p <= lo` 判阴，
   等号进入对应分支），所有策略共用同一实例、同一预算与同一停止权利。
   逐步回放、批量扫描与选参三处都调用 `decide` 这一份实现，不另写第二套语义。
3. `src/p3/greedy.py`：真正动态的风险下降 Greedy，每步重算
   `L(s)=min(C_FN·p(s), C_FP·(1-p(s)))` 与
   `U(j|s)=L(s)-Σ_k q(k|s,j)·L(s⊕(j,k))-1`，并列取最小题号，`U ≤ 0` 不额外获得停止权。
4. `src/p3/eig.py`：期望信息增益选题，作为历史动态机制的对照，不改名、不混称风险下降。
5. `src/p3/split.py`：按答卷模式分组的 train/val/test 划分，并在 train 内再切 fit / inner-val。
   **split 先于 mask 与轨迹生成，外层 test 全程不读。**
6. `src/p3/exact.py`：2–8 题的独立递归最优解，用于合成环境对拍（`γ=1`，terminal bootstrap=0）。
7. `src/p3/model.py`：共同预测器（`HistGradientBoostingClassifier`），fit 分区内做**随机遮蔽训练**
   （`k ∈ {0,1,5,10,20,40}` 题可见，其余置缺失），未答任何题时统一返回 fit 集阳性率先验。
8. `src/p3/calibration.py`：Brier、log loss、可靠性分箱与按题数分层的校准诊断（含边际基线）。
9. `src/p3/stop_selection.py`：约束式停止器选参——同一 80 组网格下，每个方法在自己的
   inner-val 前缀矩阵上筛 `recall ≥ min_recall`、`specificity ≥ min_specificity`，
   再按 `(最省题, 更高召回, 更高特异, hi, lo, thr)` 取第一个；无可行解报 `infeasible`，不静默放宽。
10. `src/p3/smoke.py`：受限真实烟测编排（固定序 / 固定 K / 强固定序 / EIG / 动态 Greedy / 全阳 / 全阴 / 全答 R0），
    含 `Ledger` 额度账本：只 fit 一次、每策略执行前分配额度、
    `stopped_by ∈ {asks, episodes, wall, predictions, completed}`。
11. `src/p3/assoc.py`：`q(k|s,j)` 的两两条件平均实现（对齐 p2 语义）——无已答回边际，
    否则按互信息取至多 3 个已答项、对各自的条件分布取算术平均再归一；旧连乘版本作为
    `q_for_product` 保留，仅供对照，不再被 EIG / 动态 Greedy 使用。
12. `src/p3/strong_orders.py`：强固定题序适配（AUC / L1 / 固定 Greedy），算法与参数直接复用
    `p22.orders`，输入只有 fit 分区（`seed` 为本场 seed，`greedy_steps=40`，其余候选按 fit AUC 补齐），
    并给出可缓存的 `orders_fingerprint`（数据内容、fit 行号、p22/p3 源码 SHA、算法参数）。
    折内只有单一类别时该序不可用，如实登记而非伪造。
13. `src/p3/q_diagnostics.py`：多类 q 诊断（log loss / Brier / 可靠性分箱 / 与 fit 边际的配对差），
    策略无关的随机 mask 探针路径，按已答题数与罕见度分层；`overall` 另报
    `n_unique_states` / `n_subjects` / `independent_units="subject"`，重复状态不当作独立人群。
14. `src/p3/paired.py` + `scripts/paired_analysis.py`：冻结的一对方法（EIG 与 fixed_auc）的
    组级配对 bootstrap 后处理。输入是本地私有逐人证据文件，先逐项对拍原聚合，
    再按"完全作答模式组 / 同人组"整组重采样（组内记录一起进出、缺类 draw 记无效不填 0），
    个体级重采样只作敏感性。**本模块不训练、不重选阈值、不生成题序**。

    当前缺口：`outputs/smoke-1e338b9/` 只落盘聚合（`report.json` 的 `results` 是每策略一行，
    `results.csv` 13 行），没有逐人向量、没有模型文件，`save_model` 从未被脚本调用。
    因此配对区间**无法**从现有产物生成，详见 `EVIDENCE_GAP_eda3947.md`。
15. `src/p3/approx.py` + `scripts/approx_probe.py`：90 题函数近似 Q 学习的**入口准备**
    （不训练真实答卷）。状态 180 维 `[mask(90), masked_score(90)/4]`，未答的分数填 0 但 mask 保留，
    所以 `0 分` 与 `未答` 编码不同；动作 92 个 = 90 个 ASK + `STOP_POS` + `STOP_NEG`，
    ASK 严格掩码（已答与预算之后全部屏蔽，`N ≥ 40` 时只剩 STOP）。候选网络 180→64 ReLU→92，
    online/target 同构；平方损失、Adam `lr=1e-3`、batch 64、replay 20,000、
    每 4 个环境转移至多一次梯度更新、target 每 500 次更新同步、`ε` 从 1 线性降到 .1。
    TD 只对**实际执行**的动作计算，next-state max 只在合法动作中取，terminal 不 bootstrap，
    target 网络不接收梯度。`Budget` 先到停（episodes → asks → wall），checkpoint 保存
    online/target/config/计数。结构、学习率与预算都不在本轮搜索范围内。
16. `src/p3/real_adapter.py` + `scripts/real_adapter_check.py`：真实环境的**接线与零更新回放**。
    1-based 题号与 0-based 动作只在适配层转换（`STOP_POS=90`、`STOP_NEG=91` 不是第 91/92 题）；
    四道预算互相独立（episode / ASK / transition / gradient），更新前先查额度；
    `FrozenLearner` 让 `remember`、`maybe_update`、`backward`、`optimizer.step`、`sync_target`
    一旦被调用就抛错。CLI 参数是对冻结合同的复述，超出即退出码 2，不是扩额开关。
17. `src/p3/real_protocol.py` + `scripts/real_protocol.py`：两候选真实训练的 **prepare-only**
    信封（各 5,000 episode / 200,000 ASK / 205,000 transition / 25,000 update）与只读资产清单。
    入口从不训练，`training_authorized` 固定 `false`。

## 2. 契约摘要

- 状态 `s=(mask, values, N)`，未答为 `-1`，已答 0–4；`0 分` 与 `未答` 必须可区分。
- ASK 只揭示一题、收费 `c=1`；`N = B` 后 ASK 全部屏蔽，必须显式 STOP。
- 终止奖励：`-λ_FN·1[y=1,ŷ=0]/p_+ - λ_FP·1[y=0,ŷ=1]/p_-`，`p_±` 只从 fit 分区估计。
- 非法动作（越界 / 重复 / bool / 小数 / 字符串 / 预算耗尽 / terminal 之后再 step）抛 `ActionError`，
  不静默纠正，且不改变状态。
- R0 标签冻结：总分 ≥ 70，或正分题数 > 43，或任一主因子分数和 ≥ 该因子题数；附加 7 题只进总分与正分题数。
- 工作点预注册三档：`primary = 0.95/0.80`（主分析）、`secondary = 0.90/0.80`（次分析）、
  `dev = 0.80/0.80`（仅开发诊断，不得追称预注册）。默认 `primary`。
- 停止器工作点**按方法各自选择**（同一网格、同一约束），共享阈值只作消融对照；
  主方案 `min_items=0`，另报 `min_items=1` 敏感性（只报，不入搜索）。
- 额度口径互相独立：
  - `asks_used`：评估阶段真实揭示事件（含固定序/固定 K 的批量揭示）；
  - `predicted_reveals`：inner-val 选参与敏感性对照的前缀计算，另有独立上限 `max_predictions`
    （默认 `200000`）；上限在**预测之前**预留，不够就整块拒绝，绝不先算后判；
  - `reference_asks_theoretical = 90 × subjects_sampled` 与 `reference_rows_used`：全答参考成本，
    `reference_asks_counted = false`，不冒充环境 ASK；
  - `subjects_sampled`（抽样行数）与 `subjects_used`（真正执行过 episode 的行数）分别报告；
  - `partial_episodes` / `partial_asks`：被资源截断、未走完策略预算的 episode 及其已揭示题数，
    单列且不进入任何完整指标。
- 额度只按**完整预算**分配：剩余 ASK 不够一条完整预算时放弃该方法并记 `stopped_by="asks"`，
  不缩短策略预算、不把强制分类伪装成完整轨迹。
- 墙钟在拟合前后、每方法、每受测者、每题、每次选题与矩阵调用前后检查；自适应题序生成内部同样检查。
  拟合本身不可中断（软时限最大粒度）；进入拟合前已到期则直接返回中止报告，不新开拟合。

完整契约见 `SPEC.md`。

## 3. 运行

在仓库根目录（工作树 `scl90-phase3-dev`）执行：

```powershell
$env:PYTHONPATH="src;phase2_cost_sensitive/src;phase2_1_stop_audit/src;phase2_2_fair_baseline/src;phase3_policy_learning/src"
python -m pytest -q phase3_policy_learning/tests

python phase3_policy_learning/scripts/verify_environment.py --out phase3_policy_learning/outputs/synthetic

python phase3_policy_learning/scripts/audit_data.py --data "$env:SCL90_ANALYSIS_READY" --out phase3_policy_learning/outputs/audit

python phase3_policy_learning/scripts/smoke_baselines.py --data "$env:SCL90_ANALYSIS_READY" --seed 20261030 --workpoint primary --max-subjects 512 --max-episodes 5000 --max-asks 200000 --max-predictions 200000 --wall-seconds 7200 --expect-sha256 0889d014bc969eb8030ff4c30fa3088c304d402c7e8426a20db9f89929ea1f0c --out phase3_policy_learning/outputs/smoke

python phase3_policy_learning/scripts/q_diagnostics.py --data "$env:SCL90_ANALYSIS_READY" --seed 20261030 --max-subjects 256 --max-probes 1536 --out phase3_policy_learning/outputs/q_diagnostics

# 真实运行必须以进程级上限包住整次命令（含模型拟合、强序生成、选参与报告）
python phase3_policy_learning/scripts/run_bounded.py --timeout 7200 --out phase3_policy_learning/outputs/smoke-main/bound.json -- python phase3_policy_learning/scripts/smoke_baselines.py --data "$env:SCL90_ANALYSIS_READY" --seed 20261030 --workpoint primary --max-subjects 256 --max-episodes 5000 --max-asks 200000 --max-predictions 200000 --wall-seconds 7200 --expect-sha256 0889d014bc969eb8030ff4c30fa3088c304d402c7e8426a20db9f89929ea1f0c --out phase3_policy_learning/outputs/smoke-main/report.json --csv phase3_policy_learning/outputs/smoke-main/results.csv
```

`run_bounded.py` 到期直接终止整个进程树（退出码 124），并把 `timed_out`/`elapsed_seconds`/
`stdout_tail` 写进 `bound.json`；内部 Ledger 的逐步墙钟检查仍然保留，两者不是替代关系。
强序生成（约 2,841 次 LR 拟合）属于这条命令的一部分，不能当成"单次不可中断拟合"豁免。

`SCL90_ANALYSIS_READY` 必须显式指向 `analysis_ready.csv`；空路径不会自动搜索其他副本。
`audit_data.py` 支持 `--expect-sha256`，摘要不符会记为 `hard_failures` 并以退出码 1 结束。
`smoke_baselines.py` 同样支持 `--expect-sha256`（不符即退出码 1、不写报告），并在输出 JSON 的
`manifest` 里记录数据摘要/字节数/行数、解释器与依赖版本、`git_commit`。
`--workpoint` 选 `primary`/`secondary`/`dev`，`--min-recall`/`--min-specificity` 可显式覆盖，
`--max-predictions` 给 inner-val 预计算揭示设独立上限。

配对区间分析（后处理，需要本地逐人证据文件）：

```powershell
python phase3_policy_learning/scripts/paired_analysis.py --evidence phase3_policy_learning/outputs/evidence-replay/evidence.json --out phase3_policy_learning/outputs/paired.json --draws 2000 --seed 20261031 --expect-a 114,6,111,25,1431 --expect-b 117,3,105,31,1405 --individual-sensitivity
```

`--expect-a` / `--expect-b` 是 `tp,fn,tn,fp,total_asks`；对拍不上直接退出码 1 且不写结果。
输出只含聚合与区间，不写逐人行。

逐人证据由**取证性重放**补出（`reviews/DECISION_82377a1_EVIDENCE_REFIT.md` 授权的一次性例外）：

```powershell
python phase3_policy_learning/scripts/run_bounded.py --timeout 900 --out phase3_policy_learning/outputs/bound-evidence-replay.json -- python phase3_policy_learning/scripts/evidence_replay.py --data "$env:SCL90_ANALYSIS_READY" --expect-data-sha256 0889d014bc969eb8030ff4c30fa3088c304d402c7e8426a20db9f89929ea1f0c --original-report phase3_policy_learning/outputs/smoke-1e338b9/report.json --out-dir phase3_policy_learning/outputs/evidence-replay --max-subjects 256 --max-episodes 512 --max-asks 20480 --max-prefix 20480 --wall-seconds 780 --expect-a 114,6,111,25,1431 --expect-b 117,3,105,31,1405
```

`evidence_replay.py` 的冻结字段（`train_seed`、模型参数、mask、先验、per-method 停止器、
`model_params_hash`、`order_fingerprint`）全部从 `--original-report` 读取，不用当前默认值猜补；
`HGB.fit` 恰好一次、`LR.fit=0`、不重跑 inner 选参；模型与逐人证据在汇总前落盘，
任一项身份或聚合校验不符即停（退出码 1）且不重试。

从本轮起，普通烟测也能**自带**逐人证据，不必事后重训：给 `smoke_baselines.py` 加
`--evidence-dir <空目录>`，run 会在拟合后立刻写模型、在策略运行前写划分/题序/停止器，
随后按方法追加逐人行。开关默认关闭；打开与关闭的数值结果完全相同（有测试对拍）。

```powershell
python phase3_policy_learning/scripts/run_bounded.py --timeout 7200 --out phase3_policy_learning/outputs/second-split/bound.json -- python phase3_policy_learning/scripts/smoke_baselines.py --data "$env:SCL90_ANALYSIS_READY" --seed 20261031 --workpoint primary --max-subjects 256 --max-episodes 5000 --max-asks 200000 --max-predictions 200000 --wall-seconds 7200 --expect-sha256 0889d014bc969eb8030ff4c30fa3088c304d402c7e8426a20db9f89929ea1f0c --evidence-dir phase3_policy_learning/outputs/second-split/evidence --out phase3_policy_learning/outputs/second-split/report.json --csv phase3_policy_learning/outputs/second-split/results.csv
```

合成任务上的最小长期价值验证（独立于真实数据，不读 `analysis_ready.csv`）：

```powershell
python phase3_policy_learning/scripts/toy_value.py --out-dir phase3_policy_learning/outputs/toy-value --seeds 0,1,2 --episodes 10000 --wall-seconds 300
```

`toy.py` 定义两个精确可解任务（信息协同 XOR、简单控制），用表格 Q-learning 从抽样经验学习，
再按已知联合分布**精确**评估冻结策略。全局上限写死在模块里（≤60,000 episode、≤180,000 ASK、
300 s），脚本拒绝扩额度；输出目录已存在即拒绝。它只回答"学习机制能否在小任务上学到长期价值"，
不是 SCL-90 证据。

90 题**函数近似**入口的受限合成探针（需要任务独立环境，见 `.venv-approx`）：

```powershell
phase3_policy_learning/.venv-approx/Scripts/python.exe phase3_policy_learning/scripts/approx_probe.py --out-dir phase3_policy_learning/outputs/approx-probe --episodes 5000 --asks 15000 --wall-seconds 300
```

探针把两个 toy 任务的三道题填入 90 题编码，其余 87 个 ASK 动作屏蔽，用同一个网络路径走一遍
编码 / 掩码 / 单动作 TD / target 同步 / checkpoint。它**默认拒绝真实答卷**：`--real-input` 只会
打印拒绝原因并以 2 退出；上限（≤5,000 episode、≤15,000 ASK、300 s）同样写死在 `approx.py` 里。
小预算只检验机制，不要求学到近最优，也不构成 SCL-90 证据。

真实适配器的**唯一一次零更新回放**（合同参数不可扩额，超限即退出码 2）：

```powershell
python phase3_policy_learning/scripts/run_bounded.py --timeout 300 --out phase3_policy_learning/outputs/real-adapter-check/bound.json -- phase3_policy_learning/.venv-approx/Scripts/python.exe phase3_policy_learning/scripts/real_adapter_check.py --data "$env:SCL90_ANALYSIS_READY" --meta phase3_policy_learning/outputs/second-split/evidence/meta.json --source-report phase3_policy_learning/outputs/second-split/report.json --expect-sha256 0889d014bc969eb8030ff4c30fa3088c304d402c7e8426a20db9f89929ea1f0c --seed 20261103 --subjects 32 --budget 40 --max-asks 1280 --max-transitions 1312 --wall-seconds 300 --out phase3_policy_learning/outputs/real-adapter-check
```

两候选真实训练的 **prepare-only** 信封与只读资产清单（从不训练）：

```powershell
python phase3_policy_learning/scripts/real_protocol.py --run-dir phase3_policy_learning/outputs/second-split --out phase3_policy_learning/outputs/real-protocol/protocol.json
```

## 4. 产物

- `outputs/audit.json`：行数/列数/schema、R0 双算法对拍、重复模式、四块划分摘要、文件 SHA256。
- `outputs/synthetic/env.json`：解释器、依赖版本、常量与数据可用性。
- `outputs/smoke.json` / `outputs/smoke.csv`：策略对照结果、每方法停止工作点、校准诊断
  （`calibration.by_method` 与 `calibration.fit_prior_baseline`，作用域仅 inner-val）、
  `config.order_fingerprint` / `config.order_fingerprint_detail`、
  `limits.order_generation_seconds` 与 `limits.order_lr_stats`（AUC/L1/Greedy 各自耗时与实测 LR 拟合次数）、
  额度账本与诊断。结果行带 `role`（`primary` 五条 / `auxiliary` 十条），并报 `tp/fn/tn/fp`、
  `median_asks`/`p90_asks`/`p95_asks`、`zero_ask_rate`、`hit_budget_rate`、`n_subjects`。
- `outputs/q_diagnostics.json`：q 的多类诊断（`scope="random_mask"`），
  仅聚合指标，不含逐人答卷。
- `outputs/paired.json`：组级配对 bootstrap 的点估计、百分位区间、有效/无效 draw 数与组大小分布。
  `outputs/smoke-1e338b9/` **不足以**生成它（只有聚合、没有逐人向量与模型），
  逐人证据由 `evidence_replay.py` 的取证性重放补齐。
- `outputs/evidence-replay/`：`report.json`（身份校验、聚合对拍、manifest、退出原因）、
  `evidence.json`（逐人一行，仅本地）、`model.pkl`（重新拟合的模型序列化，仅本地）。
  三者都标注"新取证产物，非原运行产物"；`outputs/` 已被 `.gitignore` 忽略，不进入提交。
- `--evidence-dir` 目录（仅本地）：`model.pkl`（拟合后立即写）、`meta.json`（划分索引、
  模式组与全零落点、题序及其 SHA、每方法停止器与可行性）、`per_person.jsonl`（按方法追加）、
  `paired_input.json`（`paired.py` 可直接读取）、`summary.json`。目录已存在即拒绝执行。
- `outputs/toy-value/`（仅本地）：`report.json`（两任务各 seed 的冻结策略值、精确最优值、
  一步 Greedy 值、错误率、regret、实际 ASK、置换映射、源 SHA）与 `q_tables.json`（学到的 Q 表）。
  合成数据可公开，但这两个文件仍留在被忽略的 `outputs/` 下，不进入提交。
- `outputs/approx-probe/`（仅本地）：`report.json`（依赖版本、源 SHA、冻结配置、预算与先到停原因、
  四项入口检查、每格 episode/ASK/梯度/target 同步/Q 值范围/参数有限性/checkpoint 名）
  与 `agent-seed*-*.pt`（online/target/config/计数）。同样被 `.gitignore` 忽略。
- `outputs/real-adapter-check-<sha>/`（仅本地）：`bound.json`（外层进程的退出码、耗时、是否超时）、
  `report.json`（合同参数与冻结值、24 项 identity/资源/对拍检查、两套 λ 的混淆计数与平均终止奖励、
  资源账本、源 SHA）、`per_person.jsonl`（32 条逐人轨迹）、`ask_log.jsonl`（每次 ASK 的题号与奖励）、
  `agent.pt`（回放前冻结的 online/target 权重 + 配置 + 来源；report 里的 `checkpoint` 段给出其 SHA）。
- `outputs/real-protocol-<sha>/protocol.json`（仅本地）：两候选 prepare-only 信封
  （`training_authorized=false`）、只读资产清单（present/missing/not_applicable 与 hash）、
  `executed.training=false`。

## 5. 结论边界

- 机制层（环境、停止器、R0 对拍、分组划分、泄漏、精确解、混淆矩阵）由 `tests/` 覆盖，
  其中停止器与 p21 逐点对拍、R0 与 `scl90ml.data.compute_r0_labels` 逐位对拍。
- 真实层是**受限烟测**，证明管线在真实数据上可运行、上限与分区纪律被遵守，
  **不证明** Phase3 有学习收益。动态 Greedy 无收益不能推出长期无收益。
- 第二划分检查（`DIAGNOSTIC_SECOND_SPLIT.md`）只给稳定性线索：同一个 0.95/0.80 工作点
  在两个划分上给出不同的可行集合（第二划分 `eig`/`dynamic_greedy`/`fixed_asc` 均不可行），
  因此没有第二份配对区间；两个划分来自同一批答卷，**不能**相加成 512 个独立受测者。
- 首版真实烟测暴露的共同预测器空状态低概率问题，已由随机遮蔽训练 + 空状态回退 fit 先验修复；
  该版结果是在修复前产出的，**不再代表当前实现**。
  修复后按限定复核放行跑过一次 256 行诊断（`DIAGNOSTIC_cc0cb90.md`）：零题概率等于 fit 先验，
  自适应方法恢复工作，管线按冻结额度跑完。该诊断只检查管线与校准，
  **不证明**方法优劣，也没有 512 行全量或重复运行。
- 固定序 `asc`/`balanced`/`desc` 只是简单顺序基线，**不能**当作已复现的 AUC/L1/Greedy 强基线。
  强固定题序（`fixed_auc`/`fixed_l1`/`fixed_greedy`）已按 p22 算法在 fit 分区上适配，并通过合成对齐测试；
  在 `83f6832` 的 256 行主对照里各跑过一次（`DIAGNOSTIC_1e338b9.md`），
  但只有单一工作点、单一 seed，仍不能称"最强基线已复现"。
- 90 题函数近似入口（`approx.py`）**只到机制层**：编码、动作掩码、单动作 TD、target 同步、
  checkpoint 与预算先到停有测试与一次受限合成探针覆盖；探针把 toy 三题嵌入 90 题、
  其余 ASK 屏蔽，只证明接口与数值路径可用，**不证明**在这个小预算下学到了近最优，
  也不证明真实答卷上可学或有收益。真实训练未获授权，`--real-input` 默认拒绝。
- `q(k|s,j)` 已从连乘写法改为 p2 的「两两条件分布平均」，独立题不再被重复强化；
  EIG 与动态 Greedy 共用这一份 q。旧诊断结果是用旧 q 产出的，不能与新版混比。
- 真实适配器（`real_adapter.py`）的零更新回放**只证明接线与执行纪律**：32 条轨迹的动作由位置脚本决定，
  混淆计数（tp/fn/fp/tn）与模型输出无关；0 更新、权重指纹不变、四道预算各自生效。
  它不证明该网络在本任务上学到了任何东西，两候选真实训练的预算仍为
  `pending approval; not executable`，入口默认拒绝训练。
  随机 mask 诊断已在真实 inner 跑过一次（1,536 probes / 1,163 唯一状态 / 256 受测者，见 `DIAGNOSTIC_1e338b9.md`）。
- 资源估算（15 个策略：6 条固定序 + 4 条固定 K + 2 条自适应 + 3 条零询问/全答参考）：
  256 评价行 ≈ 3,840 episodes，仍在 5,000 上限内；强序各 40 题满跑时额外约 30,720 ASK。
  512 行 × 15 = 7,680 episodes > 5,000，**必然截断**，因此正式对照前需先按策略裁剪或提高 episode 上限
  并重新报备，不能默认旧额度够用。
- 题序生成是**第三类成本**，与共同预测器的一次 fit 分开计：
  - AUC 序：1 次全特征打分，`O(n_items · n_fit)`。
  - L1 序：`4 个 C × 5 折 + 1 次全量` = 21 次 `LogisticRegression`（liblinear，90 特征，约 8.5k 行）。
  - 固定 Greedy：`greedy_steps × 剩余题数` ≈ 40 × 平均 70 ≈ 2,800 次 `LogisticRegression`（lbfgs，
    每次 1–40 个特征、约 6.8k 行）。这是三条强序里最重的一项，真实执行前单独预留时间，
    不得与 `max_predictions`（前缀揭示）混算。
  实测（合成 600 行、`greedy_steps=3`）整场约百秒量级；真实 8.5k 行、40 步时按行数线性外推需单独计时。
