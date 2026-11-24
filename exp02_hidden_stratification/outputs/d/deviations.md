# deviations — EXP-02D（动态选题与长期价值）

> 只记录**与 `RESEARCH_SPEC_ROUND2.md` / 派单原文 / `OUTPUT_CONVENTIONS.md` 有出入**的地方及影响。
> 时间均为本机 2026-11-24（UTC+8）。数值一律来自 `outputs/d/*.csv`，不手抄。

## D1｜新增两个模块（不改他人才产）

- `src/exp02/d_planning.py`（解析式探针 + 目标函数 + 有限视野规划策略）
- `src/exp02/d_harness.py`（模型构造、策略注册表、轨迹缓存、指标层、出表规范封装）
- 新增脚本：`scripts/run_01_d_e_selftest.py`、`scripts/d_00_declare.py`、`scripts/d_01_runs.py`、
  `scripts/d_02_report.py`、`scripts/d_03_figures.py`。
- 未修改 `config.py / data.py / env.py / policies.py / probe.py / evaluate.py / viz.py` 的既有内容。
- 影响：无接口冲突；`env.run_batch` 仍是权威回放实现，本模块的 `run_trace` 与它逐位一致（自检 S6）。

## D2｜用**解析式 logit**替代逐次 `predict_obs`（等价性已验证，不是近似）

`probe.predict_after()` 每题要跑 5 次稀疏前向；多步规划需要 10³~10⁵ 次。改用
`logit(x_j=v) = logit_now − W[j,0] + W[j,v+1]`（`W=coef.reshape(90,6)`）后：
- S1 `max|Δp| = 2.1e-06`（相对 `predict_obs`），S2 `2.7e-06`（相对 `predict_after`）；
  残差全部来自 `probe.encode_obs` 的 **float32** 稀疏矩阵，不是模型差异；
- S6 `run_trace` 与 `env.run_batch` 的题号/作答完全一致、概率 `max|Δp| = 2.2e-06`。
- 影响：只影响计算速度；不影响任何阈值、判定或指标。

## D3｜跨臂统一阈值 τ_plan 废弃，改为"同特异度 + 阈值无关目标"（**重要**）

- **初版**（20:00 前后）：按预注册用 `fixed_high_value@K=20` 在 calib 上满足 spec≥0.90 的阈值
  作为所有臂统一的 τ_plan（0.3361），规划目标为固定 τ 的期望损失
  `λ_FN·p·1{p<τ} + λ_FP·(1−p)·1{p≥τ}`。
- **问题（实测）**：该目标在 p<τ 一侧恒等于 `λ_FN·p`（随 p 单调降），"最优选题"退化成
  "把 p 推向 0"；且各臂的 p 尺度差异极大（calib 上各臂 spec≥0.90 阈值从 **0.165 跨到 0.938**），
  同一个 τ 在不同臂上不可比。
- **修正**：(a) 规划目标改为**与阈值无关**的贝叶斯期望代价
  `g(p) = min(λ_FN·p, λ_FP·(1−p))`（λ=5:1，隐式判定点 1/6；λ=1:1 时退化为
  `min(p,1−p)`，即规范 2.5 的"单步分类收益"）；(b) 评价侧给出三条决策规则：
  `cost_tau`（所有臂同一 τ=1/6）、`matched_spec90`、`matched_spec95`（每臂每 K 在 calib 上取阈值）。
- **影响**：全部 D 轨迹重算（v4 算法）；结论以 `matched_spec90` 为主、`cost_tau` 为敏感性。
  已跑过的、用旧目标产生的缓存全部作废（缓存键含 `algo` 版本，不会误用）。

## D4｜视野对照家族用**同一目标**，只改 horizon

- 依据：规范 2.10 禁止"仅凭单步信息增益排名变化就认定长期价值"，也不允许"因某个两步策略不佳
  否定全部长期策略"。因此 `one_step_gain`（h=1）/`plan2`（h=2）/`plan3`（h=3）三者用**同一个**
  目标 `min(p,1−p)`，唯一差别是 horizon；`plan2_hardrisk` 与 `one_step_hardrisk` 另成一对
  （同目标、同 γ，只改 horizon）。
- `one_step_cost` 作为**独立臂**保留（代价目标、λ=5:1），不参与 horizon 对照。

## D5｜候选池与 fanout 的选择（规范 2.10 要求报告）

| 项 | 取值 | 依据 |
|---|---|---|
| 一级候选池 `pool` | 25（敏感性 10/50） | 与 `probe.candidate_pool` 同口径（MI 之和降序） |
| level-1 展开 `beam` | 6（plan3 用 4） | Beam Search；见自检 S7b 与耗时 |
| 深层候选 | 上一层**按本层值排序后**前 `branch_cand` 个（plan2=6，plan3=4） | 初版按"MI 序前 k 列"切片，会把池大小与深层覆盖率耦合成伪效应；已改为按值重排（v4） |
| `inner_beam`（h=3 内层） | 2（plan3 用 1） | 控制 fanout |
| 每步 fanout | h=1 全池 25；h=2 30 个左上分支；h=3 ≈90 分支 | `PlanPolicy.last_stats` |

**候选池效应（实测，`d_candidate_pool_effect.csv`，K=20，同特异度 0.90）**：
`plan2`：pool 10 → 召回 0.9132；pool 25 → 0.8815；pool 50 → 0.7947。
方向是"池越大越差"，与直觉相反，已在 SUMMARY §5 解释（代理目标与终端判据错位，
且池越大越能强化"确认阴性"式选题）。**该效应在 plan3 上同向（0.8762 → 0.8635）**。

## D6｜`plan3` 的 fanout 小于 `plan2`（削弱了 h=3 的公平性）

- `plan3`：`beam=4, branch_cand=4, inner_beam=1`（40 题 90 步实测 ~29 s/40 步，n=2,156）。
  若与 `plan2` 同 fanout（6/6/2），单次 40 步回放约需 2 分钟，全网格不可行。
- 影响：**不能**据此断言"三步视野不如两步"，只能说"在本 fanout 预算下没有观察到三步的额外收益"。
  已在 SUMMARY 的"结论边界"里写明。

## D7｜轨迹缓存写在 `private/runs/`（不入库）

- 逐人数组（题号/作答/概率）用 `np.savez_compressed` 写到
  `exp02_hidden_stratification/private/runs/`，经 `config.assert_private_path` 硬闸；
  缓存键含 split / 行数 / 受测者哈希 / 策略描述（含 `algo` 版本）。
- `outputs/d/` 下只放聚合表：无 `record_id`、无 `pattern_hash`、无 90 题原始作答。
- 影响：无；隐私边界与 t4 的约定一致（自检 S9 实测隐私闸对 `outputs/d/` 抛错）。

## D8｜新增 `d_group_recall.csv` 与 `d_horizon_paired.csv`（规范清单外）

- 规范 2.10 只要求 4 张表。额外两张是为了满足 `OUTPUT_CONVENTIONS.md`：
  逐亚组表必须带 `positives/gate_recall`（→ `d_group_recall.csv`），
  视野对照必须给配对 CI（→ `d_horizon_paired.csv`）。
- 影响：只增不减，原 4 张表的列名与内容未变。

## D9｜`worst_group_recall` 未使用，改由 `d_harness.worst_primary()` 计算

- 原因：r-seq 报告 `worst_group_recall` 在缺 `positives` 列时门槛静默失效；
  本模块自建 `group_table()`（显式 `positives/gate_recall/gate_records`）+
  `worst_primary()`（显式 `min_n=C.MIN_N_INFER`，缺列直接抛错）。
- 影响：val 上仅 **G3(439)/G7(358)** 阳性数≥300 参与"最差亚组"，G5(58)/G6(75)/G2(15) 只作计数；
  表里用 `n_groups_used` / `excluded_from_worst` 标明，**不得**读成"G3 比所有群体都差"。

## D10｜所用 `evaluate.py` 版本

- `v1.1.1`，SHA256 = `7c89e057…1a44`（每次运行在 `outputs/d/_report_meta.json` 里记录当时哈希）。
- 使用范围：`binary_metrics`、`threshold_for_specificity`（含 `degenerate`）、
  `cluster_bootstrap_metric`、`cluster_bootstrap_paired`、`mcnemar_exact`、`delta_equivalence`、
  `n_gate`、`require_scope_column`。未使用 `worst_group_recall`、未使用 `metrics_at_specificity`。
- `p_two_sided` 已删除：表中用 `p_value_recommended`（McNemar 精确）+ CI，
  `p_boot_descriptive` 只作描述列。

## D11｜预注册文件的时间线（可追溯）

1. `_plan_declaration.json` 首次写入 20:0x（预算/臂/δ/等效性规则）；
2. 20:2x 因 D3/D4 修订（目标函数与决策规则）**在看 val 任何指标之前**重写，加入
   `note_tau_plan_retired` 与 `objective_horizon_family`；
3. `_plan_params.json` 保留首版的 τ_plan 值（0.3361）作为审计痕迹，但**不再进入**任何目标函数；
4. `d_01_runs.py` 的 `_run_log.json` 记录每次回放的步数与耗时。
