# exp02_hidden_stratification — 共享模块（EXP-02 全部子实验的地基）

> 规范来源：`../RESEARCH_SPEC_ROUND2.md` 第 0 部分与 2.2–2.6。
> 本目录只放**共享模块 + 自检 + 示例**；各子实验的脚本与产物放进各自的
> `scripts/a_*`、`scripts/b_*`… 与 `outputs/{a,b,c,d,e}/`。

## 0. 环境

```powershell
$env:PYTHONPATH = "exp01_intrinsic\src;exp02_hidden_stratification\src"
$env:PYTHONIOENCODING = "utf-8"
cd scl90-dynamic-selection
```

数据：`exp01.data.get_dataset()`（只读 + SHA256 校验，14,371 × 90）。
`SCL90_ANALYSIS_READY` 可覆盖路径。

## 1. 三条硬纪律（不是建议）

1. **策略与分类器只能读 `env.observe(state)`**。真实模式、完整总分、未答题分数
   只能出现在三个地方：环境反馈（`step`）、训练监督（train-only）、事后评价
   （`env.post_hoc`）。`observe` 的返回值里未答位置恒为 `NaN`，所以"忘了看掩码"
   会立刻被 NaN 传染，不会静默变成 0 分。
2. **未答 NaN ≠ 已答 0 分**。编码见 `probe.encode_obs`：未答=0 号编码，已答 0 分=1 号编码。
   禁止 `np.nan_to_num(scores, nan=0)`。
3. **逐人产物只写 `outputs/_traces/` 或 `private/`**。`config.assert_private_path`
   会拒绝对其它路径的写入；`.gitignore` 已排除这两处与 `outputs/cache/`。

## 2. 模块接口（最终签名）

### config
```python
BUDGETS_K = (5, 10, 15, 20, 30, 40)      # EXP-02A/D 固定题量
BUDGETS_L = (1, 3, 5, 10)                # EXP-02C 追加复核
BUDGET_MAX = 40; FULL_LENGTH = 90
MIN_N_INFER = 300; MIN_N_EXPLORE = 80    # 预声明样本量门槛
ALPHA = .05; FDR_Q = .05; BOOTSTRAP_REPS = 1000; BOOTSTRAP_SEED = 20261124
PRIMARY_GROUPS = ("G3","G5","G6","G7"); EXPLORATORY_GROUPS = ("G2",)
HARD_POSITIVE_GROUPS = ("G3","G5","G6","G7"); HARD_BOUNDARY_QUANTILE = .25
SPEC_CONSTRAINTS = (.90, .95); RECALL_TARGETS = (.95,.97,.98,.99); SPEC_MATCH_TOL = .01
DELTA_MIN_RECALL = .02; DELTA_MIN_SPEC = .02; DELTA_MIN_ITEMS = 1.0
SEEDS = (20261021, 20261022, 20261023, 20261024); SPLIT_SEED = 20261021
CALIB_FRACTION_OF_TRAIN = .30; CALIB_SEED = 20261022
REPORT_SPLIT = "val"; FINAL_SPLIT = "test"; DEV_SPLIT = "train"

ORIGINAL_ORDER = "original_order";       RANDOM = "random"
FIXED_HIGH_VALUE = "fixed_high_value";   STATIC_GREEDY = "static_greedy"
DYNAMIC_GREEDY = "dynamic_greedy";       HISTORICAL_RL = "historical_rl"
RULE_AWARE_REF = "rule_aware_ref"
POLICY_NAMES / FIXED_POLICIES / DYNAMIC_POLICIES / PURE_DATA_DRIVEN_POLICIES / RULE_INFORMED_POLICIES
REVIEW_* 常量与 REVIEW_STRATEGIES（EXP-02C 的 8 个复核策略）
NOT_COMPARABLE = "not_comparable"; OK = "ok"; DEGRADED = "degraded"

ensure_dirs() / is_private_path(p) / assert_private_path(p) / trace_path(run, tag)
```

### data
```python
get_dataset(seed=SPLIT_SEED) -> exp01.data.Dataset      # 只读转发
flip_distance_status(seed) -> dict                      # {'status','source','coverage','positive_median','sd',...}
get_flip_distance(ds) -> (n,) float                     # R6 精确 MILP，行序与 ds 一致；不可用则全 NaN
flip_distance_standardization() -> dict                 # {'train_mean':12.86,'train_sd':23.20,'n_train':10060}
build_strata(ds) -> DataFrame                           # 事后分层（见下）
hard_positive_mask(ds, tier="primary"|"near_boundary", strata=None) -> bool (n,)
strata_summary(ds, strata=None) -> DataFrame            # 各层 N / 阳性数 / gate
calib_view(ds) -> (n,) object {'fit','calib','val','test'}
split_view(ds, "fit"|"calib"|"val"|"test"|"train") -> ids
view_counts(ds) -> {'fit':7042,'calib':3018,'val':2156,'test':2155,'train':10060}
availability_report(seed) -> dict                       # 写进各 SUMMARY 的「数据可用性」
```
`build_strata` 列：`split, group, y, total, pst, max_factor_mean, n_conditions,
condition_share, single_vs_multi, severity_quintile(1..5), flip_distance,
flip_distance_z, flip_bin(<=1/2-5/6-10/11-20/21-40/>40/NA), margin_min_satisfied,
margin_quantile_pos, trigger_factor, hard_positive, hard_near_boundary, pattern_size,
stratum_key`。
**全部是事后标签**，禁止进入策略/特征。

**困难阳性子群的操作化定义**（两个层级都用 `flip_distance`，R6 修正后）：

| 层级 | 定义 | n（全量） |
|---|---|---|
| `hard_positive` | `y==1 且 group ∈ {G3,G5,G6,G7}` | 6,218 |
| `hard_near_boundary` | 前者中 `flip_distance ≤ 子群 25% 分位`（阈值 4.0 分；因整数并列实际占 29.6%） | 1,839 |

`margin_min_satisfied` / `margin_quantile_pos` 只作描述性列，**不参与**困难子群定义。
阈值与规模见 `build_strata(ds).attrs["hard_fd_threshold"] / ["hard_positive_n"]`。
`hard_near_boundary` 里 G3 占 61.3%、G6 占 20.8%——贴线的困难阳性绝大多数是 G3。

### env
```python
e = SequentialEnv(ds, split="val")
e.ids                                  # 该 split 的行号
e.sample_ids(n=None, seed=0, groups=None, positive=None, view="fit"|"calib")
state = e.reset(ids=None, n=None, seed=0)
scores, state = e.step(state, items)   # items: (n,) 1-based，也可标量；就地更新 state
obs   = e.observe(state)               # {'scores','answered','n_asked','order','Z'} — 唯一合法通道
e.remaining(state); e.candidates(state)
post  = e.post_hoc(state)              # y/group/total/pst/max_factor_mean/margins/pattern_hash —— 只事后用
e.truth_matrix(state)                  # 完整答卷，环境内部/事后专用

res = env.run_batch(e, ids, policy, k_max, probe=pr, calibration=cal, threshold=.5,
                    stop_fn=(obs, p) -> (bool (n,), reason (n,)), meta={})
res.ids / .items / .answers / .p / .n_asked / .stop_step / .stop_reason / .pred
res.record(i)                          # 按 stop_step 切过的单条记录
env.write_traces(e, res, run="a_k10", strategy=pol.name, append=False, meta={...})
env.read_traces(path)
```
`run_batch` 语义：**停止的受测者在后台继续被提问**（回放无成本），只有
`[:stop_step]` 进入记录与指标；不需要早停时不要传 `stop_fn`（EXP-02A 要求关闭早停）。

### policies
```python
olpolicies.build(name, ds=..., probe=..., seed=..., k_max=..., pool=...)
policies.build_all(ds, probe=None, seed=..., include=(...)) -> (dict, status)
policies.OriginalOrderPolicy()
policies.RandomPolicy(seed)
policies.FixedHighValuePolicy.build(ds)                # train-only，自动断言
policies.StaticGreedyPolicy.build(ds, k_max=40, seed=..., force=False)   # 缓存 22s
policies.DynamicGreedyPolicy(probe, pool=25)
policies.RuleAwareRefPolicy()                          # route="rule_informed"
policies.historical_rl_status() ; policies.not_comparable_row()
p.next_item(obs) -> (n,) 1-based; p.reset(n); p.order()（仅固定题序）; p.describe()
```
`fixed_high_value` / `static_greedy` 只用训练集（`build` 内部断言 + `outputs/cache/*.json`
落盘 provenance）。`static_greedy` 的 k=40 题序已预生成并缓存。

`historical_rl` = **not_comparable**：仓库里唯一的 Q-learning 只在 3 题二值合成任务上跑过
（`dev/phase3-constrained-replay:src/p3/toy.py`，不读 `analysis_ready.csv`），
真实数据上的 DQN 从未训练（`training_authorized=false`），且其 q 与经验条件分布不符
（0.941 vs 0.800）。`HistoricalRLPolicy()` 直接抛 `PolicyUnavailableError`。
详见 `outputs/x/historical_rl_status.json`。

### probe
```python
probe.encode_obs(obs) -> (n,540) csr        # 90×6：0=未答，1..5=已答 0..4
probe.encode_z(Z)
probe.MaskedProbe.fit(ds, ids=None, seed=..., C_reg=.5, n_draws=2, split="train")
pr.predict_obs(obs) -> (n,);  pr.predict_z(Z)
pr.answer_weights(obs, item) -> (n,5)       # P(x_item=v | 已答)
pr.predict_after(obs, item) -> (n,5)
pr.gain(obs, item);  pr.greedy_choice(obs, pool=25) -> (n,) 1-based
probe.PlattCalibrator().fit(p, y).transform(p)     # 标准 Logistic Calibration
probe.brier / log_loss_score / ece / reliability_table / calibration_report
# 泄漏审计
probe.audit_mask_consistency(encode_fn, obs)       # 未答位置放垃圾值，特征必须不变
probe.detect_feature_leak(feats, ds=, rows=, y=)   # 抓 total/pst/max_factor_mean/标签入特征
probe.assert_no_feature_leak(...);  probe.LeakageError
probe.leaky_encoder_using_raw_scores(obs)          # 故意违规的编码器（负控用）
```

### evaluate
```python
evaluate.binary_metrics(y, pred=None, score=None, info_scope="answered_k")
evaluate.group_metrics(y, pred, group, score=None, info_scope="answered_k")
evaluate.worst_group_recall(df, groups=PRIMARY_GROUPS, min_n=300)    # 缺 positives 列 → KeyError
evaluate.threshold_for_specificity(y_cal, s_cal, .90)       # 含 feasible / degenerate
evaluate.metrics_at_specificity(y, s, .90, threshold=None)   # None → 自选阈值 + UserWarning
evaluate.matched_specificity_compare(y_cal, {name: s}, y_eval, {name: s}, .90)
evaluate.cluster_bootstrap_metric(clusters, y, pred, metric="recall", reps=1000)
evaluate.cluster_bootstrap_paired(clusters, y, pred_a, pred_b)   # CI + p_mcnemar + p_boot_descriptive
evaluate.mcnemar_exact(y, pred_a, pred_b)                    # 逐受测者配对检验（正式 p 值）
evaluate.fdr_table(df, p_col="p_value")                      # BH-FDR
evaluate.n_gate(n); evaluate.safe_ratio(num, den); evaluate.delta_equivalence(diff, lo, hi, .02)
evaluate.summarize_across_seeds(df, keys); evaluate.effective_n(y, group, clusters)
evaluate.check_lengths(clusters=cl, y=y, pred=pred)          # 长度不等 → ValueError
evaluate.split_by_scope(df); evaluate.require_scope_column(df)    # 按 info_scope 分表
```
`clusters` 一律传 **`ds.pattern_hash[ids]`**。记录级 i.i.d. bootstrap 的 CI 会窄约 40 倍。

**r-seq 独立校验后的口径（v1.1，2026-11-24，逐条已验证）**

| 项 | 口径 |
|---|---|
| 长度校验 | `clusters`/`y`/`pred` 长度不等 → `ValueError`（不再"点估计用全量、CI 只用部分"） |
| 最差亚组门槛 | 缺 `positives` 列 → `KeyError`；跳过门槛必须显式 `min_n=None`，返回 `gate_applied=False` |
| 阈值可行性 | `feasible` 与返回阈值的**真实特异度一致**；只有全判阴才达标时 `feasible=True, degenerate=True, recall=0` |
| 自选阈值 | `metrics_at_specificity(threshold=None)` 发 `UserWarning` + `threshold_selected_in_sample=True`；正式报告必须传 calib 阈值 |
| 门槛标签 | `gate_recall`（按阳性数，召回用）/ `gate_records`（按记录数，AUC·特异度用）；**裸 `gate` 已移除**（误用即 `KeyError`，见 deviations D12） |
| 配对 p | `p_mcnemar`（正式）+ `p_boot_descriptive`（描述性，不得单独当 p 报）；`p_two_sided` 已删除 |
| `info_scope` | 默认 `"answered_k"`（可部署）；`"full90"` → `usable_for_deployment=False` + 告警文案；混 scope 汇总表必须 `split_by_scope`。`cluster_bootstrap_*` 的结果也带此字段 |
| `pr_auc` | 实为 **average precision**（sklearn 口径），附 `pr_auc_kind="average_precision"` |

### viz
`setup_style()`、`save(fig, name, sub)`、`plot_lines / plot_bars / plot_hist /
plot_frontier / plot_scatter`。图存 `outputs/figures/<sub>/`。

## 3. 标准用法（复制改）

```python
from exp02 import config as C, data as D, env as E, policies as P, probe as Q, evaluate as V

C.ensure_dirs()
ds = D.get_dataset()
e  = E.SequentialEnv(ds, "val")                     # 报告只用 val；test 只在 Lead 汇总时读
ids = e.sample_ids(2156, seed=C.SPLIT_SEED)

pr = Q.MaskedProbe.fit(ds)                          # train-only
pol = P.FixedHighValuePolicy.build(ds)              # train-only

res = E.run_batch(e, ids, pol, k_max=10, probe=pr, threshold=0.5)   # 不传 stop_fn = 关闭早停
post = e.post_hoc(res.state)
p_at_stop = res.p[np.arange(len(ids)), res.stop_step]
pred = (p_at_stop >= 0.5).astype(int)

V.binary_metrics(post["y"], pred=pred, score=p_at_stop)
V.group_metrics(post["y"], pred, post["group"], score=p_at_stop)
V.cluster_bootstrap_metric(post["pattern_hash"], post["y"], pred, metric="recall")

E.write_traces(e, res, run="a_fixed_high_value_k10", strategy=pol.name, append=False)
```

## 4. 自检与示例（先跑这两个）

```powershell
python exp02_hidden_stratification\scripts\run_00_sanity.py     # 66 项，含 4 个负控
python exp02_hidden_stratification\scripts\demo_env_smoke.py    # 单受测者全链路
python exp02_hidden_stratification\scripts\demo_env_smoke.py --n 5 --k 12
```
`run_00_sanity.py` 的**负控**是真的会失败的那种：
- 把未答分数换成垃圾值 → 编码必须一字不差（`leaky_encoder_using_raw_scores` 会被抓）；
- 把完整答卷的 `total/pst/max_factor_mean` 注入特征 → `assert_no_feature_leak` **必须抛错**；
- 注入真实标签 → 必须抛错；
- 干净特征必须**不**报警（否则检验是恒真的，脚本判 FAIL）。

## 5. 产物与隐私

```
outputs/{a,b,c,d,e}/     聚合表（可入库，不得含 record_id / pattern_hash / 90 题原始作答）
outputs/figures/{a..e}/  图
outputs/x/               sanity_report.json、historical_rl_status.json
outputs/_traces/<run>/   逐人轨迹 JSONL（**不入库**，.gitignore 排除）
outputs/cache/           题序/探针缓存（不入库）
private/                 其他逐人产物（不入库）
```
`sanity_report.json` 与 `historical_rl_status.json` 可直接引用到各 `SUMMARY.md` 的
「数据可用性」「历史算法可复现性」两节。
