# t4 SUMMARY — EXP-02 序贯测评环境、基线策略适配与轨迹记录

状态：**完成**（sanity 66/66 通过，demo 全链路通过，隐私闸与 gitignore 已验证生效）

## 1. 交付物

| 文件 | 作用 |
|---|---|
| `src/exp02/config.py` | 路径、冻结口径别名、预算 K/L、预声明门槛、命名常量、隐私闸 |
| `src/exp02/data.py` | exp01 数据复用、`flip_distance`（R6 接线 + 降级）、分层、`fit/calib` 子分区 |
| `src/exp02/env.py` | `SequentialEnv`（reset/step/observe/post_hoc）、`State`、`Trajectory`、`run_batch`、`write_traces` |
| `src/exp02/policies.py` | 7 类题序策略 + 注册表 + `historical_rl` 不可比较状态 |
| `src/exp02/probe.py` | 状态编码、掩码 logit 探针、Platt 校准、Brier/LogLoss/ECE、泄漏审计 |
| `src/exp02/evaluate.py` | 分组指标、最差主要亚组召回、固定特异度对照、聚类 bootstrap、McNemar、BH-FDR |
| `src/exp02/viz.py` | 统一绘图（中文中文字体、配色、保存约定） |
| `scripts/run_00_sanity.py` | 66 项自检（含 4 个真负控 + 反恒真对照） |
| `scripts/demo_env_smoke.py` | 单受测者全链路示例（e02ab/e02c/e02de 照此写实验） |
| `outputs/x/sanity_report.json` | 自检报告（可入库，无逐人字段） |
| `outputs/x/historical_rl_status.json` | `historical_rl` 不可比较的判定与证据 |
| `README.md` | 接口最终签名 + 标准用法 + 隐私边界 |
| `.gitignore` | 排除 `outputs/_traces/`、`outputs/cache/`、`private/` |

## 2. 自检结果

```
$ python exp02_hidden_stratification\scripts\run_00_sanity.py     # exit 0
通过 80/80；写入 outputs/x/sanity_report.json
$ python exp02_hidden_stratification\scripts\demo_env_smoke.py            # exit 0
$ python exp02_hidden_stratification\scripts\demo_env_smoke.py --n 5 --k 12  # exit 0
通过 True；失败项：无
```

覆盖：数据 SHA/规模/分组/划分一致性、`fit` 与 `calib` 的 pattern_hash 无交集、
`observe` 只暴露 4 类字段（无真值）、逐行不同题号的 step 回放、`order`/`n_asked` 累积、
未答 NaN 计数一致、**已答 0 分 ≠ 未答 NaN**、重复提问/越界/空批次报错、`post_hoc` 与数据一致、
策略 train-only 与 `random` 可复现、`historical_rl` 不可构造、`run_batch` 答案逐位一致、
早停记录按 `stop_step` 切、轨迹落盘可回读、隐私闸拒绝可提交路径、`git check-ignore` 生效、
评价层各项（混淆矩阵、固定特异度阈值、同特异度对照、聚类 CI、配对 CI、McNemar、BH-FDR、δ 三态），
以及 r-seq 校验后新增的 14 项（长度断言 ×3、缺列门槛 ×2、degenerate ×2、`info_scope` ×5、门槛分列 ×1、裸 `gate` 移除 ×1）。

### r-seq 合成数据独立校验后的修订（v1.1，2026-11-24）

42 项校验（34 PASS / 5 FAIL / 3 NOTE）→ **5 个 FAIL 全部修掉**，逐条见 `deviations.md` D9–D15：

| 校验项 | 修订 | 是否改变数值 |
|---|---|---|
| C3c 最差亚组门槛静默失效 | 缺 `positives` 列抛 `KeyError`；跳过门槛须显式 `min_n=None` 且登记 `gate_applied=False` | 不改变合法调用的值 |
| C10b 长度不一致静默混用 | 新增 `check_lengths`，9 个入口断言长度 | 修正了错位输入的错值 |
| C4d `feasible` 与真实特异度不一致 | `feasible` 与 `specificity` 一致 + `degenerate` 标记 | **改变**：边界点 `feasible` 由 False→True，判"不可行"改看 `degenerate` |
| C9d 门槛标签同名不同义 | `gate_recall`（阳性数）/ `gate_records`（记录数）；**裸 `gate` 已移除**（v1.1.1，误用即 `KeyError`） | **改变**：引用过 `["gate"]` 的表必须改列名 |
| C9e 配对 p 被误读 | 删除 `p_two_sided`，改 `p_boot_descriptive` + `p_mcnemar`（正式 p） | **改变**：字段名与 p 值来源 |
| C10a 无法识别"完整 90 题" | 所有指标函数加 `info_scope`，`full90` → `usable_for_deployment=False` + 告警 | 只增字段；出表必须带 `info_scope` |
| C4f 自选阈值 | `threshold=None` 发 `UserWarning` + `threshold_selected_in_sample=True` | 只增字段 + 告警 |
| C6a `pr_auc` 口径 | 附 `pr_auc_kind="average_precision"` | 无 |

**必须重算的下游结果**：凡 (a) 用过 `worst_group_recall` 且传的是自定义汇总表、
(b) 引用过 `p_two_sided`、(c) 按 `feasible` 过滤后再比召回、(d) 引用过 `binary_metrics["gate"]`、
(e) 出表没带 `info_scope` 的 EXP-02 结果，都需重跑（e02ab/e02c/e02de 已收到通知）。

### 负控（真会失败的那种，不是恒真检验）

| 负控 | 期望 | 实测 |
|---|---|---|
| 把未答位置的分数换成垃圾值后重建编码 | 特征必须一字不差 | 干净编码 `max|Δ|=0`；故意写坏的 `leaky_encoder_using_raw_scores` 被抓（`LeakageError`） |
| 注入完整答题的 `total/pst/max_factor_mean` | 必须抛错 | `LeakageError: aggregate_from_full_answers: total(540), pst(541), …` |
| 注入真实标签 `y` | 必须抛错 | `LeakageError: column_equals_label(540)` + `perfect_separation` |
| 干净特征（反恒真对照） | 必须**不**报警 | 未报警 |

## 3. 关键判定

### 3.1 `flip_distance` 已接 R6 真实数据（明确回答）

```python
>>> D.flip_distance_status()
{'status': 'ok', 'source': r6:...\exp01_revision\outputs\r6\_detail\flip_distance.csv,
 'coverage': 1.0, 'positive_median': 11.0, 'sd': 23.36}
```

- 读取路径：`exp01_revision/outputs/r6/_detail/flip_distance.csv`，**位置对齐**
  （先校验 `record_id` 与 `ds.record_id` 逐位相等，否则退回按 record_id/pattern_hash 连接）。
- 覆盖 100%，全部有限且 ≥1；**只读**，未复制进 `exp02` 的任何入库路径。
- 标准化尺度直接读 `r6_standardization.json`：`train_mean=12.8597`、`train_sd=23.1984`、`n_train=10060`
  （`flip_distance_standardization()` 返回 `status=ok`）。
- 降级分支仍在：文件缺失/行数不匹配/覆盖率 <99% → 全 NaN + `status=degraded` + 原因，
  绝不静默当 0。

### 3.2 困难阳性子群的**操作化定义**（回答 captain 的澄清点）

| 层级 | 定义 | 用的量 | n |
|---|---|---|---|
| `hard_positive`（primary） | `y==1 且 group ∈ {G3,G5,G6,G7}` | 冻结分组（不依赖 flip_distance） | **6,218** |
| `hard_near_boundary` | primary 中 `flip_distance ≤ 该子群 25% 分位` | **`flip_distance`** | **1,839** |

- 分位阈值 = **4.0 分**，由 `hard_positive` 子群自身算出，写在
  `build_strata(ds).attrs["hard_fd_threshold"]`。
- 1,839 = 6,218 的 **29.6%（不是精确 25%）**，原因是 `flip_distance` 是整数，
  阈值 4.0 处有大量并列值被一并纳入（`near` 的取值区间 = 1.0–4.0）。
- **`min_satisfied_margin` / `dist_to_boundary` 不再参与定义**，只作为描述性列
  （`margin_min_satisfied`、`margin_quantile_pos`）保留——按 R6 的结论
  （压线阳性里 7.2% 的 flip_distance 仍 >20，非压线阳性里 38.7% >20）。
- 旁证与 R6 一致：`near` 层里 **G3 占 61.3%**，G6 占 20.8%，G5 占 0.2%，G7 占 0.0%
  ——即"贴线"的困难阳性绝大多数是 G3。这条可以直接给 EXP-02A 的 G3 细分群用。

> 修正记录：初版 `hard_near_boundary` 用的是 `min_satisfied_margin` 的 25% 分位（n=1550），
> 与 `data.py` 文档「分档用 flip_distance」自相矛盾；已改为 flip_distance，
> 见 `deviations.md` D2。

### 3.3 `historical_rl` = **not_comparable**（不得用未验证数字填表）

核查结论（证据见 `outputs/x/historical_rl_status.json`）：

1. 本工作树**没有** `phase3_policy_learning/`，只在分支 `dev/phase3-constrained-replay`；
2. 该分支 README 首句明写"不训练 RL/DQN"，`src/p3/real_protocol.py` 的
   `training_authorized` 固定 `false`（只有零更新回放）；
3. 唯一真跑过训练的是 `src/p3/toy.py` 的表格 Q-learning，用在 **3 题二值合成任务**（XOR/控制），
   不读 `analysis_ready.csv`；
4. 其奖励是手设的（每题 −0.01、错判 −1），不是 SCL-90 的 `λ_FN/λ_FP/c`；
   状态 3 题二值 / 动作 3 ASK+2 STOP，无法映射到 90 题 0–4 与本轮预算；
5. 该分支自留证据 `reviews/Q_INDEPENDENCE_f1a462d.json` 显示实现的 q 与经验条件分布不符
   （0.9412 vs 0.8000），连合成结果也不构成可靠参照。

因此 `HistoricalRLPolicy()` 直接抛 `PolicyUnavailableError`；填表请用
`policies.not_comparable_row()`，任何图里不得出现 `historical_rl` 的数值点。

## 4. 其他人怎么用（3 步）

```python
from exp02 import config as C, data as D, env as E, policies as P, probe as Q, evaluate as V
C.ensure_dirs(); ds = D.get_dataset()
e = E.SequentialEnv(ds, "val"); ids = e.sample_ids(2156, seed=C.SPLIT_SEED)
pr = Q.MaskedProbe.fit(ds)                       # train-only，自动断言
pol = P.FixedHighValuePolicy.build(ds)           # train-only，自动断言
res = E.run_batch(e, ids, pol, k_max=10, probe=pr)     # 不传 stop_fn = 关闭早停
post = e.post_hoc(res.state)                     # 事后评价通道
E.write_traces(e, res, run="a_fhk10", strategy=pol.name, append=False)
```

- **EXP-02A/B**：`config.BUDGETS_K` 上跑 `run_batch(k_max=K)`（不传 `stop_fn`），
  分组指标用 `V.group_metrics` + `V.worst_group_recall`，G3 细分用
  `data.build_strata(ds)` 的 `flip_bin / n_conditions / severity_quintile / trigger_factor`。
- **EXP-02C**：`stop_fn=(obs,p)->(bool,reason)` 抓首次判阴，保存 `res.state`（`state.copy()`），
  再用 `res.record(i)["items"]` 从同一起始状态做 `config.BUDGETS_L` 的追加复核。
- **EXP-02D/E**：`DynamicGreedyPolicy(pr, pool=25)` 与 `pr.gain / pr.greedy_choice`；
  阈值/停止参数只在 `calib` 上定（`D.split_view(ds,"calib")`），只在 `val` 报。
- 所有 CI 传 `post["pattern_hash"]` 作 `clusters`（记录级 i.i.d. 会把 CI 做窄约 40 倍）。

## 5. 未做 / 边界（留给下游，不隐藏）

1. **HGB 探针未实现**：`probe` 只提供 logit（主模型）。规范允许 HGB 作敏感性分析，
   需要时直接用 `p3c.models.fit_model("hgb", ...)` 的 `predict_masked`（接口同 `predict_z`）。
2. **`static_greedy` 只生成到 40 题**（`config.BUDGET_MAX`），后续题按原始顺序补齐；
   EXP-02A/B/D/E 的预算上限是 40，不受影响。缓存：`outputs/cache/static_greedy_seed20261021_k40.json`（22.3 s 生成）。
3. **未做防作弊之外的"在线自适应"**：环境是纯回放，不模拟作答者行为模型（规范也不要求）。
4. **图 9（困难群案例）**：`viz` 只提供画图原语，未画任何真实逐人案例；该图必须用合成/匿名数据，
   由 e02 的成员自行生成。
