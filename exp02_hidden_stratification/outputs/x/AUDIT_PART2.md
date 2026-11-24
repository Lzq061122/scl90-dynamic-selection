# EXP-02 五子实验独立复核（第二批）· AUDIT_PART2

> 复核人：verifier。对象：EXP-02 的 02A/02B/02C/02D/02E + 环境与隐私。
> 规范：`RESEARCH_SPEC_ROUND2.md` §0 与 §2.7–§2.12。
> 所有数字由 `outputs/x/_scripts/` 下 5 个脚本独立重算；底稿在 `outputs/x/_detail/`。
> **不复述他人结论**：概率轨迹用缓存里的原始逐人数组重算、统计量（阈值/Platt/MH/BH-FDR/置换）全部自己实现。

---

## 0. 结论速览

| 子实验 | 复核判定 | 关键证据 |
|---|---|---|
| **环境** | **通过** | 50 人 × 12 步 `step` 返回值与真实作答**逐格相等**（max\|Δ\|=0.0）；5 个负控全部按预期（含"注入 total 后预测逐位不变""伪造已答会改变预测"） |
| **轨迹对齐** | **通过** | 50 人逐条核对 0 例外；**从轨迹重算**的 recall/specificity/G3/mean_items/median/share 与 `b_grid_results` 全部 ≤1.8e-15 |
| **02A** | **通过** | 阈值只在 calib 定（我重算的 8 个阈值与产物**逐位相同**）；9 格分组召回/最差亚组全部 ≤1e-6；**控制严重度确实不可识别**（severity 4 层 0 层共存、flip×severity 14 层 0 层共存），产物对不可识别的行一律写 NaN |
| **02B** | **通过** | 反事实 `added_items` 50/50 等于 40 题序列的**后缀**（从头重跑会得到前缀、看完整答卷会得到空）；挽回 44/83、新误报 56/1123 逐位复现；68 行组件归因**全部单组件** |
| **02C** | **通过（RQ3 落点亦正确）** | 池=1416（阳性 232/阴性 1184，非事后筛漏报）；16 臂起点 `p_stop` 两两最大差 **0.0**；我用独立 BH 复算的 q 与产物差 2e-16、**4/8 存活**；零挽回行 `items_per_recovered` 全 NaN；协议 mtime 早于结果表 |
| **02D** | **通过（1 处措辞风险）** | 按 02D 实际使用的严格规则（superior 需 CI 下界 > δ=2pp）复算 163 行，**162/163 一致**（唯一差异是命名 na/not_applicable） |
| **02E** | **通过** | 工作点 mtime 链 declared 20:29:29 → frozen 20:44:41 → val 表 20:44:57/58；frozen 里 `used_val=False`；**我独立重算的 sha256 = 记录值**；40/40 工作点配置与 frozen 逐位一致 |
| **隐私** | **基本通过，1 处规则缺口** | 198 个入库文件 0 命中禁用列 / 0 命中真实 `pattern_hash`；逐人 527 文件 0.32 GB 全在忽略路径；**但 exp02/.gitignore 缺 `outputs/**/_detail/`**（详见 P-02） |

统计：**30 项检查 = PASS 23 / FAIL 4 / PARTIAL 2 / UNVERIFIED 1**；对账 113 行（95 pass、18 行双方同为"不可识别"）。
4 个 FAIL 里 1 个是 medium（.gitignore 规则 + 我自己的两份底稿把逐人索引带进了提交），其余是 low。

---

## 1. 环境正确性（任务第 1 项）

### 1.1 step 返回的是真实历史作答

50 名 val 受测者 × 12 步，逐格比对 `env.step` 返回值与 `ds.X[id, item-1]`：

- **max|Δ| = 0.0**（600 格全等）；
- 每步后 `n_asked` +1、`answered` 只在该题位置置 True；
- 题号是 **1-based**（`step` 内部 `arr-1`）。⚠ 我第一版用 0-based 调用，第 1 步就失配——这是接口约定，
  不是 bug，但任何外部复核者都会踩，建议在 `env.py` 的 `step` docstring 里把"1-based"**加粗**。

### 1.2 策略/分类器读不到未答题与完整统计量

| 负控 | 结果 |
|---|---|
| `observe()` 的键集合 ⊆ {scores, answered, n_asked, order, Z} | 通过（无 `_truth`/`y`/`total`） |
| 未答位置严格 NaN | 通过 |
| 把 `total_true` 注入 obs 后 `predict_obs` | **逐位不变**（多传键无副作用） |
| 把未答位置填 0 + 伪造 `answered` 全 True | **预测显著改变**（说明掩码真的在起作用，模型不是靠 NaN 之外的信息） |

### 1.3 发现（E-03, low）`n_asked` 的语义与文档不一致

`BatchResult` 的 docstring 写「`n_asked` (n,) 停止时的已答题量」「`stop_step` = `n_asked`」，
但 `run_batch` 里 `n_asked = state.n_asked`（循环跑满 k_max），早停行是 **40 而 stop_step=5**：
b 轨迹里 `n_asked_total != stop_step` 的有 **2035/2156 行（94%）**。

- **聚合未被污染**：`b_01` 用 `stop_step`，我从轨迹重算的 `mean_items=9.504174` 与 `b_grid_results` 逐位一致；
- 但任何按字段名信任它的下游都会把 40 当题量。建议：改 docstring，并把 `n_asked` 设成 `stop_step`
  （或把轨迹字段改名为 `planned_steps`）。

---

## 2. 轨迹对齐（任务第 2 项）

抽 50 人核对 `b_static_greedy__stop0.15__logit` 的 `per_person.jsonl`：

- `answers == ds.X[row, items-1]` ✅；`len(items) == stop_step` ✅；`len(p_cal_trace) == stop_step+1` ✅；
- `y_true`/`group_true` 与真实标签一致 ✅；
- **停止时刻 == 首次满足 (p<0.15 且 k≥5)**，逐人复算 ✅（不只是看汇总）。

**从轨迹重算聚合**（全 2156 人）→ 与 `b_grid_results` 的对应行全部一致：
recall 0.912169 / specificity 0.927333 / G3 0.845103 / mean_items 9.504174 / median 5 / share_stopped 0.943878
（最大差 1.8e-15）。

**发现（T-03, low）行号约定不一致**：`b_*/per_person.jsonl` 的 `row` 是**数据集行号**（20..14360），
而 `b_counterfactual/per_person.jsonl` 的 `row` 是 **val 内位置**（0..2155）。我按前者 join 时直接 KeyError。
两文件都不入库，但同一子实验两套约定会坑后续复核；建议 cf 里改名为 `val_pos`。

---

## 3. 02A：固定题量下的隐性缺陷（任务第 3 项）

### 3.1 同特异度约束是**事前**执行的（不是事后挑）

- 读码：`threshold_for_specificity(y_cal, p_calib, spec)` 只在 **calib** 阴性分数上取"满足 spec 的最小阈值"；
- 我用自己的阈值实现（同样的候选集与 searchsorted 语义）从缓存概率重算 8 格：
  0.552466 / 0.364659 / 0.333041 / 0.586618 / 0.411367 / 0.359804 / 0.578930 / 0.561348
  —— 与 `a_overall_by_budget.csv` 的 `threshold_from_calib` **逐位相同**；
- val 实测特异度偏差 −0.74~+1.58pp，产物用 `spec_within_tol` 如实标注（spec 0.90 时 40/48 在 ±1pp 内，
  8 格标 False；spec 0.95 时 46/48）。**没有为了好看而事后挪阈值**。

### 3.2 分组召回与最差亚组可重算

3 个策略 × K=5/20/40 共 9 格：overall recall、specificity、G3、G7、worst_group_recall 全部 ≤1e-6
（45 个对账行全 pass）。例：static_greedy K=20 → G3 **0.911162**、G7 **1.000000**、worst=G3。

### 3.3 "控制后差异消失"这一步确实做了控制

我自己逐层数共同支撑（不是引用 `a_common_support.csv`）：

| 分层方案 | 层数 | G3/G7 共存的层数 | 覆盖 G3 | 覆盖 G7 |
|---|---|---|---|---|
| flip_bin | 6 | **2** | 30.8% | 20.4% |
| severity（total 五分位） | 4 | **0** | 0% | 0% |
| flip × severity | 14 | **0** | 0% | 0% |

- **控制严重度不可识别**是结构性的：G7 必须 `total≥70 ∧ pst>43`，与 G3 的严重度分布几乎不重叠 → 任何一层里
  两组不同时出现，MH 权重无定义。产物对 `adjust=severity/both` 的 18 行 `point/lo/hi/p` **全部写 NaN**，没有编数。
- 可算的只有 flip_bin，且只在 2 个共存层内 → **estimand 是"重叠人群（G3 30.8% / G7 20.4%）里的差异"**，
  不能读成全人群。我在 MH 实现上独立复算：static_greedy K=20 未调整 **−0.0888** → 控 flip_bin **−0.0165**，
  与产物 **−0.0888 / −0.0165** 逐位一致（18 行 MH 点全部 pass）。
- MH 权重用标准 `w_s = n_A·n_B/(n_A+n_B)`、p 用**整簇重排**（pattern_hash）的随机化检验，
  **没有对互斥两组用 McNemar**（这一点是对的）。

### 3.4 发现（A-05, low ×2）

1. `a_severity_controlled` 的置换 p 全部落在 **0.001996 = 1/501**（500 次置换的分辨率下限）。
   报告里写"p=0.002"应写成"p≤0.002（置换分辨率下限）"。
2. **K=5 的重叠人群 MH 差是 +0.054（符号与 K=20 的 −0.017 相反）** ⇒ "控制后差异消失"只对 K≥20 成立，
   SUMMARY 未点明这个预算依赖。

---

## 4. 02B：提前停止（任务第 4 项）

### 4.1 反事实真的从同一状态继续（可判别证据）

判据设计：从停止状态继续 ⇒ `added_items` 应等于该受测者 40 题序列在 `stop_step` 处的**后缀**；
从头重跑会得到**前缀**；直接看完整答卷会得到**空**。

- static_greedy τ=0.15 抽 50 人：`added_is_suffix` **50/50**、`added_is_prefix` **0/50**、`no_reanswer` **50/50**。
- 反事实聚合逐位复现：被提前判阴真阳性 **83 → 挽回 44**（≤5 题 11、≤10 题 25）；
  真阴性 **1123 → 翻成新误报 56**（≤5 题 3、≤10 题 16）。

### 4.2 组件归因确实只换一个组件

68 行按 `method = policy__classifier__stop_mode` 解析后逐行检查：
`item_selection` 16 行只变 policy、`classifier` 16 行只变分类器、`stop_rule` 36 行只变停止规则/tau，
**0 行多组件**；且 method 名与 `policy_a/classifier_a` 列自洽。

（说明：我第一版用整串 method 名比较，把"policy 不同导致字符串不同"误判成同时换了 tau；
解析三段后为 0 例——这是我的检查器 bug，不是产物问题。）

---

## 5. 02C：判阴前定向复核（任务第 5 项，重点）

| 要求 | 复核结果 |
|---|---|
| ① 池含真阴性 + 被误判阴的阳性 | **通过**：fixed 池 1416 = 阳性 232 + 阴性 1184（池内阳性率 0.164，val 全体 0.438）⇒ 不是事后筛的漏报集 |
| ② 8 策略共享同一初始状态 | **通过**：fixed 池 16 臂的 `rows` 完全相同、起点概率 `p_stop` 两两 **max\|Δ\|=0.0** |
| ③ 简单解释逐条排除 | **通过（且第 6 种未排除，已如实写）**：C2/C3/C4 有数字支撑；C5 部分未排除；**C6：`selective` 与 `severity_gated_review` 在 L=1/3/5 的挽回人数逐位相等（64/97/122）** ⇒ 风险建模无独立增量，队长已据此改 RQ3 落点 |
| ④ 回放用真实答卷 | **通过**：`c_replay_validation.csv` 同时给 predicted / **realized** / random_expectation；realized 来自真实作答回放 |
| ⑤ 零挽回不造单位成本 | **通过**：`zero_recovery=True` 的行 `items_per_recovered` 全为 NaN |
| ⑥ 门槛预声明 | **通过**：`c_protocol.json` 生成 19:27:19 早于结果表 19:37:44；门槛 = ≥10 挽回/1000 且 ≤5 新误报/1000，`declared_before_results=True`；80 组合只有 1 个过门槛（不是为结果量身定的） |
| **q 值（队长点名）** | **通过**：我独立实现 BH-FDR，q 与产物最大差 **2.3e-16**；**q<0.05 共 4/8**（族=该表 8 格），含 dynamic L=1 的负向格；剩 4 格（dynamic L=3/L=5 等）不显著 |

**RQ3 的逻辑链我复核后认可**：`risk_aware` 对 `random_review` 显著（+22.6~+27.5/1000），但
`fixed_review` 对 random 更大（+35/+47/+42/+27）、`continue_original@L10` 也 +29；而 `risk_aware` 对
`fixed_review` 不显著 ⇒ **"定向优于随机"的实质是"有序优于乱序"**。C6 那组"逐位相等"是这条判定最硬的证据。

---

## 6. 02D / 02E（任务第 6 项）

### 6.1 02D 的等效性论证给了可排除的量级

- 预声明 `δ_recall=0.02`（`_plan_declaration.json`）；
- 02D 实际用的是**更保守的严格规则**：`superior` 需 CI 下界 > δ、`inferior` 需 CI 上界 < −δ、
  `equivalent` 需 CI ⊂ (−δ,δ)，否则 `inconclusive`。我按此规则独立复算 163 行 → **162/163 一致**；
- 因此"多步规划无收益"的正确表述是**"没有任何一格的 95%CI 下界超过 +2pp"**，而不是"多步与单步无差异"。

**发现（D-02, low）**：69 行 `inconclusive` 里有 **29 行 CI 排除 0**（例：`plan2 − one_step_gain@K=15`
+2.22pp [+0.94,+3.60]）。若报告正文把 `inconclusive` 简写成"无差异"，就把 29 个可检出差异抹掉了；
`d/SUMMARY` 目前的写法（"CI 下界始终低于 δ=2pp → inconclusive"，并把每格 CI 摊在表里）是正确口径，
只要正文照抄就安全。

### 6.2 02E 的工作点确实在看评价结果前落盘

| 项 | 实测 |
|---|---|
| mtime 链 | declared **20:29:29** → frozen_v1 20:37:48 → frozen **20:44:41** → `e_workpoints.csv` 20:44:57 → `e_frontier.csv` 20:44:58 |
| frozen 自述 | `used_val=False`、`used_test=False`，选择规则"只在 calib 上选" |
| sha256 | 我独立重算 `009579…780c` = 记录值；重冻结 v1/v2 的 workpoints sha 相同 `0b20c0…cb52` |
| 配置一致性 | 40/40 声明工作点都能在 `e_workpoints.csv` 按 (tau, delta, k_min, k_max, fixed_k) 逐位对上；100 个 frozen curve_cells 里 16 个出现在 `e_frontier` 且配置逐位一致 |

⇒ **评价表是引用，不是重选。**

**发现（E2-03, low）措辞**：`e/SUMMARY` 写"97/98/99% **结构性**不可达"，依据是"完整 90 题在 spec≥0.90 的最大召回
0.9450、spec≥0.95 仅 0.8815"——这是**本探针（掩码 one-hot + LR）的 ROC 上限**，不是规则层不可能。
这与 R1 的教训同类，建议改成"在本分类器与本候选池下不可达"。

---

## 7. 范围外推广扫描（任务第 7 项）

我用正则扫了 `a/b/c/d/e/c_robust/根` 七个 SUMMARY 的"不可能 / 已证伪 / 必然 / 普遍 / 所有预算 / 均无效 / 无收益 / 证明"，
逐条读上下文后的结论：**绝大多数反向证据都已写在产物里**，例如

- `a:29`「这不是"G3 比所有群体都差"的证明，而是"G3 比 G7 差，其余群体在本分区没有推断力"」（对 n<300 的限制写得清楚）；
- `b:181`「**不能宣称**"早停导致 G3 漏报"在同题量口径下普遍成立：只有 static_greedy 的 G3 差」；
- `c:177`「结论只能写**未能排除（两阀不可区分）**，不能写**已证明等价**」；
- `c:239`「RQ3 的答案**不是"是/否"，而是"取决于对照臂"」；
- `d:5`「95% 聚类 CI 下界始终低于 δ=2pp（判 inconclusive）」。

**需要改的只有两处**（都在上面已给）：`e/SUMMARY` 的"结构性不可达"（E2-03）、
以及 `a/SUMMARY` 未点明"控制后差异消失"的**预算依赖**（A-05，K=5 符号相反）。

---

## 8. 隐私与泄漏（任务第 6 项的安全部分）

- **198 个入库文件**：表头含 `record_id`/`pattern_hash`/`S1..S90` 的 **0** 个；
  用 13,280 个真实 `pattern_hash` 做 32 位 token 内容级比对，命中 **0** 个。
- **逐人轨迹 527 个文件、0.32 GB**，全部在 `outputs/_traces/`、`private/`、`outputs/cache/` 下，
  这三条 ignore 规则我逐个 `git check-ignore --no-index` 验过（含 `outputs/**/_traces/` 的二级目录）。
- **发现（P-02, medium）`exp02/.gitignore` 缺 `outputs/**/_detail/`**（`exp01_revision` 有这条）。
  后果已经发生：**我自己的两份底稿**（`x2_02b_counterfactual_check.csv` 的 `row` 列、
  `x2_env_trace_summary.json` 的逐人 idx 列表）在 20:51 的 commit `7bfecf8` 里被一并提交。
  我已把这两份重写成**无逐人索引**的版本（工作区已清理），但**需要一次 commit 才能把历史里的那份覆盖掉**。
  建议：① 给 `exp02/.gitignore` 补 `outputs/**/_detail/`；② 提交我清理后的版本。
- **未核（P-04, UNVERIFIED）** 图表 manifest 的"源表 header"：`fig_manifests/*.json` 的键结构与我的解析器
  不匹配，本次解析到 0 条 source。env 已做过 manifest 检查（`fig_manifest_check.txt`），我没有独立复现。

---

## 9. RQ1–RQ4 的证据强度（我的独立判断）

| RQ | 判定 | 依据（我的复算） |
|---|---|---|
| RQ1 现有筛查算法是否对某些阳性模式有系统性缺陷 | **证据支持** | 同特异度 0.90、K=20：static_greedy G3 0.911162 vs G7 1.000；控 flip_bin 后重叠人群差异 −1.65pp（不显著）⇒ 缺陷主要在"贴边"而非"模式" |
| RQ2 早停是否放大漏报 | **证据支持（有条件）** | 同人反事实：被提前判阴真阳性 44/83 可挽回、代价 56/1123 新误报；但"同题量"更严口径下只剩 static_greedy 的 G3（SUMMARY 已限定） |
| RQ3 定向复核是否优于普通复核 | **取决于对照臂** | vs random：支持（有序>乱序）；vs fixed_review：不显著；且 `selective` 与 `severity_gated_review` 逐位相等 ⇒ 风险建模无独立增量 |
| RQ4 动态选题是否有收益 | **证据不支持（在本设定下）** | 02A dynamic−static K=20 −10.4pt；02D −8.89pp [−10.88,−6.92]；02D 多步规划无 CI 下界 >δ 的格 |

---

## 10. 复现

```powershell
cd <repo>\scl90-dynamic-selection
$env:PYTHONPATH = "exp02_hidden_stratification\src;exp02_hidden_stratification\scripts"
$env:PYTHONIOENCODING = "utf-8"

python exp02_hidden_stratification\outputs\x\_scripts\x2_02a_verify.py     # 02A 阈值/召回/MH/共同支撑
python exp02_hidden_stratification\outputs\x\_scripts\x2_env_trace.py      # 环境 + 轨迹 + 02B 反事实/归因
python exp02_hidden_stratification\outputs\x\_scripts\x2_02c_de.py         # 02C 池/共享起点/BH/q/零挽回 + 02D + 02E
python exp02_hidden_stratification\outputs\x\_scripts\x2_02e_config.py     # 02E 配置对账（含 02D 不一致明细）
python exp02_hidden_stratification\outputs\x\_scripts\x2_leakage.py        # 泄漏与隐私
python exp02_hidden_stratification\outputs\x\_scripts\x2_build_tables.py   # 汇总四张表
```

**不写任何主产物**：只写 `outputs/x/_detail/`（注意见 P-02：该目录目前**不被 ignore**）与 `outputs/x/*.csv`。

---

## 11. 交付清单

| 文件 | 内容 |
|---|---|
| `AUDIT_PART2.md` | 本文件 |
| `audit_checks.csv` | 30 行逐条检查（PASS 23 / FAIL 4 / PARTIAL 2 / UNVERIFIED 1） |
| `audit_reconcile.csv` | 113 行 claimed vs recomputed（95 pass、18 双方"不可识别"） |
| `audit_replay.csv` | 7 行轨迹级证据（env 600 格、50 人核对、轨迹重算聚合、反事实后缀判据、02C 起点与回放） |
| `audit_leakage.csv` | 15 行隐私逐项（入库 198 文件、ignore 规则、逐人体量、未跟踪清单） |
| `SUMMARY.md` | 一页版结论与待办 |
