# EXP-02 统计评估层独立校验（`evaluate.py`）

> 执行人：`r-seq`（任务 t10）。方法：**用真值已知的合成数据**逐项验证 `exp02_hidden_stratification/src/exp02/evaluate.py`，
> 每类检查配一个**故意造错的负控**，并在末尾（C12）专门证明判据本身有分辨力。
> 本文件只写结论与证据；代码在 `exp02_hidden_stratification/scripts/x_stat_synthetic_validation.py`，
> 逐项机器可读清单在 `exp02_hidden_stratification/outputs/x_stat/validation_checks.csv`。

---

## 0. 一句话结论

**当前版本（下表 sha256）在 50 项检查中 49 项 PASS、1 项 NOTE、0 项 FAIL。**
校验期间发现并已由 env 修正的 **8 个实现/口径问题**（旧版实测 5 项 FAIL + 3 项隐患）现在都有**回归检查**保护；
剩余 1 项 NOTE 是"低 ICC 下记录级抽样看起来也能用"的对照说明，不是缺陷。

| 项 | 值 |
|---|---|
| 被测文件 | `exp02_hidden_stratification/src/exp02/evaluate.py` |
| 被测版本（本文件数字对应） | **sha256 = `12ac43cdc509c6a6…`**（size 30172 B，mtime 2026-11-24 19:27:55） |
| 该次运行前后版本未变 | 是（run 前后 sha 相同） |
| 检查项 | 50（PASS 49 / FAIL 0 / NOTE 1） |
| 覆盖率检查规模 | 200 个独立合成数据集 × (400 次 recall 重抽样 + 300 次 AUC 重抽样) |
| 负控个数 | 9 个"故意造错"实现 + 4 个"判据分辨力"对照（C12） |
| 重跑耗时 | ≈14 s（单进程，无并行） |
| 结果可复现 | 3 次干净进程重跑，`validation_checks.csv` 的 SHA256 逐位一致（`dae7adc2fd96c3d7…`） |

**⚠ 版本演进（校验期间 env 并发改了 4 次，本文件已逐个复验）**

| 快照 | size | 结果 | 说明 |
|---|---:|---|---|
| 初版 | 18090 B | **5 FAIL / 3 隐患** | 见 §4 的 8 条问题表（C3c/C4d/C4f/C9d/C9e/C10a/C10b/C10c 全中） |
| 第 2 版 | 29948 B | 0 FAIL | env 按检查号逐条整改；新增 `check_lengths`/`info_scope`/`degenerate`/`p_mcnemar` |
| 第 3 版 | 30059 B | 0 FAIL | 删除兼容字段 `gate`（只留 `gate_records`/`gate_recall`） |
| 第 4 版 | 30172 B | 0 FAIL | 本文件数字对应此版 |

**任何后续修改都必须重跑 `x_stat_synthetic_validation.py`**（它会重新记录 sha256；脚本对 `gate` 兼容字段做了"存在则必须等于 gate_recall"的容忍，不会因该字段增删而崩）。

重跑：
```powershell
cd scl90-dynamic-selection
$env:PYTHONPATH="exp02_hidden_stratification/src;exp01_intrinsic/src"
$env:PYTHONIOENCODING="utf-8"
python exp02_hidden_stratification/scripts/x_stat_synthetic_validation.py
```

---

## 1. 判据词表

| verdict | 含义 |
|---|---|
| `PASS` | 实测符合预期（含"负控被正确拒绝"） |
| `FAIL` | 实现问题或口径错误，需要 env 修正 |
| `NOTE` | 不是缺陷，但必须在报告里写明的隐式假设 / 使用约束 |

---

## 2. 合成数据与真值（解析可得）

`score = delta*y + sqrt(v)*d_k + s*e_i`，其中 `d_k ~ N(0,1)` 为 cluster 共享效应、`e_i ~ N(0,1)` 为记录噪声、
`y` 与 `d` 独立、`y ~ Bernoulli(0.4)`。于是：

- 总体 AUC = Φ( δ / √(2(v+s²)) )
- 真召回(thr) = 1 − Φ( (thr−δ)/√(v+s²) )，真特异度(thr) = Φ( thr/√(v+s²) )

主 DGP：`n_clusters=80`、每簇 8–16 条、`v=0.5`、`s=1.0`、`δ=1.0`
→ **真 AUC = 0.718149（≈0.7）**，**真召回(thr=0) = 0.792892**。
高 ICC 对照 DGP：`n_clusters=30`、每簇 8–12 条、`v=4.0`、`s=0.7`（ICC≈0.89），真召回 0.6815。

---

## 3. 逐项结果

### C0 版本锁定
- **检查什么**：被测文件是否与我们记录的一致（防止"测的版本 ≠ 跑的版本"）。
- **怎么造**：读文件算 SHA256 / mtime / size 并写进 CSV 与 summary。
- **期望**：记录值稳定；变化则本表作废、需重跑。
- **实测**：`sha256=12ac43cdc509c6a6… size=30172B mtime=2026-11-24 19:27:55`；
  本次运行的前后 sha 相同（`unchanged_during_run=True`）。
- **结论**：PASS。校验期间该文件被并发修改 4 次（18090 → 29948 → 30059 → 30172 B），
  每一版都重跑过；§4 的 8 条问题在初版全部复现，在后续版本全部消失。

### C1 聚类 bootstrap CI 的覆盖率（第 1 项要求）
- **检查什么**：`cluster_bootstrap_metric(metric='recall')` 与 `exp01.stats.cluster_bootstrap_ci + auc_score`
  给出的 95% CI，实际覆盖解析真值的比例。
- **怎么造**：**200 个独立数据集**，每个重新抽 cluster 与记录；每个数据集跑 400 次（recall）/ 300 次（AUC）聚类重抽样。
- **期望**：≈0.95（200 次二项的标准误 1.54%，容差取 ±2.5~3 SE + 1pp）。
- **实测**：recall **189/200 = 0.945**（平均 CI 宽度 0.1078）；AUC **185/200 = 0.925**（宽度 0.0657）。
- **结论**：PASS。CI 的名义水平实现正确，没有系统性的"过窄"。

### C1c 负控：记录级 i.i.d. 抽样（证明聚类是必要的）
- **检查什么**：把同一批数据按**记录**i.i.d. 重抽样（错误做法），覆盖率与宽度会怎样。
- **怎么造**：同一 DGP 两个 ICC 档：(a) 低 ICC（v=0.5 → ICC≈0.33）；(b) 高 ICC（v=4.0、每簇 8–12 条）。
- **期望**：高 ICC 下记录级覆盖率 <0.85、CI 宽度比 >1.7×，且聚类级覆盖率高出 ≥15pp。
- **实测**：
  - 高 ICC：**记录级 137/200 = 0.685（宽度 0.1632）vs 聚类级 187/200 = 0.935（宽度 0.3047，1.87×）**，差 +0.250。
  - 低 ICC（C1c-iid，NOTE）：记录级 0.840 vs 聚类 0.945，宽度比仅 1.35×。
- **结论**：PASS。**聚类抽样在这里是硬需求**：ICC 高时记录级把 CI 做窄 1.87 倍、覆盖率掉 25pp；
  低 ICC 下两者差别有限（这是数学事实，不是实现缺陷，故低 ICC 那条记为 NOTE）。

### C2 配对检验（第 2 项要求）
- **检查什么**：同一批受测者上 A/B 两策略的召回差，点估计与 CI 是否对准解析真差。
- **怎么造**：取两个阈值使**真召回 0.60 / 0.58（真差 +0.02）**，`n_pos≈1200`；A 用低阈值、B 用高阈值。
- **期望**：点估计偏差 ≤3SE，95% CI 覆盖真差。
- **实测**：**点估计 +0.0183（真 +0.0200，偏差 −0.0017）**，CI [+0.0110, +0.0258] 覆盖真差，n_boot=600。
- **结论**：PASS。

- **C2b 负控（符号翻转）**：交换 A/B → **点估计 −0.0183**，与原结果逐位对称（`True`）。PASS。
- **C2c/C2d McNemar**：A 明显优于 B 时 b=189/c=0、p=2.5e-57，交换后 p 不变；A≡B 时 p=1.0、discordant=0。PASS。
- **C2e 配对索引共享（第 8 项的一半）**：用 `exp01.stats.cluster_bootstrap_indices` + 同 seed **独立重算**，
  lo/hi 与官方逐位一致（`[+0.011014, +0.025762]` vs 同值）。证明同一组重抽样索引同时作用于 A 与 B。
- **C2f 负控（非配对）**：A/B 各抽一套 → CI `[−0.0353, +0.0766]`（宽 0.1119）vs 配对 `[+0.0110, +0.0258]`（宽 0.0147），
  7.6 倍宽。PASS —— 说明 C2e 这类检查确实能抓出"配对名存实亡"。
- **C2g 回归（旧版 C9e）**：`p_two_sided` 已移除；`p_boot_descriptive=0.0` 与 `p_mcnemar=0.0559` 分列，
  `p_value_recommended == p_mcnemar == mcnemar_exact(...)`。PASS。
- **读法提醒（不是缺陷）**：C2a 的 CI 排除 0（召回差 +1.8pp），而 McNemar p=0.056 —— 两者回答**不同问题**
  （阳性子集内的召回差 vs 逐人正确率的 discordant 对）。02D 写"无收益/有收益"时必须说明用的是哪一个。

### C3 最差亚组召回（第 3 项要求）
- **检查什么**：`worst_group_recall` 是否只在达到 n≥门槛的亚组里取 min。
- **怎么造**：三个主要亚组，阳性 500/400/20，召回 0.60/0.55/0.10（n=20 的组故意最差）。
- **期望**：worst = 阳性 400 的组（0.55），`n_groups_used=2`。
- **实测**：`worst=G5 recall=0.5500 n_groups_used=2 min_n=300`。
- **结论**：PASS。

- **C3b 负控（min_n=0）**：同一份表用"无门槛"实现 → **worst=G6（0.10）、n_groups_used=3**。PASS（说明 C3a 不是构造太温和）。
- **C3d G2 型小组**：显式把 `G2` 放进 `groups`（阳性 n=15、召回 0.10）→ 仍被门槛排除，`worst=G5`、`n_groups_used=2`。
  **这就是 captain 要求的"G2 不能被算进去，否则最差亚组永远是 G2"**。PASS。
- **C3c 回归（旧版 C3c 缺陷）**：DataFrame 缺 `positives` 列时，旧版会**静默跳过门槛**（实测 worst=G6）；
  现版抛 `KeyError` 并提示可显式传 `min_n=None`。PASS。
- **C3e**：`min_n=None` 时才允许跳过，返回 `gate_applied=False` 登记。PASS。

### C4 固定特异度约束（第 4 项要求）
- **检查什么**：是"在特异性 ≥ 目标的阈值里取召回最大"，还是"先挑最优阈值再看特异性"。
- **怎么造**：900 阴性 N(0,1) + 100 阳性 N(1,1)，目标特异度 0.90。这个构造成立是因为
  **Youden 最优点（thr=0.8339, spec=0.8033）本身就违反约束**，两种做法必然给出不同答案。
- **期望**：返回阈值满足 spec≥0.90，且是满足约束的最小阈值（=该约束下召回最大）。
- **实测**：`thr=1.3210, spec=0.9000, recall=0.3700, feasible=True`，且**不存在更小的可行阈值**。
- **结论**：PASS —— 实现用的是"先加约束、再在可行集里取召回最大"。

- **C4b 负控（忽略约束）**：`argmax 召回` → thr=−3.04、spec=0.0000、recall=1.0。PASS（能被抓出）。
- **C4c 负控（Youden 最优）**：spec=0.8033 < 0.90。PASS（"先挑最优阈值"会踩线）。
- **C4e**：显式传 calib 阈值时，`metrics_at_specificity` 的 recall/spec 与手算逐位一致（0.3667 / 0.9182）。PASS。
- **C4f 回归（旧版 C4f 隐患）**：`threshold=None` 会在**被评估的同一批数据**上自选阈值（旧版静默）。
  现版发 `UserWarning` 且返回 `threshold_selected_in_sample=True`；显式传阈值时为 `False`。PASS。
- **C4d 回归（旧版 C4d 缺陷）**：唯一可行点是"全判阴"时，旧版标 `feasible=False`（把唯一可行点丢掉）；
  现版 `feasible=True + degenerate=True + recall=0 + spec=1.0`。PASS。

### C5 BH-FDR（第 5 项要求）
- **检查什么**：`bh_fdr`（= `exp01.stats.bh_fdr`）与独立实现是否逐位一致。
- **怎么造**：200 组随机 p 值（均匀 / beta(0.5,3) 偏小 / 保留 1 位小数制造大量并列，各 1/3），n∈[5,60]；
  独立实现按 BH **定义**逐层搜索（`q_i = min{t: 假设 i 在水平 t 被拒绝}`，O(n²)，不复用被测公式）。
- **期望**：max|Δ| ≤ 1e-10，不匹配组数 0。
- **实测**：**max|Δ| = 2.220e-16，不匹配组数 0**。
- **结论**：PASS。
- **过程记录（诚实说明）**：我第一版独立实现漏了"断点集合需升序扫描 + 浮点边界容差"，导致自己报了 93/200 不匹配；
  定位后确认是**我的参考实现错了**，`bh_fdr` 本身正确。这条留在报告里，是因为它正是"独立实现必须能自我反驳"的例子。
- **C5b**：NaN 不占名额、位置保留 NaN、有限项与"剔 NaN 后重算"一致。PASS。
- **C5c 负控（漏累计最小）**：50/50 组被检出（max|Δ| 0.59）。PASS。

### C6 AUPRC / AUC（第 6 项要求）
- **怎么造**：200 组随机 label/score（分数保留 0~3 位小数 → 大量并列）。
- **期望**：`binary_metrics(score=…)[pr_auc]` 与 `average_precision_score` 及独立逐步法 AP 差 ≤1e-10。
- **实测**：pr_auc **max|Δ|=3.331e-16**；auc **max|Δ|=2.220e-16**。
- **结论**：PASS。
- **口径说明**：`pr_auc` 字段实为 **average precision**（sklearn 口径），不是梯形 AUPRC。现版已加 `pr_auc_kind="average_precision"`，
  报告里写 AUPRC 时必须注明这一点（否则与文献里的 AUPRC 数值不可比）。
- **C6c**：单类数据（无正类）时 auc/pr_auc 均为 NaN。PASS。

### C7 样本量门槛（第 7 项要求）
- **实测**：`n_gate`：0/20/79→count_only，80/84/299→explore，300/1000→infer。PASS。
- **C7b**：`group_metrics` 阳性数 300/84/20 → `infer/explore/count_only`，`tests_reliable=True/True/False`。
  **n=84 的组没有被标 inference**。PASS。
- **C7c 负控（门槛写成 80）**：mutant 在 n=84 处返回 infer —— 说明 C7a/C7b 的判据能抓出这种错。PASS。
- **C7d**：`worst_group_recall` 默认 `min_n=300`（阳性 120 的组被排除）。PASS。

### C8 CI 的 seed 依赖（第 8 项要求）
- **C8a**：同 seed 连续两次 → `point/lo/hi/n_boot` 逐位一致（`lo=0.7307153846153847` 相同）。PASS。
- **C8b**：6 个 seed 的 CI 宽度 = 0.1042 / 0.1066 / 0.1047 / 0.1023 / 0.1102 / 0.1084，**max/min = 1.078**
  （判据 ≤1.5；差一个量级会立刻暴露）。PASS。
- **C8c**：配对 bootstrap 同 seed 逐位一致（含 `p_boot_descriptive` / `p_mcnemar`）。PASS。

### C9 决策逻辑与零分母
- **C9a**：`delta_equivalence` 四态（superior/inferior/equivalent/inconclusive）各自命中。PASS。
- **C9b**：NaN 输入 → `inconclusive`（不得当 equivalent）。PASS。
- **C9f（02D 直接依赖）**：把 C2 的真实配对结果（**真差 = δ = +0.02**，CI [+0.0110, +0.0258]）喂进去 →
  `inconclusive`。**这是关键**：真差恰好等于 δ 时既不能称"等效"也不能称"优于"，实现没有误判。PASS。
- **C9c**：`safe_ratio(5,0)=NaN`、`safe_ratio(5,2)=2.5`。PASS。
- **C9d 回归（旧版 C9d 口径问题）**：同一批数据（N=500、阳性 10）现在同时给
  `gate_records=infer` 与 `gate_recall=count_only`，`binary_metrics` 与 `group_metrics` 一致；
  兼容字段 `gate` 若存在则必须等于 `gate_recall`（第 3 版起已删除该字段，脚本对两种情形都接受并检查）。PASS。
- **C9e 回归**：见 C2g。

### C10 作用域（info_scope）与静默容忍 —— captain 追加的第 9 项
- **C10a 回归（旧版 C10a 隐患）**：同一批 y 下，"仅已答 K 题"的分数 AUC=**0.6321**，"完整 90 题式"分数 AUC=**0.8580**。
  旧版这两者返回**结构完全相同、无任何告警**（只能靠调用方自律）。
  现版：`info_scope='full90'` → `usable_for_deployment=False` + 告警文案；`answered_k` → `True`、无告警。PASS。
- **C10a2**：汇总表混 scope → `ValueError`；缺列 → `UserWarning`；`split_by_scope` 能拆成
  `['answered_k','full90']` 两张表。PASS —— 这正是 `exp01_revision/outputs/r2/r2_baselines.csv` 用 `info_scope` 列
  把"仅已答 K 题"与"完整 90 题后验上限"分开的同一纪律，现在在 evaluate 层有了强制手段。
- **C10b 回归（旧版 C10b 缺陷）**：`clusters` 长度 479、`y/pred` 长度 959 时，旧版**静默混用**
  （point 用全部 959 条、CI 只用前 479 条的 cluster 结构）；现版抛
  `ValueError: 长度不一致（len(clusters)=479, len(y)=959, len(pred)=959）…拒绝静默混用`。PASS。
- **C10c**：`score` 含 NaN → `ValueError: score 含 NaN/Inf：请先在调用方剔除并记录剔除条数`。PASS。

### C12 判据分辨力（"每项都要能失败"的正面证明）
把四条新契约的**判据**抽成谓词，分别喂真实实现与故意造错的替身，要求"真实 True / 替身 False"：

| 项 | 谓词 | 真实 | 替身 |
|---|---|---|---|
| C12a | 缺 `positives` 列必须抛 KeyError | True | False（旧式静默版） |
| C12b | 长度不等必须抛 ValueError | True | False（旧版无校验） |
| C12c | 同时给 `gate_records`/`gate_recall` 且 `gate==gate_recall` | True | False（单口径 dict） |
| C12d | `full90` 必须 `usable_for_deployment=False` 且有告警 | True（full90） | False（answered_k 默认） |

全部 PASS。加上此前的 9 个负控（C1c、C2b、C2d、C2f、C3b、C4b、C4c、C5c、C7c），本轮**共 13 处"故意造错"**，
不存在"构造太温和导致全过"的风险。

---

## 4. 校验期间发现的问题（含状态）

| # | 位置（旧版行号） | 问题 | 影响 | 状态 |
|---|---|---|---|---|
| 1 | `worst_group_recall` L183 | `if 'positives' in sub.columns` 缺列时**静默跳过样本量门槛** | 传自定义汇总表会把阳性 20 的组当成"最差亚组"，结论失真 | **已修**（现版抛 KeyError + `min_n=None` 显式跳过 + `gate_applied`）；回归检查 C3c/C3e |
| 2 | `threshold_for_specificity` L235-239 | 只有"全判阴"可行时返回 `feasible=False`，而该点其实满足约束 | 下游按 feasible 过滤会丢掉唯一可行工作点 | **已修**（`feasible=True` + `degenerate=True`）；C4d |
| 3 | `metrics_at_specificity` L251 | `threshold=None` 时在**被评估的同一批数据**上自选阈值，无任何提示 | 等价于"看完结果挑阈值"，指标乐观偏倚 | **已修**（`UserWarning` + `threshold_selected_in_sample`）；C4f |
| 4 | `binary_metrics` L111 vs `group_metrics` L155 | 门槛口径不一致（记录数 vs 阳性数） | 同一批数据出现 `infer` / `count_only` 两种标签 | **已修**（`gate_records` + `gate_recall`，`gate≡gate_recall`）；C9d |
| 5 | `cluster_bootstrap_paired` L391 | `2*min(P(vals≤0),P(vals≥0))` 被命名 `p_two_sided` 当 p 值 | 分布不跨零时恰为 0，会被误读成"极显著" | **已修**（`p_two_sided` 删除，`p_boot_descriptive` + `p_mcnemar`）；C2g/C9e |
| 6 | 全局（旧版无此概念） | 无法区分"仅已答 K 题"与"完整 90 题"的分数 | 同一字段、AUC 从 0.63 变 0.86，读者无法分辨合法策略与后验上限 | **已修**（`info_scope` + `usable_for_deployment` + `require_scope_column`/`split_by_scope`）；C10a/C10a2 |
| 7 | `cluster_bootstrap_metric` L336 | `point` 用 `y.size`、索引来自 `clusters`，长度不等时静默混用 | "点估计用全部记录、CI 只用部分记录" | **已修**（`check_lengths`）；C10b |
| 8 | `binary_metrics` score | NaN 直接交给 sklearn（报错信息晦涩） | 掩码分数极易触发，调用方可能误以为模型 NaN | **已修**（主动 ValueError + 可执行提示）；C10c |

> 上述 8 条旧版均已由 env 修正，本轮以**回归检查**（item 文本带"回归"字样）持续守住；
> 其中的整改说明在 `evaluate.py` 的模块 docstring 里也标了对应检查号。

---

## 5. 未覆盖 / 已知局限

1. **只验证 `evaluate.py` 与它依赖的 `exp01.stats`（`bh_fdr`/`cluster_bootstrap_indices`/`auc_score`）**，
   没验证 `probe.py` / `policies.py` / `data.py`。
2. **覆盖率只查 recall 与 AUC**（用 `cluster_bootstrap_metric` 与 `cluster_bootstrap_ci` 两条路径）；
   specificity / fnr / balanced_accuracy 分支只做了点估计间接覆盖（`_stat` 逻辑同源）。
3. **`matched_specificity_compare` 只做了"能跑通 + 阈值来自 calib"的间接检查**（C4e 用它的底层函数），
   没有验证"多方法同特异度表"的每一列。
4. **cluster 结构只模拟了"每簇若干条记录"**；真实 `pattern_hash` 的簇大小分布更偏（726 条全零巨簇），
   实数据的 CI 宽度会更宽——这不影响"实现在按 cluster 抽样"这一结论，但引用实数据 CI 时不要外推本文件的宽度。
5. **未做多重比较族定义的检查**（BH 只验证算法实现，不验证"哪些 p 值该进同一族"——那是调用方纪律）。
6. **evaluate.py 可能继续被修改**：本文件结论绑定 C0 记录的 sha256，变更后必须重跑。

---

## 6. 对 02A–02E 的操作性要求（由本轮验证直接推出）

1. **任何"分数来自完整 90 题"的对照**必须 `info_scope='full90'` 并在表里保留 `info_scope` 列；
   **不得与 answered_k 结果同列比较**（C10a/C10a2）。
2. **同特异度对照**必须用 `matched_specificity_compare`，或把 calib 阈值显式传进 `metrics_at_specificity`；
   直接调默认参数（in-sample）得到的特异度约束是假的（C4f）。
3. **"无收益/有收益"的论证**：p 值用 `p_mcnemar`，不用 `p_boot_descriptive`；等效性用 `delta_equivalence`
   且必须报 CI（C2g/C9f）。真差等于 δ 时结论只能是 `inconclusive`。
4. **最差亚组**：只用 `worst_group_recall` 默认口径（阳性 n≥300）；若要放宽必须在表里写 `gate_applied=False`，
   否则 G2（n≈15）会永远是"最差亚组"（C3a/C3d/C3e）。
5. **配对比较**必须同人同索引（用 `cluster_bootstrap_paired`），不要用两个独立 CI 的重叠与否来代替配对检验（C2f）。

---

## 7. 产物

```
exp02_hidden_stratification/
  scripts/x_stat_synthetic_validation.py     # 校验实现（可重跑，固定 seed）
  outputs/x_stat/
    VALIDATION.md                            # 本文件
    validation_checks.csv                    # 50 行逐项清单（check_id/item/expectation/measured/verdict/severity/evidence）
    validation_summary.json                  # 机器可读汇总（含 evaluate.py 的 sha256、DGP 参数、逐项 measured）
    _run.log                                 # 最近一次完整运行的控制台输出
```
