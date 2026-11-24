# R7 关键实验口径审查（SUMMARY）

> 规范：`RESEARCH_SPEC_ROUND2.md` R7（第 286–301 行）。
> 数据：`analysis_ready.csv`（SHA256 已校验，14,371×90）；划分沿用 `p3c.data.frozen_split`。
> 口径：探针/掩码/题序全部按 `e_probe.py` 与 `r2_multiclass.py` 的**同种子同参数**重跑
> （`SEED=config.BOOTSTRAP_SEED=20261124`；随机题序掩码 `default_rng(SEED+1000·rep+k)`）。
> 复跑：`cd exp01_revision/scripts; python r7_fusion_surface.py && python r7_audit.py`
> （约 35 s + 45 s）。**原版产物未改动**，唯一例外见 §9。
> 交叉验证：r-metrics 用独立实现在 `r2_pooling_contrast.csv` / `r2_pooling_coverage.csv`
> 复算了同一批数字，与本文**逐位一致**（6/6 单元，最大差 0.0）。

## 0. 判定汇总

| 项 | PASS | FAIL | PARTIAL | 最高严重度 |
|---|---|---|---|---|
| ① 随机题序重复 ×5 的聚合 | 2（1d, 1f） | **5（1a, 1b, 1c, 1e, 1g）** | 0 | **high** |
| ② pattern_hash 单分区 | 2（2a, 2b） | 0 | 0 | low |
| ③ 4 个种子是否互相污染 | 0 | 0 | 2（3a, 3b） | medium |
| ④ `e_next_item_gain` 的 stratum | 1（4c） | 0 | 2（4a, 4b） | medium |
| ⑤ 测试集保护声明 | 2（5a, 5c） | 1（5b） | 0 | medium |
| **合计 17 项** | **7** | **6** | **4** | **high ×4** |

**一句话结论**：R7 的五项里，②完全通过；③④是"措辞/可部署性"层面的部分不通过；
**①是实质性缺陷，且已经传播到 EXP-01-R2 的修正产物**——`e_probe.py` 与
`r2_multiclass.py` 都把 5 次不同随机掩码的分类概率先融合再算指标，等价于用了远超 K 题的信息；
⑤ 的实质（拟合/评价不碰 test）通过，但"test 未打开"的措辞与全样本描述统计自相矛盾（已改，见 §9）。

---

## 1. ① 随机题序 `N_REPEATS` 的聚合（**FAIL ×5，3 项 high**）

### 1.1 事实与量级

- 状态与预测**确实**逐次重建：`e_probe.py:193-208` 对每个 `rep` 单独调 `val_state`
  并单独 `predict` → "每次测评独立完成"这一步**没有问题**。
- 问题在聚合：
  ```python
  probs[(order, k)] = pp                          # e_probe.py:207（pp 是 5 个掩码的列表）
  P = np.mean([p[idx] for p in plist], axis=0)     # e_probe.py:254（先融合，再算 top-1/AUC）
  P = np.mean(probs[(order, k)], axis=0)           # e_probe.py:332, 424
  s_va = np.mean(preds[(order, k, "logit")], axis=0)   # e_probe.py:339, 428
  ```
- **决定性证据：掩码并集覆盖率**（`r7_detail.json → mask_union`，我的复算与 r-metrics 的
  `r2_pooling_coverage.csv` 一致）：

| K | 5 个掩码并集平均覆盖题数 | 占 K 的倍数 | 并集范围 | 并集**恰好等于 K** 的行数 |
|---|---|---|---|---|
| 5 | **22.36 题** | **4.47×** | 17–25 | **0 / 2156** |
| 10 | 40.06 | 4.01× | 32–48 | 0 / 2156 |
| 15 | 53.84 | 3.59× | 44–63 | 0 / 2156 |
| 20 | 64.35 | 3.22× | 54–73 | 0 / 2156 |
| 30 | 78.16 | 2.61× | 70–86 | 0 / 2156 |
| 40 | **85.21** | **2.13×** | 78–90 | 0 / 2156 |

  → **没有任何一行的并集等于 K**；K=40 的"4 次融合"实际已看到 **85/90 题**，接近全卷。
  因此 random 列在 K=40 的数字（top-1 0.390、`acc_within_positive` 0.890）根本不是 40 题性能。
- 指标虚高（`r7_repeat_fusion_metrics.csv`，第 1 组列）：

| K | top-1（逐次均值） | top-1（先融合） | 虚高 |
|---|---|---|---|
| 5 | 0.3026 | 0.3353 | **+3.3 pp** |
| 10 | 0.3271 | 0.3525 | +2.5 pp |
| 20 | 0.3488 | 0.3729 | +2.4 pp |
| 40 | 0.3712 | 0.3901 | +1.9 pp |

  融合次数扫描（1→5）在固定 K 下单调上升（K=5：0.3094→0.3307）
  → 指标随"融合了几个掩码"而涨，不是"K 题"的表现。
- 对账（`r7_reconcile_with_artifacts.csv`）：
  - 我的**融合值** vs `e_group_performance.csv` 的 `top1_all`：最大差 **5.6e-17**；
  - 我的**逐次均值** vs `e_overall_performance.csv` 的 `auc`：最大差 **1.1e-16**
    → 二分类主表**未受影响**（`e_probe.py:215-218` 是"逐次算指标再平均"）。

### 1.2 影响面（原产物 + 修正产物两栏，`r7_detail.json → impact_table`）

| 产物 | 阶段 | 受影响字段 | 状态 | 虚高幅度 |
|---|---|---|---|---|
| `e/e_group_performance.csv` | 原产物 | `top1_all` / `ovr_auc` / `recall_*` / `macro_recall` | **仍虚高，未修** | top-1 +3.3 pp (K=5)、+1.9 pp (K=40) |
| `e/e_group_vs_positive.csv` | 原产物 | `model_top1` / `increment_vs_rule` / `macro_increment` | **仍虚高，未修** | 模型臂 5 掩码融合 vs 层规则单次分数 → 增量偏大 |
| `e/e_group_pair_within_decile.csv` | 原产物 | 层内两两可分性 AUC | **仍虚高，未修** | 同上（`e_probe.py:424/428`） |
| `r2/r2_multiclass_metrics.csv` | 修正产物 | `acc_within_positive` / `acc_6class_all` / `macro_recall` | 我检查时（19:18 版）仍为融合口径；r-metrics 19:29 起改为 `pooling` 双口径（主=逐次） | `acc_within_positive` **+7.5 pp (K=5)**、+5.8 (K=10)、+5.5 (K=20)、+4.3 (K=40)；K=90 为 0（单掩码） |
| `r2/r2_confusion.csv` | 修正产物 | 5×5 / 6×6 计数 | 同上（新版分两套） | 由融合 argmax 生成 → 计数与 recall 同幅度偏乐观 |
| `r2/r2_per_class.csv` | 修正产物 | recall / precision / F1 | 同上 | 与 `acc_within_positive` 同量级 |
| `r2/r2_baselines.csv` | 修正产物 | `diff_model_minus_baseline` | **另一处口径错配**（见 §1.4） | K=5 差值 +0.163 → 诚实值 +0.088 |
| `r2/r2_calibration.csv` | 修正产物 | in-val 诊断（α/β/ECE/Brier） | 融合让概率更平滑 → 校准指标偏乐观；`nested_*` 属重拟合集成（非缺陷） | 量级小于准确率类 |
| `r2/r2_pooling_contrast.csv` / `r2_pooling_coverage.csv` | 修正产物 | 逐次 vs 融合完整对照、掩码并集 | **新增且正确** | 与我的独立复算差 **0.0**（6/6 单元） |

**逐格数字（`acc_within_positive`，r2 的核心指标）**
—— 我的复算与 r-metrics 的 `r2_pooling_contrast.csv` **逐位一致**：

| K | 融合（旧报告值） | 逐次均值（诚实值） | 虚高 |
|---|---|---|---|
| 5 | 0.7651 | **0.6904** | **+7.5 pp** |
| 10 | 0.8042 | 0.7462 | +5.8 pp |
| 20 | 0.8508 | 0.7958 | +5.5 pp |
| 40 | 0.8899 | 0.8468 | +4.3 pp |
| 90（full） | 0.9153 | 0.9153 | 0（只有 1 次掩码） |

`acc_6class_all` 虚高 +2.9～+4.6 pp；`macro_recall_5cls` +0.3～+3.5 pp；
`macro_f1_5cls` 方向不一致（−1.3～+4.5 pp）→ 五分类 F1 不适合用融合与否来判别，但绝对值同样受影响。

**注意**：r2 的"legacy 口径复现核对 `max_diff<1e-6`"**通过的原因是它复现了融合写法本身**，
所以该核对无法发现这个问题——复现性 ≠ 口径正确（规范 §0.5 已列此条）。

### 1.3 代码点清单（`r7_fusion_r2_surface.json → fusion_pattern_sites`）

| 位置 | 代码 | 判定 |
|---|---|---|
| `e_probe.py:254` | `np.mean([p[idx] for p in plist])` | 缺陷（掩码融合） |
| `e_probe.py:332` | `np.mean(probs[(order,k)])` | 缺陷 |
| `e_probe.py:339` | `np.mean(preds[(order,k,"logit")])` | 缺陷 |
| `e_probe.py:424` | `np.mean(probs[(order,k)])` | 缺陷 |
| `e_probe.py:428` | `np.mean(preds[(order,k,"logit")])` | 缺陷 |
| `r2_multiclass.py:226` | `Pbar[(order,k)] = np.mean(plist, axis=0)` | 缺陷（传播到 226/236/251/287/377/429） |
| `r2_multiclass.py:467` | `raw_va = np.mean([t_[0] for t_ in triples])` | **非缺陷**：同一掩码、不同 train 子集的重拟合集成（不引入超过 K 题的信息），但需标注 |
| `e_probe.py:215-218` | 逐次 `metric_vector` | 未受影响 |
| `d_l2 / d_l3 / d_l4` | `crossfit_val`（折间平均） | 未受影响 |
| `r3_calibration.py:321` | 遍历候选题的对数似然 | 未受影响 |

### 1.4 另一处独立的口径错配：`r2_baselines.csv` 的掩码次数不一致

`r2_multiclass.py:348-359` 的 `answered_baselines` 用 `keeps[(order, k, 0)]`
——**基线臂只有 rep0 的单次掩码**，而模型臂是 5 次融合。同一 K 下：

| K | 基线准确率（单掩码已答 K 题严重度规则） | `diff_fused` | `diff_per_repeat`（诚实） |
|---|---|---|---|
| 5 | 0.6021 | **+0.1630** | **+0.0883** |
| 10 | 0.6582 | +0.1460 | +0.0880 |
| 20 | 0.6963 | +0.1545 | +0.0995 |

→ "模型比严重度基线高 16 pp"里约 **7–9 pp 来自融合**，不是模型能力。
（r-metrics 已在其 deviations 单列此项；本表与其独立复算一致。）

### 1.5 跨题序可比性（1c）

`e_probe.py:199`：`reps = range(N_REPEATS) if order == "random" else range(1)`。
同一 K 下 random 用 5 次融合、`fixed_high_value`/`static_greedy` 只用 1 次。
K=5 时 random 融合后 top-1 = 0.3353、`fixed_high_value` 单次 = 0.2876，其中约 3.3 pp 来自融合。
**跨题序的绝对值不可比**（各臂内部对比仍同向）。

### 1.6 修复要求（给 r-metrics / Lead）

1. 多分类指标一律"每次掩码各算一次指标，再对指标取均值"（r2 已按 `pooling=per_repeat_mean` 落实）；
   `fused_prob_mean` 只能作历史对照列。
2. `r2_baselines` 的基线臂必须与模型臂**同掩码次数**。
3. `e_group_*` 三个产物需按同一口径重算（或用 `fused/per_repeat` 双列重报）。
4. 任何"K 题性能"的表述必须注明 pooling；K=40 的 random 列尤其不能当 40 题读。

---

## 2. ② `pattern_hash` 是否只出现在单一分区（**PASS ×2**）

| 种子 | 记录数 | 模式数 | 跨分区模式数 |
|---|---|---|---|
| 20261021 / 22 / 23 / 24 | 14,371 | 13,280 | **0 / 0 / 0 / 0** |

- 依据：`p3c/data.py:175-217` 的 `frozen_split` 按 `pattern_hash` 整簇分配，并逐组校验标签一致。
- 附带事实（2b）：val 的 2,156 条记录对应 2,156 个唯一模式（最大重复 1）
  → **val 上按 pattern_hash 聚类 bootstrap 等价于记录级 bootstrap**；
  重复集中在 train（唯一模式 8,969、最大重复 726），"分组交叉拟合"这一环才真正起作用
  （`d_common.py:169-191`）。

## 3. ③ 4 个种子是否互相污染（**PARTIAL ×2**）

- 单轮内部**没有**泄漏（②已证）。但 4 个种子是同一批 14,371 条记录的重划分：
  A 轮 val 有 **65.6%–69.0%** 落在 B 轮 train 里，最多 **17.6%** 落在 B 轮 test 里
  （例：20261021 的 val 有 66.7% 在 20261022 的 train 内）。
  → "4/4 种子同向"是**同一批记录的重划分稳定性**，有效重复次数≈1 次抽样。
- 措辞（3b）：字面"独立重复验证"**0 处**；但 `EXP-01_汇报.md:176`（§3.4）与 `:498`（Q&A）
  出现 **2 处"四条独立证据"**，把 L1/L2/L3/L4 四层分析当独立证据计数；
  `研究报告:355` 有 1 处"4/4 种子复现"。建议统一改写（§6）。

## 4. ④ `e_next_item_gain.csv` 的 stratum（**PARTIAL ×2, PASS ×1**）

- `e_probe.py:473`：`strata = [("group", g, g_va == g) ...]` —— **直接用完整答卷的真实群体标签**
  分层；`risk_decile` 用状态内风险分数 `p_now`（可部署）。
  数值核对（4c）：`n_rows` 与 val 各群体规模逐一对上（1211/15/439/58/75/358）→ 确认是真实标签分层。
- 可部署性检验（4b，K=10）：按真实群体 6 层有 4 个不同 top-1
  （`G0→S56, G2→S10, G3→S38, G5→S26, G6→S10, G7→S10`）；
  按风险十分位 10 层有 5 个（`D0–D3→S56, D4–D5→S45, D6→S10, D7→S74, D8–D9→S26`）。
  → "按层换题"的需求**可由可部署风险层支持**；"按真实群体最有效的题"只能作事后分析。

## 5. ⑤ 测试集保护（**PASS ×2, FAIL ×1**）

| 子项 | 实测 | 判定 |
|---|---|---|
| 拟合/选题/评价路径 | 只打乱 test 区块内部配对后重拟合：探针系数与 val 预测变化 **0.00e+00**；train-only MI 变化 0 | PASS |
| 全样本描述统计 | 全样本 vs 仅 train+val：MI 最大变化 0.0041 nats、total 的 sd 相对变化 0.38%；在 test 内按列打乱后 MI 最大变化 0.0381 nats | **FAIL**（这些量含 test 行） |
| 历史使用 | 规范 §0.1 已声明 test 在 Phase 1/2/2.1/2.2/3 与 EXP-01 多次使用；`lead_test_confirm.py` 又读一次 | PASS（声明与实际一致） |

## 6. 建议替换文本（给 Lead / r4）

1. `exp01_intrinsic/outputs/d/SUMMARY.md` §0 —— **已改**（见 §9）。
2. `EXP-01_汇报.md:176`：`四条独立证据全部指向同一方向：` →
   `四类分析（关联 / 增量 / 协同 / 序贯）在同一批数据上同向，但四者互不替代（见 R5 四层区分）：`
3. `EXP-01_汇报.md:498`：`…序贯增益 4 种子全负，四条独立证据同向。` →
   `…2 题预算下按答案换题在 4 次重划分中均为负（同一批记录的重划分稳定性，非独立验证）。`
4. `研究报告:355`：`4/4 种子复现` → `在 4 次重划分下同向（同一批记录，非独立验证）`。

## 7. 交付物

| 文件 | 内容 |
|---|---|
| `r7_audit.csv` | 17 项检查（check_id / category / expectation / measured / verdict / severity / evidence / note） |
| `r7_detail.json` | 全部实测（掩码并集含 `n_rows_union_equals_K`、聚合对照、r2 交叉核对、对账、跨种子重叠、分层核对、test 保护实验、**两栏影响面表**、基线错配） |
| `r7_repeat_fusion_metrics.csv` | ①的逐预算聚合对照 + 并入 r-metrics 的 `acc_within_positive` 双口径列 |
| `r7_reconcile_with_artifacts.csv` | 我的重算 vs `e_overall_performance.csv` / `e_group_performance.csv` |
| `r7_stratum_top1.csv` | ④的"真实群体 vs 可部署风险层"top-1 对照 |
| `r7_fusion_r2_surface.csv/.json` | 影响面：EXP-01-R2 同源复算 + 逐格虚高 + 代码点清单 + 未受影响清单 |
| `r7_fusion_r2_union.csv` | 各 K 下 5 掩码并集覆盖题数 |
| `SUMMARY.md` / `deviations.md` | 本文件 / 偏离记录 |

## 8. 与规范的对应

| 规范要求 | 本文位置 |
|---|---|
| ① `N_REPEATS` 是否各自独立完成测评后再算指标（`val_state` / `probs[(order,k)]=np.mean`） | §1.1–1.3 |
| ① 是否"等价于使用超过 K 题的信息" | §1.1（并集 4.47×K、0 行等于 K）、§1.2（R2 的 7.5 pp） |
| ② 同一 `pattern_hash` 只在单一分区 | §2 |
| ③ `SEEDS` 是否导致跨轮污染、被误称独立验证 | §3 |
| ④ `stratum` 是否用完整答卷真实模式作部署依据 | §4 |
| ⑤ 测试集保护声明与实际（全样本描述统计、历史使用、脚本访问点） | §5、§6 |
| "无问题也要留检查依据" | 每项均给 file:line 与实测数字（含 PASS 项） |

## 9. 本次一并修正的一处措辞（跨目录，已获 captain 授权）

`exp01_intrinsic/outputs/d/SUMMARY.md` §0 原写「**`test` 未打开**（留给 Lead 一次性确认）」，
与同文件 §9「MI 与 ρ_resp 用全部 14,371 条」矛盾。已改为：

> 只用 `train`(10,060) 拟合/选池/选题、`val`(2,156) 评估；**`test` 未进入拟合与评价**
> （模型侧一次性确认由 Lead 在汇总阶段完成）。描述统计（全局两两 MI、标准化裕度尺度、
> ρ_profile 上限）使用全样本 14,371 条（含 test 行），仅作描述、不参与任何选择或调参。

这是本任务对外部目录的**唯一**一处写入（单句替换，未动该文件其它内容）；
其余外部文件一律只读。
