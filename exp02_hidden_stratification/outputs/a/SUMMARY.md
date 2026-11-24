# EXP-02A SUMMARY — 固定题量下的隐性识别缺陷

> 规范：`RESEARCH_SPEC_ROUND2.md` §2.7　｜　执行：e02ab（t5）　｜　代码：`scripts/a_00_run.py`、`scripts/a_01_analyze.py`（共用 `scripts/ab_common.py`）
> 出表口径：`OUTPUT_CONVENTIONS.md` v1（`info_scope` / `positives` / `gate_recall` / `p_value_recommended`）
> 报告分区：**val**（n=2,156，阳性 945）。阈值与校准**只在 calib（n=3,018）**上定；`test` 未读（留给 Lead 一次性汇总）。

**一句话结论**：困难阳性群**真实存在**，但它的主要来源不是"模式身份（G3 vs G7）"，而是
**贴着翻转边界（`flip_distance` 小）+ 严重度低**：在同特异度 0.90 下 G3 的召回比 G7 低 8.9 个百分点，
**按 `flip_distance` 分层后只剩 1.7 个百分点（置换 p=0.27）**；G3 内部真正难的是
`flip_distance ≤ 1` 的子群（K=20 召回 0.785，K=40 仍只有 0.720）。**动态单步选题（`dynamic_greedy`）不但没改善，反而显著更差**。

---

## 1. 数据与口径（先说清可推断范围）

| 项 | 值 |
|---|---|
| `analysis_ready.csv` | SHA256 校验通过，14,371 × 90，无缺失（`exp01.data` 只读） |
| 分区 | fit 7,042 / calib 3,018 / **val 2,156** / test 2,155（`pattern_hash` 整组隔离） |
| val 阳性 | 945（43.8%）；G3 439、G7 358、G6 75、G5 58、G2 15、G0（阴性）1,211 |
| `flip_distance` | `status=ok`、覆盖率 1.0（R6 精确 MILP 产物，按位置对齐 + record_id 校验） |
| 困难子群 | `hard_positive`=930（G3/G5/G6/G7）、`hard_near_boundary`=275，阈值 4.0 分 |
| 分类器 | `MaskedProbe`（540 维掩码 one-hot + L2 logit），**只在 fit 上拟合**；每 (策略, K) 一个 Platt 校准器（calib） |
| 门槛（预声明） | n≥300 推断 / 80–300 探索 / <80 只报计数；δ=2 个百分点（`C.DELTA_MIN_RECALL`） |

**可推断范围（必须和数字一起读）**：val 里**只有 G3（439）与 G7（358）达到 n≥300**。
G5（58）、G6（75）、G2（15）在 val 上**只够报计数**，因此**在预声明门槛内只有 G3/G7 可比较，
最差者恒为 G3**——36 个（策略×K）主行里 `worst_group` 全部是 G3。
这不是"G3 比所有群体都差"的证明，而是"G3 比 G7 差，其余群体在本分区没有推断力"。
该句在表内自证：`a_overall_by_budget.csv` 的 `groups_used` 列逐行为 `G3;G7`、
`gate_metric_worst_group=positives`、`n_groups_used=2`（env 终审时复核过 96/96 一致）。

## 2. 主结果：同特异度 0.90 下的总体性能（`a_overall_by_budget.csv`）

阈值逐 (策略, K) 在 calib 上取"满足特异度 ≥0.90 的最小阈值"，再原封不动用到 val。val 实测特异度
都在 0.886–0.916（±1.6 个百分点），**36 行里 5 行超出预声明 ±1pt 容差**（见 `deviations.md` D-A4），
这些行在表里 `spec_within_tol=False`，不作同特异度主张。

| 策略 | K=5 | K=10 | K=20 | K=40 | AUC(K=20) | PR-AUC(K=20) | 漏报数(K=20) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `static_greedy` | 0.823 | 0.891 | **0.947** | 0.954 | 0.982 | 0.981 | 50 |
| `fixed_high_value` | 0.794 | 0.876 | 0.922 | 0.938 | 0.976 | 0.973 | 74 |
| `random`（种子 20261021） | 0.603 | 0.737 | 0.840 | 0.892 | 0.940 | 0.936 | 151 |
| `dynamic_greedy` | 0.722 | 0.777 | 0.843 | 0.910 | 0.960 | 0.956 | 148 |
| `original_order` | 0.567 | 0.711 | 0.766 | 0.881 | 0.925 | 0.914 | 221 |
| `rule_aware_ref`（规则知情，单独报告） | 0.585 | 0.681 | 0.785 | 0.869 | 0.929 | 0.919 | 203 |

- 召回 CI（聚类 bootstrap，1000 轮 / 2,156 个 `pattern_hash` 簇）：`static_greedy` K=20 为
  **0.947（0.933–0.961）**；K=5 为 0.823（0.800–0.849）。
- **AUC 与固定阈值召回是两件事**：`dynamic_greedy` 的 AUC（0.960）高于 `random`（0.940），
  同特异度召回却低 0 个百分点量级地差——按规范 §0.5 不作互相替代。
- `random` 的三个种子在 K=20 上召回 0.840 / 0.815 / 0.863（±2.4pt），**同 K 同策略的种子波动
  本身就大于"策略间 1–2pt 的差异"**，所有跨策略比较都按同人配对做（见 §7）。

## 3. 分组识别：G3 是否确实更难（`a_group_recall.csv`，K=20 单点）

| 群体 | n | static_greedy | fixed_high_value | dynamic_greedy | original_order | gate |
|---|---:|---:|---:|---:|---:|---|
| G3 | 439 | 0.911（0.883–0.939） | 0.863 | 0.779 | 0.563 | infer |
| G7 | 358 | 1.000（1.000–1.000） | 0.994 | 0.947 | 0.983 | infer |
| G6 | 75 | 0.933 | 0.947 | 0.773 | 0.867 | count_only |
| G5 | 58 | 0.983 | 0.983 | 0.966 | 0.983 | count_only |
| G2 | 15 | 0.667 | 0.533 | 0.133 | 0.267 | count_only |
| `hard_positive` | 930 | 0.952 | 0.928 | 0.855 | 0.770 | infer |
| `hard_near_boundary` | 275 | 0.873 | 0.804 | 0.720 | 0.422 | explore |

**判断：证据支持"G3 在已检验的策略与题量下，是预声明门槛内可比的两组中更差的一组"**
（G3 vs G7：−8.9pt，簇随机化 p=0.002；表内 `groups_used=G3;G7`）。
**但"最难"这个头衔属于 G3 内部的 `flip_distance ≤ 1` 子群**，不是 G3 这个标签（§5）。

## 4. 哪些模式贡献最多漏报（`a_miss_composition.csv`、`a_miss_by_stratum.csv`）

`static_greedy` 的漏报构成（占全部漏报的比例）：

| K | G3 | G6 | G2 | G5 | G7 | `hard_near_boundary` |
|---|---:|---:|---:|---:|---:|---:|
| 10 | 73.8% | 11.7% | 8.7% | 1.9% | 3.9% | 64.1% |
| 20 | 78.0% | 10.0% | 10.0% | 2.0% | 0.0% | 70.0% |
| 40 | 97.7% | 0.0% | 2.3% | 0.0% | 0.0% | 86.0% |

- **漏报高度集中**：K≥20 后 78–98% 的漏报落在 G3；`hard_near_boundary`（275 人，占阳性 29.1%）
  贡献了 70–86% 的漏报。
- 按 `flip_distance` 分档（`a_miss_flip_hist.csv`、图 3）：漏报集中在 `flip_distance ≤ 5` 的区间，
  而全部阳性的分布更靠右——**漏报与"贴着边界"几乎是同一件事**。
- 按「群体×边界×严重度」细格（`a_miss_by_stratum.csv`）看，最大的单格漏报源是
  `G3|c1|sev3-4|flip<=1`，其次是 `G3|c1|sev4|flip2-5`。

## 5. G3 内部是否存在更难的细分群（`a_g3_substrata.csv`）

`static_greedy`，G3 全为单条件（C3 唯一），按边界距离分档：

| G3 子群 | n | K=10 | K=20 | K=40 | CI(K=20) | gate |
|---|---:|---:|---:|---:|---|---|
| **`flip ≤ 1`** | 93 | 0.591 | **0.785** | 0.720 | 0.700–0.859 | explore |
| `flip 2–5` | 211 | 0.872 | 0.934 | 0.934 | 0.899–0.965 | explore |
| `flip 6–10` | 104 | 0.913 | 0.952 | 0.981 | 0.911–0.990 | explore |
| `flip 11–20` | 31 | 0.935 | 1.000 | 1.000 | — | count_only |

**判断：证据支持"G3 内部存在明显更难的细分群"**——`flip_distance ≤ 1`（"降一分就翻"的那批）。
它约占 G3 的 21%，K=20 召回比同组其余人低 15–22 个百分点，**K=40 仍停在 0.72**（K=20 与 K=40 的
CI 大幅重叠，不能宣称"加题让它更差"，但可以宣称"加题没能把它救上来"）。
其余维度：`trigger_factor`（触发因子）里只有 obsessive 达到可推断样本量（321 人，召回 0.991），
relationship / Hostility / paranoia / somatisation / anxiety / Psychotic 全是 count_only（3–49 人），
**不能据此说"某类症状更难"，只能说"除 obsessive 外没有足够样本下结论"**。

## 6. 差异是否主要来自严重度/边界距离（`a_severity_controlled.csv`、`a_common_support.csv`）

先给一个必须先看的结构性事实（`a_common_support.csv`）：

| 分层方案 | 共同格数 | 覆盖 G3 | 覆盖 G7 |
|---|---:|---:|---:|
| `flip_bin` | 2（6-10、11-20） | 30.8% | 20.4% |
| `severity_quintile` | **0** | 0% | 0% |
| `flip_bin × severity` | **0** | 0% | 0% |

**G3 与 G7 在 `flip_distance` 与严重度上几乎不重叠**：按严重度做匹配**没有任何共同格**，
所以"控制严重度后 G3 是否仍更难"在本数据里**不可识别**，任何给出数字的分组回归都是外推。

Mantel–Haenszel 加权的调整差（`static_greedy`，K=20，负值 = G3 更差）：

| 对比 | 未调整 | 控 `flip_bin` | 控严重度 | 同时控 |
|---|---:|---:|---:|---:|
| G3 vs G7 | **−0.089**（−0.114, −0.064）p=.002 | **−0.017**（−0.035, −0.004）p=.273 | 不可识别 | 不可识别 |
| `near_boundary` vs 其余困难阳性 | **−0.112**（−0.150, −0.074）p=.002 | **−0.016**（−0.092, +0.070）p=.285 | −0.079（−0.135, −0.029）p=.002 | −0.028（−0.104, +0.060）p=.066 |

**判断：证据支持"差异主要来自边界距离，而不是模式身份"**。控 `flip_distance` 后：
G3 vs G7 的差从 −8.9pt 掉到 −1.7pt（低于预声明 δ=2pt，但 CI 未完全落在 ±δ 内，按
`delta_equivalence` 只能记 **inconclusive**，不能宣称"无差异"）；
`near_boundary` vs 其余的差从 −11.2pt 掉到 −1.6pt（p=.285）。
控制**严重度**只能吸收一部分（−7.9pt 仍显著），因为严重度与边界距离不是同一个量
（`flip_distance` 只看"离翻转多远"，severity 看总分绝对水平）。

## 7. 控制后模式是否仍有额外解释力（`a_control_models_full90.csv`，`info_scope=full90`）

在**阳性子样本**上建模 P(漏报)：M2 只用控制量（`flip_distance_z`、`total`、`max_factor_mean`），
M3 = M2 + 分组哑变量（G3/G5/G6 vs G7），ΔAUC(M3−M2) 的聚类 bootstrap（300 次重拟合）：

| 策略 | K | 子样本 | n | AUC(M2) | AUC(M3) | ΔAUC | 95% CI | 重抽样 >0 比例 | 结论 |
|---|---|---:|---:|---:|---:|---:|---|---:|---|
| static_greedy | 20 | 全部阳性 | 945 | 0.822 | 0.841 | **+0.018** | 0.000 – 0.051 | 97.7% | 边界性 |
| static_greedy | 20 | 困难阳性 | 930 | 0.830 | 0.839 | +0.009 | −0.001 – 0.036 | 92.3% | 证据不足 |
| static_greedy | 20 | **共同支撑内**（flip 6–20） | 300 | 0.861 | 0.905 | +0.045 | −0.001 – 0.107 | 86.4% | 证据不足 |
| static_greedy | 30 | 全部阳性 | 945 | 0.883 | 0.890 | +0.006 | 0.000 – 0.023 | 98.0% | 边界性 |
| static_greedy | 40 | 全部阳性 | 945 | 0.919 | 0.919 | +0.000 | −0.000 – 0.007 | 87.7% | 无额外解释力 |
| dynamic_greedy | 20 | 困难阳性 | 930 | 0.806 | 0.808 | +0.003 | 0.000 – 0.014 | 97.3% | 效应量可忽略 |

**判断：证据不足（偏"没有"）**。控制边界距离与严重度后，模式标签的**增量**解释力最多
1.8 个 AUC 百分点（K=20），在 K=40 归零，在共同支撑内为 4.5pt 但 CI 跨 0。
即：**"G3 更难"基本可以被"G3 更贴边界"替代，模式本身没有稳定的额外解释力**。
注意 M1（只放分组、不带控制）的 ΔAUC 为负（−0.02 ~ −0.06，见表内 `dAUC_M1_minus_M2`）——
只用模式标签比只用边界/严重度更差，这进一步说明模式标签是个粗代理。

## 8. 困难是否随 K 消失（`a_group_curve.csv`、`a_trend_by_budget.csv`）

`static_greedy`，同特异度 0.90，召回随 K（每题的斜率）：

| 子群 | K=5 | K=10 | K=20 | K=40 | Δ(K40−K5) | 斜率/题 |
|---|---:|---:|---:|---:|---:|---:|
| G3 | 0.774 | 0.827 | 0.911 | 0.904 | +0.130 | 0.004 |
| G7 | 0.916 | 0.989 | 1.000 | 1.000 | +0.084 | 0.002 |
| `hard_near_boundary` | 0.691 | 0.760 | 0.873 | 0.865 | +0.175 | 0.005 |

**判断：证据不支持"困难随题量消失"**。两个理由：
(1) G3 与 G7 的差距在 K=5→40 全程存在（K=20 时 8.9pt），**没有收敛到 0**；
(2) G3 内部最难的 `flip ≤ 1` 子群在 K=40 仍只有 0.720，**加题对它几乎无效**。
题量只能把"容易的阳性"从阴性里拉出来，对贴边阳性作用有限——这与 §6 的机制解释一致。

## 9. 动态选题是否改善（`a_paired_tests.csv`）

同人配对（同一位受测者、同一分类器、同特异度阈值），`dynamic_greedy` 对比其他策略：

| 对比 | K | 子群 | 召回差 | 95% CI | McNemar p | δ 判断 |
|---|---:|---|---:|---|---:|---|
| dynamic − static | 10 | 全部阳性 | **−0.114** | −0.140, −0.089 | <0.001 | inferior |
| dynamic − static | 20 | 全部阳性 | **−0.104** | −0.124, −0.083 | <0.001 | inferior |
| dynamic − static | 20 | G3 | **−0.132** | −0.167, −0.098 | <0.001 | inferior |
| dynamic − fixed_high_value | 20 | 全部阳性 | −0.078 | −0.100, −0.056 | <0.001 | inferior |
| static − fixed_high_value | 20 | G3 | +0.048 | 0.022, 0.080 | 0.003 | superior |
| static − original_order | 20 | G3 | +0.349 | 0.298, 0.401 | <0.001 | superior |
| rule_aware_ref − static | 20 | G3 | −0.337 | −0.394, −0.286 | <0.001 | inferior |

**判断：证据不支持"单步动态选题有收益"，且证据支持它更差**。三个可能原因（都在数据里可见）：
(1) `dynamic_greedy` 的候选池（25 题，按互信息排序）每步重算，K=5 时它就已经丢掉
`fixed_high_value` 前 5 题里的高价值题；(2) 它优化的是**单步期望风险下降**，
而分数是 0–4 有序、收益不对称，"期望风险"会被大量 0 分主导；
(3) 它的 AUC 不低（K=20 为 0.960，仅次于 static 的 0.982），但**同特异度下的召回**低——
再次说明排序能力 ≠ 固定阈值下的识别能力。

## 10. 阴性结果与不支持的主张（按规范 §0.4 第 6 条保留）

1. **不支持**"G3 的额外难度来自模式本身"：控制边界距离后增量解释力 ≤1.8pt 且 K=40 归零。
2. **不支持**"动态单步选题在当前状态表示下优于固定题序"：全 K、全子群方向一致地更差。
3. **不支持**"规则知情题序更早稳定 C3"：`rule_aware_ref` 在 G3 上比 `static_greedy` 低 33.7pt
   （规则轮转把 C3 的 9 个因子均匀铺开，但 C3 只需**一个**因子越线，均匀铺开反而稀释了单因子深度）。
4. **不可识别**"控制严重度后 G3 是否仍更难"：G3 与 G7 在严重度上**没有共同格**。
5. **不能宣称**"加题可以解决贴边阳性"：`flip ≤ 1` 子群 K=40 仍 0.720。

## 11. 局限（与结论强度直接相关）

1. **G5/G6/G2 在 val 上只够报计数**（58 / 75 / 15）：规范 §2.7 把它们列为"主要群体"，
   但预声明门槛让它们在本分区无法进入推断。这是**样本量事实**，不是分析选择。
   若 Lead 需要 G5/G6 的推断，只能合并分区或降低门槛——两者都需在汇总阶段显式声明。
2. **单一划分**（`SPLIT_SEED=20261021`）：跨种子波动（`random` ±2.4pt）与部分策略间差异同量级；
   本报告的跨策略结论都用了同人配对 + 聚类 CI，但**没有做跨划分重抽样**。
3. **分类器是掩码 logit**：HGB 只用于 02B 的"只换分类器"对照（此处不用）。
4. 探针**不含因子映射**（纯数据驱动路线）；`rule_aware_ref` 单独报告，未混入主结论。
5. `flip_distance` 是**规则层**的可达性距离（"至少降多少分能翻转"），不是行为层概率。

## 12. 图表 → 源表

| 图（`outputs/figures/a/`） | 源表 | info_scope |
|---|---|---|
| `a_fig1_recall_by_budget.png`（spec 2.12 图1） | `a_group_curve.csv` | answered_k |
| `a_fig2_miss_composition.png`（图2） | `a_miss_composition.csv` | answered_k |
| `a_fig3_flip_distance_missed.png`（图3） | `a_miss_flip_hist.csv` | answered_k |

登记文件：`outputs/x/fig_manifests/a.json`（已填三条 `source`）。

## 13. 复现

```powershell
$env:PYTHONPATH = "exp01_intrinsic\src;exp02_hidden_stratification\src"
$env:PYTHONIOENCODING = "utf-8"
cd scl90-dynamic-selection
python exp02_hidden_stratification\scripts\a_00_run.py --check-prefix   # 前缀等价自检
python exp02_hidden_stratification\scripts\a_00_run.py                  # 16 次回放（~65 s）
python exp02_hidden_stratification\scripts\a_01_analyze.py              # 表+图（~255 s）
python exp02_hidden_stratification\scripts\x_table_lint.py --strict      # 出表自检
python exp02_hidden_stratification\scripts\ab_verify.py                  # 交付自检（含本目录数字对拍）
```
逐人中间结果只在 `outputs/cache/ab/*.npz`（`.gitignore` 排除），`outputs/a/` 全为聚合表；
02A 按设计不写 `outputs/_traces/`（见 `deviations.md` D-A12）。
`ab_verify.py` 会从 CSV 重算本 SUMMARY 引用的关键数字（0.947 / G3 0.911 / flip≤1 0.785 /
−0.089→−0.017 / 严重度无共同格 等），不一致即非零退出。
