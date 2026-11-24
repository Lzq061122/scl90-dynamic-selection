# R7 偏离记录（deviations）

> 规范：`RESEARCH_SPEC_ROUND2.md` R7（第 286–301 行）。本文件记录我做了什么、
> 哪些地方与派单字面不同、以及每处对结论的影响。**不允许事后改判定门槛**。

## D-R7-1 ①采用"重跑同口径片段"的动态验证，而非只读代码

派单要求"重点查 `val_state` 与 `probs[(order,k)] = np.mean([...])` 的聚合逻辑"。
代码阅读只能证明"存在融合写法"，不能证明"融合改变了指标"。因此我重建了
`e_probe` 的 5 个随机掩码（`np.random.default_rng(SEED + 1000*rep + k)`，
`SEED=config.BOOTSTRAP_SEED=20261124`，与 `e_probe.py:38,188` 一致），
用**同一种子同一种口径**重拟合两个探针，并给出两类聚合的数值差。

- 探针按 `e_probe` 同种子（`BOOTSTRAP_SEED`）拟合；此处我曾一度误用
  `SPLIT_SEED=20261021`，导致对账差 1.3e-3，已改为 `BOOTSTRAP_SEED` 后
  对账差降到 1.1e-16（见 `outputs/r7/r7_reconcile_with_artifacts.csv`）。
- 融合实验只覆盖 `random` 题序与 logit / 多分类两个探针；未覆盖 `hgb`
  （同一段聚合代码对它同样生效，属于同一缺陷的同一路径）。

## D-R7-2 ②③的粒度

- ②在 4 个种子下各查一遍（规范只要求"同一 pattern_hash 是否只出现在单一分区"）。
- ③的重叠比例按**记录**计数（不是按模式簇加权）；同时给出 train/val/test 的
  原始规模，便于读者自行换算。

## D-R7-3 ⑤的"test 保护"实验设计

最初我把 test 区块替换为随机整数，结果标准化尺度的 sd 变化 49.7%——这个数字
只说明"test 行确实被算进去了"，但幅度被"替换成极端值"放大了，不宜作为污染量级。
最终改为三层证据：

1. **真实污染幅度**：全样本 vs 仅 train+val 的同一统计量之差（MI、sd）；
2. **结构依赖**：只破坏 test 区块内部的题目间配对（按列打乱、边际不变），
   看 MI 是否随之改变（若不变，说明该统计量其实不含 test 的配对信息）；
3. **路径隔离**：只改 test 内容后重拟合探针，系数与 val 预测是否逐位不变。

## D-R7-4 未覆盖的范围

- 未评估 `phase2_*` / `phase3_*` 历史算法自身的泄漏与评估口径（超出 R7 五项）。
- 未复核 `e_group_pair_within_decile.csv` 的聚类 bootstrap 分辨率问题（属 R2 范围）。
- ④只做了"分层来源 + 可部署性"两项核查，未重算 `e_next_item_gain` 的 ΔH 本身
  （该量与 R3 的校准问题相关，属 R3 范围）。

## D-R7-5 附加产物

除派单必交的 `r7_audit.csv` / `r7_detail.json` / `SUMMARY.md` / `deviations.md`，
额外写了证据附件（均为让判定可复核，不改变任何原版产物）：

- `r7_repeat_fusion_metrics.csv`：①的逐预算聚合对照（含融合次数扫描），
  并**并入 r-metrics 的 `r2_pooling_contrast.csv` 双口径列**，保证报告里只有一套数；
- `r7_reconcile_with_artifacts.csv`：我的重算 vs `e_overall_performance.csv` /
  `e_group_performance.csv` 的逐项对账；
- `r7_stratum_top1.csv`：④的"按真实群体 / 按可部署风险层"top-1 对照；
- `r7_fusion_r2_surface.csv` / `.json` / `r7_fusion_r2_union.csv`：①的**影响面**——
  只读复算 `exp01_revision/scripts/r2_multiclass.py` 的口径、逐格给出融合 vs 逐次的差、
  列出全部融合代码点与"未受影响"清单。

## D-R7-6 影响面检查扩到 EXP-01-R2（按 captain 追加要求）

初版只查了 `exp01_intrinsic/`。追加检查发现 `r2_multiclass.py:226`
（`Pbar[(order,k)] = np.mean(plist, axis=0)`）是同一行逻辑，且被 r2 的**全部**主要产物沿用。

- 复现方式：按 r2 的题序/探针/掩码种子**重跑该片段**（不修改 r2 的任何文件），
  与 `r2_multiclass_metrics.csv` 的 `acc_within_positive` 对账到 **1.1e-16**。
- 与 r-metrics 的独立实现交叉核对：`r2_pooling_contrast.csv`（其 `POOL_PRIMARY=per_repeat_mean`）
  与我的 `r7_fusion_r2_surface.csv` 逐格差 **0.0**（6/6 单元，fused / per-repeat / delta 三项）。
- 因此 `r7_detail.json` 的 `impact_table` 是**两栏**（原产物 / 修正产物），并注明
  "哪些修正后仍虚高、哪些已由 r-metrics 修好"。写报告时任何"K 题性能"都必须注明 pooling。

## D-R7-7 对外部目录的唯一一处写入（已获 captain 授权）

`exp01_intrinsic/outputs/d/SUMMARY.md` §0 的「`test` 未打开」与同文件 §9
「MI 与 ρ_resp 用全部 14,371 条」自相矛盾。按 captain 指示，我做了**单句替换**
（改成「`test` 未进入拟合与评价……描述统计使用全样本 14,371 条，仅作描述」），
未改该文件其它内容。除此之外 `exp01_intrinsic/**` 全程只读。

## D-R7-8 检查项数量

派单的 5 项被拆成 **17 条可判定检查**（每项含子检查，PASS 项也留依据）。
判定分布：PASS 7 / FAIL 6 / PARTIAL 4；严重度 none 5 / low 3 / medium 5 / high 4。
high 4 条为：1a（融合存在）、1b（融合幅度）、1e（R2 受影响）、1g（两栏影响面）。

## D-R7-9 写入边界（最终）

写入范围：`exp01_revision/outputs/r7/`、`exp01_revision/outputs/figures/r7/`、
`exp01_revision/scripts/r7_audit.py`、`r7_fusion_surface.py`、`run_all_r57.py`、`r5_common.py`。
外部目录：仅 §D-R7-7 的单句修正。`exp01_intrinsic/outputs/**` 其余部分只读
（`pd.read_csv` / `read_text`）。
