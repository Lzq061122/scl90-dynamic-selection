# EXP-01C 偏离与实现说明（deviations）

记录相对 `EXPERIMENT_SPEC_EXP01.md` 第 4 节 EXP-01C 的偏离与实现选择；预声明判定门槛
（脚本 `RULES`）**未事后修改**。

## D1 全样本 vs train-only
- 题目价值矩阵（`c_item_auc_global/by_group/pairwise`、`c_item_mi_ig`、`c_rank_by_group`、
  `c_coverage`）用**全样本 n=14371 条**计算。理由：这些是描述性排序统计，不拟合模型、
  不选阈值、不做特征选择，不构成对 test 的"使用"；且 G2 仅 84 例，train-only 会降到
  54–65 例，低于 n≥80 的软门槛而无法按规范报告。
- 4 种子稳定性（`c_stability`）**只用各 seed 的 train 划分**重算排序，不把 val/test 用于定排序。
- 未用 test 做任何方法或阈值选择；test 的一次性确认留给 Lead 在汇总阶段执行。

## D2 聚类 bootstrap 的自建实现
- 为完成 16 个分析族 × 1000 次聚类 bootstrap，采用"簇×题×取值计数矩阵 + GEMV"实现
  （AUC 可写成计数矩阵的线性泛函）。
- 正确性验证（写进 `c_run_meta.json` 的 `bootstrap_validation`）：
  1. 同一 RNG 序列下重放，结果一致（float32 GEMV 精度 max|Δ|=2.98e-08）；
  2. 点估计与 `stats.auc_score` 逐题完全一致（max|Δ|=0.00e+00）；
  3. 重采样单位 = `pattern_hash` 簇（共 13280 个簇），抽样序列与
     `stats.cluster_bootstrap_ci` 的 `rng.integers(0, n_cluster, n_cluster)` 完全对齐。
- 配对性：所有分析族共享同一批簇权重向量，故"组内 AUC − 全局 AUC"的 CI 是配对 bootstrap。

## D3 多重比较
- 逐题 p 用记录级 Mann-Whitney（渐进近似）；BH-FDR 在每个族内（90 题）做。
  记录级 p 忽略聚类相关，**偏乐观**，结论以聚类 bootstrap CI 为主证据。
- 本轮各族 p 值 NaN 个数合计 = 0，故 `stats.bh_fdr` 的 NaN 修正
  不改变任何 q 值（修正前后逐位一致）。

## D4 "专科题"口径
- 主口径按规范建议：全局 AUC 排名后 50%（rank>45/90）且在该群体内进 top-10。
- 另设两个**非主判定**的补充口径，均在同一 CSV/SUMMARY 显式标注：
  `sensitivity_global_rank_gt30`（全局排名 >30）与
  水平校正残差（Δ 减去该群体 90 题 Δ 的中位数）。
- 判定问题 Q1 只用主口径；未因结果不理想而放宽门槛。

## D5 G2 与样本门槛
- G2 n=84 处于 80≤n<300 区间，按预声明**只做描述与区间估计**并标注 `tier=探索`，
  其 CI 与排序不用于推断级结论；n<80 的 G1/G4 观测为 0，无样本。

## D6 并列值 / tie-break
- 全流程排序统一 `np.argsort(-auc, kind='stable')`：AUC 完全相等（<1e-12）时按题号
  升序（S1→S90）取前 K。本轮共 0 个并列组、
  0 处边界并列（第 10/11 名 AUC gap 最小
  9.98e-04），故 tie-break 不影响任何 top-10 组成。
- 明细见 `c_stability.csv` 的 `dimension=tie_handling` 行（含每组的边界并列题数与可选组成数）。

## D7 图表与因子覆盖
- `c_value_heatmap.png` 的题目按 9 因子排列；SCL-90 有 7 题不属于任何 9 因子
  （S19/S44/S59/S60/S64/S66/S89），单列为"附加题"组，**不丢题**（90 题全覆盖，脚本内断言）。
- 额外画了全局 AUC 条带（热力图上方），便于对照"全局价值 vs 组内价值"。
