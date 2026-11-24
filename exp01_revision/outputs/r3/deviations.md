# R3 deviations（偏离记录）

规范：`RESEARCH_SPEC_ROUND2.md` §R3。逐条记录偏离、原因与影响。

## D1 未修改原版 `exp01_probe.metric_vector`
- 写入边界只允许写 `exp01_revision/`。修正版以 `r_metrics_lib.metric_vector_v2()` 提供（返回 `[auc, balanced_acc, brier, logloss, alpha, beta, ece]`），原文件未动。
- 若要在 `e_probe.py` 内落地：把 `_METRICS` 的第 5 列 `calib_slope` 换成 `calib_alpha, calib_beta`（可选再加 `ece`），写盘循环自动跟随。

## D2 校准器的拟合位置
- 采用**训练集内独立校准分区**（按 `pattern_hash` 划出 25%），重复 3 次取均值。spec 允许「训练集内交叉拟合」或「独立校准分区」，本文选后者：每次重复的校准分区与 probe 完全不相交，语义最清楚。
- 代价：`none_nested` / `platt` / `isotonic` 三列的 probe 只用 75% train 训练，AUC 会略低于 `none_fulltrain`。**这是校准器需要独立数据的固有成本**，已在表里分列；不允许把 Platt 的 AUC 与全 train 的 AUC 直接比。

## D3 α/β 的诊断拟合位置
- `r3_calibration.csv` 的 α/β/ECE 是把**被评价的那个概率**在 val 上做一次 2 参数诊断回归，属标准做法（校准诊断 ≠ 校准器）。**校准器从未在 val 上拟合。**
- 文件用 `calibrator` 与 `fit_data` 两列显式区分「诊断」与「校准器」。

## D4 Reliability 分箱
- 主用**分位 10 箱**（等频），对偏斜的预测分布更稳；另给等宽 10 箱与分位 5 箱作敏感性（`r3_ece.csv` 的 `ece_eq10` / `ece_q5`）。分箱方式影响 ECE 绝对值，故 ECE 只作辅助量。

## D5 聚类 bootstrap
- val 共 2156 行、唯一 `pattern_hash` = 2156，每个单元每行只产生 1 条预测，故聚类=记录级重抽样。随机题序的 5 次重复是**先平均再评价**，不产生伪重复。（spec §0.4 的「窄 40 倍」警告针对「一份答卷 × 多条轨迹当独立样本」的设计。）

## D6 EIG 复核的范围与定义
- 只复核 `fixed_high_value` 题序 + logit 模型（hgb 未做熵复核）。
- 「实际 ΔH」= 把该题**真实作答**填入状态后模型自身熵的下降（模型内量）；另报 `realized_brier_true`（用真实标签算的 Brier 改善），后者才带外部信息。
- `ratio_exp_over_real_eig` 用 `|实际 ΔH|` 作分母；某预算下实际 ΔH 可能为 0 或负，该比值只作量级参考，不应单独引用。
- 候选作答分布用 val 实测边缘分布 vs `candidate_weights(top3)` 对比 TV/L1/对数损失/命中率。

## D7 未做的项目
- 未做多项校准（Dirichlet calibration）。本轮 R3 覆盖二分类阳性概率（本文）与per-class one-vs-rest（R2），预算内不再扩大。
- 未对 hgb 试 Platt/Isotonic 之外的再校准（beta calibration / temperature scaling）。
- 未把 EIG 复核扩到 `random` / `static_greedy` 题序（同一套代码可扩，属预算外）。

## D8 随机题序的「概率融合」问题（与 R2 的 D-R2-11 同源）
- 原版 `e_probe.py` 在随机题序下把 5 个**不同掩码**的概率先 `np.mean` 融合再算指标。5 个掩码的题目并集在 K=5 时平均覆盖 22.4 题（4.47×K），K=40 时 85.2 题（2.13×K），2156 行里没有任何一行的并集等于 K —— 融合值不能当作「K 题表现」。
- 本文件的主口径因此改为**逐次算指标再平均**（`pooling=per_repeat_mean`），bootstrap 在每轮重抽样内先逐重复取均值，CI 同时覆盖聚类与重复变异。
- 融合口径保留为 `calibrator=none_fulltrain_fused` 一行，仅用于与 EXP-01 原数字对照；它**不应**被当作该模型在 K 题下的校准表现。
- `r3_eig_recheck.csv` 不受影响：EIG 复核只用 `fixed_high_value` 单掩码题序。
