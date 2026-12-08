# EXP-01 与 EXP-02 勘误

EXP-03 保留最初发布的冻结数表，修订报告中的引用与结论，补齐历史工作点缺少的临界指标。运行 `python exp03_boundary/historical.py` 可复算。统计单位为历史答卷和完整答卷模式，结果只反映完整 R0 判定的一致性。

| 原问题 | 核对结果与正确口径 | 可复算证据 |
|---|---|---|
| EXP-01 随机 5 题模式准确率仍有简报沿用跨掩码融合值 | 分母为 val 的 945 名阳性。5 次随机出题逐次计分后平均 0.6904，融合值 0.7651 涉及平均 22.36 个不同题目。固定高价值题序的同口径为 0.6444，静态贪心为 0.6265。 | exp01_revision/outputs/r2/r2_multiclass_metrics.csv、r2_pooling_coverage.csv |
| 严重度对照混用全卷与前缀，摘要仍引用废弃配方 | 仅已答 5 题总分、训练阳性 10 分位分箱主配方为 0.6717，模型配对优势 1.8624 个百分点，95% CI 0.8296–2.9149。点估计低于 2 个百分点，区间跨越该实践门槛。该差异不能证明具体的因果机制。 | exp01_revision/outputs/r2/r2_baselines.csv |
| EXP-01 用 OLS 斜率诊断概率过度自信 | 主表使用二项 logistic 校准截距与斜率。随机 5 题 logit 的 β=1.538（95% CI 1.451–1.625），α=0.145，Brier=0.1560。旧 OLS 的 0.04–0.19 不能按理想 logistic 斜率 1 解读。 | exp01_revision/outputs/r3/r3_calibration.csv（random/5/logit/none_fulltrain） |
| EXP-02 的“同特异度”“最大召回”混入阈值迁移值 | 旧探针 90 题，calib 特异度目标 0.90，val 实测召回/特异度 0.9450/0.8951。严格在 val ROC 按实际特异度 ≥0.90 事后枚举，最大召回 0.9439。后一结果用过 val 标签，仅用于界定旧探针。 | results/historical_roc.csv |
| 原报告将 20→90 题的旧探针平台推及规则或信息上限 | 39/40 个工作点在原校准数据及候选网格内不可行。完整 90 题可直接依 R0 确定判定；新模型在相同真实前缀的结果见 EXP-03 固定预算表。 | exp02_hidden_stratification/outputs/e/e_workpoints.csv、results/fixed_test.csv |
| 原冻结主表缺少临界组，且“最差主要亚组”“困难阳性”曾被替代使用 | 原工作点 val 为 TP 897、FN 48、TN 1,100、FP 111，平均 20.9114 题，临界 TP 239/FN 36，召回 86.91%。原始三个已发布标量均复现。已补充未来导出器的临界阳性数、漏报和召回。 | results/historical_recount.json |
| 将 40.4% 解读为“被判阴者中”的比例 | 固定高价值题序、τ=0.15、距离 ≤1 层的阳性 94 名，漏报 38 名，即 40.43%。同层判阴 117 名（含真阴与漏报），其平均题量 18.99。 | exp02_hidden_stratification/outputs/b/b_who_stopped_early.csv |
| 困难阳性召回差的上下限抄反 | 固定高价值题序、τ=0.15、对固定 40 题的差为 −0.02043，区间按下限到上限为 [−0.03096, −0.01173]。 | exp02_hidden_stratification/outputs/b/b_group_earlystop.csv |
| 旧校准集与题序训练集的关系，以及旧 test 的使用记录 | 旧题序用了全部 10,060 份 train，覆盖历史 calib。EXP-02 负责人已在 test 确认过两种题序、四个预算。EXP-03 将整个历史 train 作为开发区，val 选阈，历史 test 只作本阶段冻结后评价。 | reference/static_greedy.json、exp02_hidden_stratification/outputs/lead/test_confirm.json |

历史 R2、R3 的修正脚本与原探索脚本分别保留。重算旧模式与校准请使用 exp01_revision 下的 r2_multiclass.py 和 r3_calibration.py（位于 scripts）。EXP-02 的两类结局也需区分：到 40 题曾经短暂越过阈值，与在 40 题末仍判阳，分别回答不同问题。
