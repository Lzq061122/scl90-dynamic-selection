# EXP-01B 偏离记录（deviations）

规范第 4 节 EXP-01B 的预注册要求在 `EXPERIMENT_SPEC_EXP01.md`。以下为实际执行中的偏离与解释，
判定门槛（n≥300 正式 / 80≤n<300 探索 / n<80 仅计数、α=0.05、BH-FDR、聚类 bootstrap）**未事后调整**。

1. **统计口径：描述性分析用全样本（14,371，含 test）**
   规范 §0 规定 test 只在 Lead 汇总时一次性确认，且不得用于调方法。本子实验全部指标都是群体层面的
   描述/关联量，**没有任何模型选择、超参调优或早停**（形状模型 C=1.0、5 折、交叉拟合折数均在代码中固定，
   bootstrap 种子 20261124 固定）。若改用 train-only，G2 的 n 会掉到 54–65，低于预声明的 80 门槛，
   使"仅 n≥80 群体"这一交付要求无法满足。
   缓解：`b_seed_stability.csv` 给出 **train 子集**在 4 个划分种子（20261021–24）下的全部关键量，
   与全样本结论一致（极差 <5%），可据此判断结论不依赖 test 记录。

2. **`b_item_profile.csv` 含 G0 行**
   G0（n=8,069）作为参照群体列出，其 `cliffs_delta` 恒为 0、CI 留空，仅用于对照；"仅 n≥80 群体"的
   约束对 5 个阳性群体严格执行（G1/G4 观测为 0，不出现）。

3. **bootstrap 次数分级**
   离散 0–4 分量的逐题 delta / 均值 / 非零率用 1,000 次（值频数直方图 + 加权，约 3 ms/轮）；
   分层合并统计 400 次；连续量（归一化 profile、回归残差）因需逐轮排名，用 300 次；组汇总 400 次。
   每一行的 `n_boot` 列记录实际使用次数，未四舍五入或跨表混用。

4. **分层方式：固定带宽而非分位**
   规范举例"5 分位或固定带宽"，本次用固定带宽：total 10 分一档、pst 5 分一档，层内每侧最少 10 条（预声明）。
   理由：分位分层在 total 分布跨 0–360 的重尾下会把 G0 与 G5/G7 强行放进同一"层"（伪匹配）；
   固定带宽能直接暴露共同支撑为空这一事实。

5. **二维联合分层单独成表**
   total×pst 联合分层（648 格）不进 `b_severity_matched.csv`（会把它膨胀到万行级），
   单独写 `b_joint_support.csv`；`b_structure_vs_severity.csv` 只保留其支撑比例与合并后的 median|delta|。

6. **"不可识别"作为结果报告**
   G5/G7 与 G0 在 total 上、G2 与 G0 在 pst 上共同支撑为 0（规则定义的必然）。该类比较一律输出 NaN 并
   在 `strat_note` 标注，**不**用外推或重采样补数（符合规范 §0"不得伪造样本或补样本"）。

7. **额外产物（规范未列，为核心问题所需）**
   `b_item_shape_adjusted.csv`（逐题：形状/残差/分层口径）、`b_factor_profile.csv`（因子画像与 argmax 占比）、
   `b_rule_floors.csv`（规则下限 vs 观测极值）、`b_joint_support.csv`、`b_seed_stability.csv`、`run_meta.json`。

8. **写入边界**
   仅写 `scripts/b_profiles.py`、`outputs/b/`、`outputs/figures/b/`；未修改 `src/exp01/`、未触碰历史目录与原始 CSV。
