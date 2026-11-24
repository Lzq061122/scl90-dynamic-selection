# EXP-01-R：研究结论修正

对 `exp01_intrinsic/` 已发表结论的**实质修正**。Designer 审阅指出 7 项影响研究方向判断的问题，
本目录存放修正代码、重算产物与修正记录。

> **原版产物（`exp01_intrinsic/`）全部保留、未删除、未就地覆盖。**
> 修正版一律写入本目录，便于逐项对照。
> 权威记录见仓库根 `EXP-01_研究结论修正报告.md`。

---

## 1. 目录

```
exp01_revision/
  src/exp01_revision/
    flip_distance.py            R6：总体判定翻转距离（精确 MILP + 阴性闭式）
  scripts/
    r1_fix_implication.py       R1：C1⇒C3 表述统一（幂等 + 残留检查）
    r2_multiclass.py            R2：模式识别口径重算
    r_metrics_lib.py            R2/R3 共用指标层
    r4_build_claim_audit.py     R4：逐处表述清单
    r4_rename_artifacts.py      R4：static_greedy 重命名（副本，不改原版）
    r5_common.py                R5/R7 共用
    r5_pair_reanalysis.py       R5：题目互补性再分析
    r5_mi_explanations.py       R5：组内 MI 下降的替代解释
    r6_flip_distance.py         R6：全量计算 + 验证
  outputs/
    r1/  r2/  r3/  r4/  r5/  r6/  r7/     各子项产物
    r6/_detail/                            逐条明细（**不入库**）
    figures/r6/                            图
```

## 2. 各项状态

| 编号 | 问题 | 状态 | 关键产物 |
|---|---|---|---|
| **R1** | C1⇒C3 被写成数学必然而非经验蕴含 | ✅ 完成 | `outputs/r1/SUMMARY.md` |
| **R2** | 模式识别准确率分母含阴性 | ✅ 重算完成（校准部分并入 R3） | `outputs/r2/r2_multiclass_metrics.csv`、`r2_per_class.csv`、`r2_confusion.csv`、`r2_baselines.csv` |
| **R3** | OLS 斜率被当作 logistic 校准斜率 | 🔄 进行中 | `outputs/r3/` |
| **R4** | 2 题策略结果被推广为"序贯无空间" | ✅ 完成 | `outputs/r4/r4_claim_audit.csv`（83 行/16 文件）、`renamed_artifacts/` |
| **R5** | 用分布极值比较否定题目互补性 | 🔄 进行中 | `outputs/r5/` |
| **R6** | "最小已满足裕度"不能代表整体翻转距离 | ✅ 完成 | `outputs/r6/R6_修正记录.md`、`r6_flip_distance_agg.csv`、`r6_validation.json` |
| **R7** | 关键实验口径未审查 | 🔄 进行中 | `outputs/r7/` |

## 3. 三个改变方向判断的修正（速览）

1. **R2**：阳性内部模式识别准确率 **K=5 为 76.5%、90 题为 91.5%**（原报告 33.5% / 40.1% 是分母含阴性造成的）。
   但高准确率主要由 G3+G7（占阳性 84.7%）撑起；G5/G6/G2 在低预算下召回近乎 0。
2. **R4**：只否定「2 题预算 + 固定 S46 + 窄候选池 + 单步 + 目标总体 AUC」这一具体设定，
   **不否定序贯选题整体**。3 题以上预算、换第一题、更宽候选池本轮未检验。
3. **R6**：`flip_distance` 显示 **G3 中位仅 3 分（低于阴性的 5 分）**，G7 中位 39 分。
   "G3 最难"的机制解释被改写：先贴边界，再谈模式难度。且**任何阴性距离阳性最多 6 分**。

## 4. 复现

```powershell
cd <repo>\scl90-dynamic-selection
$env:PYTHONPATH = "exp01_intrinsic\src;exp01_revision\src"
$env:PYTHONIOENCODING = "utf-8"
$env:SCL90_ANALYSIS_READY = "<analysis_ready.csv 绝对路径>"   # 可选，默认指向本机路径

python exp01_revision\scripts\r1_fix_implication.py     # R1（幂等，可重复跑）
python exp01_revision\scripts\r2_multiclass.py          # R2
python exp01_revision\scripts\r4_build_claim_audit.py   # R4
python exp01_revision\scripts\r4_rename_artifacts.py    # R4
python exp01_revision\scripts\r5_pair_reanalysis.py     # R5
python exp01_revision\scripts\r6_flip_distance.py       # R6（全量约 34 秒）
```

数据指纹在 `exp01_intrinsic/src/exp01/config.py` 中校验（SHA256 不匹配即中止）。
`flip_distance` 的 `_detail/` 与 `private/` 已被 `.gitignore` 排除，**不入库**。

## 5. 依赖

- `exp01_intrinsic/src/exp01`（共享模块，只读）
- `exp01_intrinsic/../phase3_positive_heterogeneity/src/p3c`（冻结口径与划分，只读）
- `scipy ≥ 1.9`（`scipy.optimize.milp`，R6 需要）
