# EXP-01 第一批复核报告：数据口径与共享模块审计

- 复核者：verifier（独立复核，不生产新结论）
- 范围：t6 — 数据口径、共享模块 `src/exp01/{config,data,stats,viz}.py`、历史一致性、泄漏预检清单
- 判定时间：2026-11-24
- 复现脚本：`scripts/x_audit_part1.py`（只读数据与历史产物，只写 `outputs/x/`）
- 机器可读结果：`outputs/x/audit_checks_part1.csv`（56 行，含 check_id / expectation / measured / verdict / severity / evidence / note）、`outputs/x/part1_detail.json`

## 0. 结论摘要（三分）

| 判定 | 条数 | 含义 |
|---|---|---|
| 可采信 | 31 | 冻结数据口径、分组计数、划分、统计工具核心算法均逐条对上，可作为后续分析基线 |
| 需修正 | 8（major 4 / minor 4） | 不改变本轮数据与冻结口径，但**会误导使用方式**；其中 1 条是实质性标签定义冲突（见 §4.1） |
| blocker | **0** | 没有任何"继续做就会得到错误结果"的口径问题 |
| 清单项 | 17 | X01–X17 泄漏预检清单，交第二批逐条核对各组脚本 |

一句话：**数据口径与冻结划分可以采信（0 blocker）；共享模块可以继续用，但下面四条必须先按 §3.4–§3.6 修正用法**——`dist_to_boundary` 的符号与文档相反、`bh_fdr` 遇 NaN 整体失效、`rank_agreement` 并列时退化为题号序、`dominant_factor` 必须配并列计数。另有一条实质性标签定义冲突需要上报 Lead（§4.1，只影响"边界裕度/易漏"这条线，不改变 R0 与分组计数）。

## 1. 复现命令

```powershell
cd "E:\lzq的文件\大学\03_竞赛与项目\心理组\scl90-dynamic-selection\exp01_intrinsic"
$env:PYTHONPATH="src"; $env:PYTHONIOENCODING="utf-8"
python scripts/x_audit_part1.py                      # 退出码 0 表示无 blocker
```

- 实测：Python 3.14.7 / numpy 2.5.2 / pandas 3.0.6 / scipy 1.18.1 / sklearn 1.9.1，退出码 0。
- **确定性已核**：删除两份输出后重跑，`audit_checks_part1.csv` 与 `part1_detail.json` 的 SHA256 逐位相同（csv `67604E9D…78FD`）。时间戳未写入输出。
- **共享自检可复现**：在干净进程重跑 `scripts/run_00_sanity.py`，11 项自检全 OK，且覆盖写的 `outputs/x/sanity_report.json` 与 Lead 原文件 **SHA256 逐位相同**（内容无差异）——说明共享模块的自检输出本身可复现，不只是"通过"。
- `scripts/x_audit_part1.py` 不 import matplotlib，不需要字体环境；`run_00_sanity.py` 另需中文字体（实测 Microsoft YaHei）。

## 2. 数据口径复核（独立重算 vs 冻结记录）

**独立性的实现方式**：本脚本用自己写的一份 `independent_labels()` / `independent_group_split()` / `independent_margins()`（dict + 逐组列表实现，不复用 p3c 代码）得到答案，再与共享模块和历史产物对拍。共享模块对标签/划分是**转发同一实现**（`exp01.data` → `p3c.data`），它自检通过不能作为口径正确的证据，独立性由本脚本提供（检查 S08）。

### 2.1 数据指纹与规模

| 检查 | 实测 | 判定 |
|---|---|---|
| SHA256 | `0889d014…a1f0c` 与冻结记录一致 | 可采信 |
| 规模 | 14,371 行 × 122 列；`S1..S90` 全 `int64`，无缺失 | 可采信 |
| 取值 | min=0, max=4（无越界、无 NaN） | 可采信 |

### 2.2 标签与互斥分组（逐条对账，全部一致）

| 项 | 独立重算 | 冻结记录 | 一致 |
|---|---|---|---|
| G0 | 8069 | 8069 | ✓ |
| G1 | **0** | 0 | ✓ |
| G2 | 84 | 84 | ✓ |
| G3 | 2839 | 2839 | ✓ |
| G4 | **0** | 0 | ✓ |
| G5 | 409 | 409 | ✓ |
| G6 | 471 | 471 | ✓ |
| G7 | 2499 | 2499 | ✓ |
| R0 阳性 | 6302（43.8522%） | 6302（43.85%） | ✓ |
| C1 / C2 / C3 单项 | 2908 / 3054 / 6218 | 2908 / 3054 / 6218 | ✓ |

- `group_distribution.csv` 的 8 行计数**与**其声明位模式 `(c1,c2,c3)` 逐组对上（G1=(1,0,0)、G4=(1,1,0) 等）；
- `components_overlap.csv` 的 8 种组合计数逐条一致；
- 共享模块 `get_dataset()` 的 `y / c1 / c2 / c3 / group_code / group_name / total / pst / pattern_hash` **逐条 0 差异**，`factor_means / max_factor_mean` 的 `max|diff| < 1e-12`；
- `exp01.config.GROUP_BITS` 与实测位模式（含 G1/G4 两个空组）一致；阈值在 exp01 / p3c / scl90ml 三处均为 `(70, 43, 1.0)`；`FACTOR_ITEMS` / `MAIN_FACTORS` 四处逐字一致。

### 2.3 划分（逐条 split 数组比对，不是只比计数）

| 检查 | 实测 | 判定 |
|---|---|---|
| 独立重实现 vs `data.get_dataset().split` | 不一致 **0 / 14,371** 条 | 可采信 |
| `split_manifest.json` | 10060/2156/2155；阳性 4412/945/945；阳性率 0.4385685885 / 0.4383116883 / 0.4385150812 全部一致 | 可采信 |
| 测试集规模 | 2155（与 spec §0 的"2,155 条"一致） | 可采信 |
| `group_by_split.csv` | 8 组 × (total/train/val/test) 逐个一致 | 可采信 |
| 模式跨集合 | 0 个模式跨 train/val/test | 可采信 |
| 全零答卷 | 726 份，**全部在 train**，val/test 各 0，且全部阴性 | 可采信 |
| 种子 20261022–24 | 均 10060/2156/2155、test 阳性 945、跨集合模式 0 | 可采信（仅内部一致性） |

> 附注：另 3 个种子没有历史冻结产物，只能做内部一致性核对，**不能外部对账**；这一点已写进该行的 note，第二批做"稳定性"时不要把它当成"已验证"。

### 2.4 边界裕度（margins）

`compute_margins` 的 5 列与独立重算逐列一致（M01 可采信），但定义与历史实现有 3 处差异，见 §4.1 / §4.2。

## 3. 共享模块审计（逐条，附行号）

### 3.1 标签是否被重定义

| 检查 | 结论 | 级别 |
|---|---|---|
| 阈值 `(70, 43, 1.0)` | **数值逐字一致**（exp01 / p3c / scl90ml 三处） | — |
| `FACTOR_ITEMS` / `MAIN_FACTORS` | 由 `p3c.config` re-export，一致 | — |
| `exp01/config.py:49-80` | 阈值、`MAIN_FACTORS`、`GROUP_BITS` 被**重新硬编码**而非 import：文件头声称"标签口径不重定义"**字面上不成立**（S04） | minor |
| 实际映射路径 | `data.py:153` 用 `GROUP_NAMES[int(g)]` 直接消化 p3c 的 group code，**没有二次编码**，不存在 G 编号错位风险 | 可采信 |

结论：**没有发生实质性标签重定义**；风险是"以后单侧改动会静默分叉"，建议改为 `from p3c.config import …` 后断言相等（不是本轮阻断项）。

### 3.2 划分是否与 `p3c.frozen_split` 一致

逐条比对通过（0/14,371），且与两份历史冻结算术产物（`split_manifest.json`、`group_by_split.csv`）三方吻合。`SPLIT_FRACTIONS = (0.70, 0.15, 0.15)` 与 p3c 注释里"不能用 `1-0.7-0.15`"的浮点警告一致，未被改回。**可采信。**

### 3.3 bootstrap 是否按 `pattern_hash` 聚类

- `stats.cluster_bootstrap_indices`（`stats.py:23-33`）：`np.unique(..., return_inverse=True)` 建簇 → 按簇有放回抽样 → 拼接成员。结构测试（T06）20 轮全部满足"簇成员整块出现、出现次数为簇大小的整数倍"→ **可采信**。
- 反例举证（T07）：在 500/30/10 三簇、均值 0/5/20 的数据上，聚类 CI 宽 20.00 vs iid CI 宽 0.50（**约 40 倍**），说明用 iid bootstrap 汇报群体均值 CI 会把精度吹高一个量级。
- 但 `stats.bootstrap_mean_ci`（`stats.py:172-181`）**不做聚类**，只能用于无重复模式的量；A 组报群体均值 CI 必须走 `cluster_bootstrap_ci`（已列为清单 X05）。

### 3.4 AUC 并列处理

- `stats.auc_score`（`stats.py:75-83`）用 `scipy.stats.rankdata` 平均秩：与 `sklearn.roc_auc_score` 在 200 次"每例只有 0–4 五个取值"的强并列随机试验上 `max|diff| = 1.1e-16` → **并列处理正确（T01）**。
- `stats.cliffs_delta`（`stats.py:65-72`）= `2·U/(n1·n0) − 1`：与暴力定义、与 `2·AUC−1` 三种算法在含并列数据上**完全相等**（T02，差 0.0e+00）→ **可采信**。
- 需要注意的不是 AUC 而是**排序**：`rank_agreement`（`stats.py:140-141`）用 `np.argsort(-a)[:k]`，并列时退化为"题号升序"（T08）。单题只有 0–4 分，多题完全同 AUC 很常见，C 组的 top-10 / Jaccard / coverage 会因此任意但可复现 → **需修正（minor）**：必须在 SUMMARY 报并列题数并声明 tie-break 规则。

### 3.5 边界裕度的定义歧义（**需修正，major**）

`data.py:81-87` 的列注释写 `dist_to_boundary` 是"三条件标准化裕度的**负数最大值**：距最近边界的绝对距离"；`data.py:96-98` 的 docstring 又写"等于 `max(标准化裕度)` 的**相反数**……负数表示已在阳性侧的距离"。**实现没有取负**（`data.py:123`）：`dist = where(sat.any, min_sat, z.max(axis=1))`。

实测（M02）：

- 阳性 6302 条：`>0` 5413 条、`==0` **889 条**、`<0` **0 条**；
- 阴性 8069 条：全部 `<0`（0 条为正）。

即该列实际是一个**带符号的最近边界距离**：正=已越过最近边界，0=正好压在已满足条件的边界上，负=尚未越过。数值本身自洽且可用（阳性取已满足条件的 min z、阴性取全部 z 的 max，是对称且正确的构造），**错的是文档措辞**。风险：EXP-01A 若照文档当"非负距离"给 `a_boundary_margins.csv` 取分位数或画 `a_margin_dist.png`，阳性侧的符号会读反（"越稳"被读成"负数越大"）。必须在 SUMMARY 统一表述，并解释那 **889 条 0 值**（正好压线，如 `total==70` 或 `max_factor=1.0`）——它们本来就是"最不稳的阳性"，不能和"距离=0 的中性值"混谈。

### 3.6 多重比较与条件互信息

- `bh_fdr`（`stats.py:150-159`）与参考实现一致（T03，`max|diff| = 0`）。**但**：只要 p 值里有一个 NaN，`np.minimum.accumulate` 从序列尾部开始传播，输出**全部变 NaN**（T04 实测：301 个 p 含 1 个 NaN → 有限值 0/301）。C/D 的逐题扫描一定会遇到 NaN（某群体 AUC 未定义、组内单类、空层）→ **需修正（major）**：调用方先过滤非有限 p 值再调 `bh_fdr`，并在 SUMMARY 报过滤条数（清单 X08）。
- `conditional_mi`（`stats.py:102-115`）跳过 `<5` 条的条件层且**不重归一权重**，返回的是 I 的下界近似（T09）→ 需修正（minor）：D 组的控制变量要选层数少、每层样本足的（按因子/群体分层，而不是按题目取值分层），否则会系统性低估条件依赖。
- `wilson_ci` 边界正确（T05：`(0,100)=[0, 0.0370]`，点估计始终落在区间内）。
- `dominant_factor`（`data.py:233-235`）用 `argmax` 取唯一触发因子，多因子并列 ≥1 时只报第一个（按 `MAIN_FACTORS` 顺序）→ **需修正（major）**：spec §4 EXP-01A 明确要求 `a_c3_factor_trigger.csv` **同时**给并列计数，不能把 argmax 当作唯一触发因子。

### 3.7 其他（minor）

- `get_dataset` 的 `outputs/cache/base_seed*.npz` **只写不读**（S07）：每次调用都完整重算。不影响正确性，但缓存文件会被误认为权威中间产物，建议要么真读并校验参数，要么删掉写入。
- `viz.py` 无科学内容；`setup_style()` 返回实际字体名，已进 `sanity_report.json`（实测 `Microsoft YaHei`），符合复现要求。

## 4. 历史一致性核查

### 4.1 实质性标签定义冲突（派单要求上报）

**冲突点**：`phase3_positive_heterogeneity/scripts/run_c1.py:68-88` 的边界裕度实现，把 `m2 >= 0`（即 `pst >= 43`）当作"C2 已满足"，而冻结 R0 是 **`pst > 43`（严格）**。

用数据定量（M03/M04，可复现）：

| 复刻方式 | 与 `sample_margins.csv` 的差异 |
|---|---|
| 按 phase3 原样（`sd` 用 `ddof=1`、`sat` 用 `pst>=43`） | `margin_c1` `max|diff| = 4.4e-16`；`min_satisfied_margin`、`n_satisfied` **完全一致** |
| 换成冻结 R0 严格口径（`pst>43`） | `n_satisfied` 分歧 **115 条**；`min_satisfied_margin` 数值分歧 **94 条**（`max|diff| = 1.215`）；NaN 模式分歧 **8 条** |

- `pst == 43` 的记录共 **115** 条，其中按 R0 判为阴性的 **8** 条 → 若误用 `pst>=43` 作标签，阳性数从 6302 变 **6310**。这与 `data_audit.md:77` 记录的"放宽 C2 为 `PST>=43` → 6,310"**完全吻合**，说明历史文档的边界敏感度描述是准确的，冻结 R0 也没被改。
- 但历史 `threshold_margin_analysis.csv` 的 `[0,0.1)` 等边界层里，因此混入了 8 条按 R0 判阴性的记录（它们被算进 `n_S1_positive`/`min_satisfied_margin` 分层）。结论"越接近边界越易漏"在 `pst==43` 这一小段（115 条中的 8 条）上不成立。
- **本轮的处理**：`exp01/data.py` 用 `m2 > 0`，与冻结 R0 一致，属**正确修正方向**；但两轮的 margin 列**不可混用**：
  1. `exp01` 的 `m1_total/m2_pst/m3_factor` 是**原始分**，phase3 的 `margin_c*` 是**标准化值**；
  2. 标准化尺度 `sd` 的 `ddof` 从 1 改为 0（尺度差 `sqrt(n/(n-1)) ≈ 1.0000348`）；
  3. 满足条件判定从 `m2>=0` 收紧为 `m2>0`。

→ 已写入清单 X15。**这是本批唯一需要上报给 Lead 的实质性标签定义冲突**，且它只影响"边界裕度/易漏分析"这条线，不改变 R0 标签本身与分组计数。

### 4.2 历史文档三个说法逐条核实

| 说法 | 出处 | 实测 | 判定 |
|---|---|---|---|
| "仅 C1 = 0 人" | `data_audit.md:76` | G1 = 0；且**规则可达**：构造见证卷（16 道 4 分题 + S19/S44 各 3 分）→ `total=70, pst=18, max_factor=0.923` → `(c1,c2,c3)=(1,0,0)` = G1 | 可采信 |
| G4 观测为 0、规则可达 | `C0_HETEROGENEITY_REPORT.md:54` | G4 = 0；见证卷（每因子留一题不填满，各 1 分）→ `total=74, pst=74, max_factor=0.923` → G4 | 可采信 |
| "726 份全零答卷" | `data_audit.md:49`、`README.md:100` | `total==0` 共 **726** 份（5.05%），全部阴性，全部落在 train（val/test 各 0）——分组划分的必然结果 | 可采信 |
| "测试集已被历史使用，不构成外部验证" | `C0_HETEROGENEITY_REPORT.md:6`、`EXPERIMENT_SPEC_EXP01.md:17-19` | **可核实**：`phase3_positive_heterogeneity/outputs/subgroup_metrics.csv`（seed=20261021, `fixed_short_l1`）的 `N` 恰等于测试集分组计数 G0=1210 / G2=15 / G3=425 / G5=61 / G6=75 / G7=369 | 可采信 |

附带确认：`G2` 全体 n=84（`80≤n<300`）→ 只能做描述与区间估计、必须标"探索"；`G2` 测试集 n=15 → 不得做任何方向性宣称（与 C0 报告 §line 130 一致）。已写入清单 X16。

## 5. 泄漏预检清单（交给第二批逐条核对各组脚本）

文件：`outputs/x/audit_checks_part1.csv` 中 `category=泄漏清单` 的 X01–X17 行。摘要：

| ID | 约束 | 依据 |
|---|---|---|
| X01 | `y/c1/c2/c3/group/total/pst/factor_means/max_factor_mean/margins` 只能作标签或评估量，不得进入特征矩阵 | spec §3.6 |
| X02 | 所有拟合量 train-only：scaler、分位数、单题 AUC 排序、`greedy_order`、EIG 先验、校准器；val 只用于选阈值/操作点 | spec §4C/§4E |
| X03 | 不得用 val/test 选超参、阈值、题序、"最佳题量"；test 只在 Lead 汇总时一次性读 | spec §0 |
| X04 | 划分必须来自 `data.get_dataset(seed)` / `p3c.data.frozen_split`；记录级随机划分只能作泄漏对照并标注 | spec §0 |
| X05 | 所有 CI 必须按 `pattern_hash` 聚类；iid bootstrap 只能作反例 | spec §3.2 + 本表 T07（40 倍差） |
| X06 | `compute_margins` 用**全样本**（含 test）sd 做尺度：描述性可用，当特征/阈值即全样本标准化泄漏 | `data.py:108-111` |
| X07 | `pattern_hash` / `pattern_group_size` 是全体派生量，不得作特征 | `p3c.data.load_dataset:154-155` |
| X08 | `bh_fdr` 遇 NaN 整体失效：先过滤再调用，并报过滤条数 | 本表 T04 |
| X09 | top-K/排序在并列下必须报并列题数与 tie-break 规则 | 本表 T08 |
| X10 | 4 个划分种子的稳定性检验必须每次在对应 train 上重新拟合 | spec §3.3 |
| X11 | E 组掩码：未答=NaN、已答 0 分=0.0、输入只含已答题、打乱未答题后预测逐位不变 | spec §4E |
| X12 | group 标签由规则确定性生成，不得用模型概率反推 group 做分层（循环论证） | spec §3 |
| X13 | 多层扫描须预注册主检验 + 族内 FDR，并保留阴性结果 | spec §3.4/§3.7 |
| X14 | "看起来很好"的结果必须同时给最可能替代解释与排除尝试 | spec §5 |
| X15 | 不得把 exp01 的 `m1/m2/m3`（原始分）与 phase3 的 `margin_c*`（标准化值）直接比较 | 本表 M03 |
| X16 | 群体级分析必须报 n 与 300/80 门槛结论；n<80 仅报计数 | spec §3.5 |
| X17 | 规则直接定义的差异（C3 组必有某因子均分≥1）不得当统计发现 | spec §3.6 |

## 6. 需要 Lead／各分析组采取的动作

| # | 动作 | 谁 | 依据 |
|---|---|---|---|
| 1 | A 组：`dist_to_boundary` 必须按"带符号距离"使用，并在 SUMMARY 解释 0 值的 889 条阳性 | A | M02 |
| 2 | A 组：`a_c3_factor_trigger.csv` 必须同时输出"多因子并列 ≥1"的计数 | A | S06 |
| 3 | C/D 组：逐题扫描先过滤非有限 p 值再 `bh_fdr`；top-10 并列时报并列题数 | C/D | T04/T08 |
| 4 | D 组：条件 MI 的控制变量按因子/群体分层，保证每层 ≥5 条 | D | T09 |
| 5 | 全体：任何 CI 用 `cluster_bootstrap_ci`，不得用 `bootstrap_mean_ci` 报群体均值 | 全体 | T07 |
| 6 | 全体：跨轮引用 margin 只引标准化列，且注明 ddof(1→0) 与 `pst>43` 两处口径变化 | 全体 | M03 |
| 7 | Lead：报告里如需引用 phase3 的"边界易漏"结论，须加脚注说明 115/8 条的 `pst==43` 边界冲突 | Lead | M03/M04 |

## 7. 本批未覆盖（诚实边界）

- 只做了 `config/data/stats/viz` 四个共享模块 + 冻结产物的对账；**各组分析脚本尚未产出**（`outputs/a..e` 均为空），因此 §5 的清单是"待核对"而非"已核对"。
- 没有做 sklearn 模型拟合的数值对拍（属第二批 E 组复现性范围）。
- 没有审计 `phase2_*` 的历史 `traj_cache`（本轮不使用）。
- `p3c` 与 `scl90ml` 的 `frozen_split` 是否逐条一致，本轮只核了 `p3c` 版与我的独立重实现一致 + 历史计数一致；`scl90ml` 版仅做了源码级算法比对（同构：shuffle→按组大小稳定排序→缺口最大者优先）。
