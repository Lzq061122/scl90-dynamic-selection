# EXP-01-R4 SUMMARY：`static_greedy` 重命名与序贯选题结论范围限定

> 对应 `RESEARCH_SPEC_ROUND2.md` 第 0 部分（0.5 结论与证据范围一致、0.6 命名规范）与 R4 一节。
> 执行人：`r-seq`。产物目录：`exp01_revision/outputs/r4/`。
> 原版产物（`exp01_intrinsic/outputs/**`）除文档外**未被就地重写**；列值/键名改动写在 `renamed_artifacts/` 副本里。

---

## 1. 一句话结论

EXP-01 报告与汇报里两件事被一并修正：

1. **命名**：`e_probe.py` 的 `ORDERS` 中旧标签 `greedy` 实为 `p3c.orders.greedy_order` 在**训练阶段一次性生成的固定题序**，
   不是 per-subject 动态选题。全库改名为 **`static_greedy`**，旧值→新值映射保留。
2. **范围**：所有"序贯换题无收益/无空间"的主张一律限定为——
   **在 2 题预算、固定第一题为 S46、候选池为 top-20 AUC ∪ top-10 MI 伙伴、优化目标为总体 AUC 的设定下，
   按第一题答案换第二题相对固定第二题无净增益**。
   删除了「数学上无空间」「普遍无收益」「2–10 题均无效」「已证伪序贯选题」等超范围表述；
   `d_l3_sequential` 的 oracle 参照线一律改称**候选池内事后选择上界**。

---

## 2. 标准限定句（全库统一，引用时请照抄）

> 在 2 题预算、固定第一题为 S46、候选池为 top-20 AUC ∪ top-10 MI 伙伴、优化目标为总体 AUC 的设定下，
> 按第一题答案换第二题相对固定第二题无净增益（候选池内事后选择上界 +0.0032；3 题及以上预算未检验）。

对应**不得**再出现的四种写法及替换：

| 禁止写法 | 替换为 |
|---|---|
| 数学上无空间 / 数学上没有发挥空间 | 在已检验的 2 题设定下未观察到净增益（经验结论，非规则层结论） |
| 普遍无收益 / 小预算段无收益 | 仅 2 题预算、固定第一题 S46、候选池 top-20 AUC ∪ top-10 MI 伙伴、目标总体 AUC 下无净增益 |
| 2–10 题均无效 | 2 题已检验为无净增益；3 题及以上预算尚未检验 |
| 已证伪序贯选题 | 已否定的是本层这个窄设定下的"按第一题答案换第二题"，不是序贯选题整体 |

---

## 3. 旧值 → 新值映射（保留说明）

| 位置 | 旧 | 新 | 说明 |
|---|---|---|---|
| `scripts/e_probe.py` `ORDERS` | `greedy` | `static_greedy` | 题序由 `p3c.orders.greedy_order` 生成，训练阶段固定；仅改标签 |
| `outputs/e/e_overall_performance.csv` 列 `order` | `greedy` | `static_greedy` | 12 行标签替换，数值逐位不变（副本） |
| `outputs/e/e_group_performance.csv` 列 `order` | `greedy` | `static_greedy` | 72 行标签替换，数值逐位不变（副本） |
| `outputs/e/e_order_definition.json` | 键 `"greedy"` | 键 `"static_greedy"` | 另加 `_rename_map` 说明（副本） |
| `outputs/e/e_leakage_checks.json` detail | `greedy 序 40 题唯一` | `static_greedy 序 40 题唯一` | 自检说明文本（副本） |
| `outputs/e/_run_log.txt` | `greedy 固定题序完成` | `static_greedy 固定题序完成` | 运行日志文本（副本） |
| 报告/汇报/README/EXPERIMENT_SPEC/e·d SUMMARY | `greedy 序` / `Greedy 题序` | `static_greedy` | 文档就地改（任务要求） |
| **未改**：`p3c.orders.greedy_order` | — | — | 冻结实现的外部 API（`phase3_positive_heterogeneity/src/p3c`），改名会打断冻结复现 |

**oracle 措辞**（R4 第 4 条）：

| 位置 | 旧 | 新 |
|---|---|---|
| `d_l3_sequential` 的 val 自挑参照线（报告表头、d/SUMMARY 表头与正文、汇报表格、图注、脚本注释） | `oracle 上界` / `oracle 均值` | **`候选池内事后选择上界`** |
| `fixed_high_value` 的"train 全样本单题 AUC 排序"上界（语义不同，**不能**叫候选池内事后选择上界） | `oracle 式高价值题序` | `事后最优式（用全 train 估计的）高价值题序` |
| JSON/CSV 字段名 `oracle_gain` / `auc_oracle` / `oracle_gain_mean` / `k_oracle_by_value` | 保留 | 保留（改字段名会打断 `d_l4_redundancy.py`、`d_check.py`、`lead/index.json` 等下游读取；仅在展示层改名） |

---

## 4. 逐处清单

- 完整清单：**`r4_claim_audit.csv`**（83 行，16 个文件；列 `file,line,original_text,replacement_text,category`）。
- 类别分布：

| category | 行数 | 含义 |
|---|---:|---|
| `greedy_naming` | 17 | 旧标签 `greedy` → `static_greedy`（代码常量/列值/文档/图例） |
| `seq_scope_limit` | 17 | 超范围序贯结论 → 2 题设定限定句 |
| `seq_scope_limit+oracle_naming` | 12 | 同一处同时含范围与 oracle 措辞问题 |
| `oracle_naming` | 11 | `oracle 上界` → `候选池内事后选择上界` |
| `oracle_naming_adjacent` | 2 | `oracle 式高价值题序` → `事后最优式…`（`fixed_high_value` 语义） |
| `greedy_naming+oracle_naming_adjacent` | 2 | 同上两类叠加 |
| `handed_to_lead` | 15 | **R4 未改**：C1⇒C3 段（R1，Lead 执行）+ 报告 §6 第 5/8 条（R2/R3 口径，Lead 替换） |
| `artifact_copy_label` | 6 | `renamed_artifacts/` 副本内的标签/文本替换 |
| `reviewed_no_change` | 1 | 复核后判定不属 R4 范围（见 §7） |

- 校验：清单里 61 条 `replacement_text` **逐条在目标文件中命中**（0 miss），见 §8 验证记录。

---

## 5. 主要改写位置（要点摘录）

| 文件 | 位置 | 改了什么 |
|---|---|---|
| `EXP-01_数据内在规律研究报告.md` | 摘要第 4 条、§3.4 层 3 标题/表头/结论段、§3.4 层间关系、§3.5 表内"Greedy 题序"、§4.4 标题与正文、§6 第 4 条、§8 第 7 条、§9.2、附录 C | 范围限定 + 命名 + oracle 措辞 + 图注口径 |
| `EXP-01_汇报.md` | §0 核心判断、§3.4 证据表与结论、§4 第 5 条、§7.1 第 3 条、§7.2 第 4/5 条、§10 预答、附录数字表 | 同上 |
| `README.md` | 一句话结论 | 改为标准限定句 |
| `EXPERIMENT_SPEC_EXP01.md` | §4E 题序 ③、§4D 层 3 | 命名说明 + 口径补记（候选池/第一题/目标/oracle 措辞），**不改变任何预声明门槛** |
| `outputs/d/SUMMARY.md` | §1 表 L3 行、§4 表头与结论段、§6 第 3 条、§7 否定结论、§9 替代解释 | 范围限定 + oracle 措辞 |
| `outputs/e/SUMMARY.md` | 口径行、§1 表两行、题序说明、§5 局限 | `static_greedy` 命名 + `oracle 式` → `事后最优式` |
| `outputs/d/deviations.md` | §7 L3 参照线 | oracle → 候选池内事后选择上界 |
| `scripts/e_probe.py` | `ORDERS`、日志、`e_order_definition.json` 键、两处 `elif order ==`、自检文案、图例、SUMMARY 文案 | `static_greedy` + 命名映射注释 |
| `scripts/d_l3_sequential.py` | 模块 docstring、参照线注释、图例、图标题 | 写明"只检验一个很窄的设定"；图标题加"第一题固定 S{j1+1}" |
| `scripts/d_l4_redundancy.py` | 代表案例 `note` | oracle → 候选池内事后选择上界 |

**a/b/c 三个 SUMMARY**：全库扫描无 `greedy` 与序贯收益类表述，**0 处改动**（`r4_claim_audit.csv` 中无对应行）。

---

## 6. 产物

```
exp01_revision/outputs/r4/
  r4_claim_audit.csv                 # 83 行逐处清单
  renamed_artifacts/                 # 列值/键名/文本改动副本（原版不动）
    e_overall_performance.csv        # order 列 greedy → static_greedy（12 行）
    e_group_performance.csv          # order 列 greedy → static_greedy（72 行）
    e_order_definition.json          # 键改名 + _rename_map
    e_leakage_checks.json            # 自检 detail 文本
    _run_log.txt                     # 运行日志文本（UTF-16 原样保留）
    d_representative_cases.csv       # note：oracle 上界 → 候选池内事后选择上界
    e_SUMMARY.md                     # 文档副本（原版已就地改名）
  SUMMARY.md                         # 本文件
  deviations.md                      # 偏离与取舍登记
exp01_revision/scripts/
  r4_rename_artifacts.py             # 生成 renamed_artifacts/（可重跑）
  r4_build_claim_audit.py            # 生成 r4_claim_audit.csv（从 git HEAD 与工作区做行级对齐）
```

---

## 7. 明确没做的事（边界）

1. **C1⇒C3 一段完全没动**（报告 §2 相关句、汇报 §3.1 L98–108、汇报 §10 预答 L457）：属 R1，Lead 执行。
   工作区里这些行的改动全部来自 Lead；`r4_claim_audit.csv` 里以 `handed_to_lead` 登记并留空替换文本。
2. **报告 §6 第 5 条（"少量题目不足以识别模式"，top-1 0.335→0.401）与第 8 条（"概率校准很差"，斜率 0.04–0.19）**
   属 R2/R3 口径问题，按 Lead 指示 `handed_to_lead` 跳过。
3. **汇报 §3.3「不存在"为某类人定制题库"的空间。这条路线被证伪」**（`reviewed_no_change`）：
   这是 EXP-01C 的群体定制结论，不属 R4 的序贯范围，故未改；建议由 R5 或 Lead 统一处理
   （问题同型：把"未观察到差异"升格为"不存在空间/被证伪"）。
4. **`outputs/x/`（独立复核快照）与 `p3c.orders.greedy_order` 未改**：前者是 bit 级复现证据的历史记录，
   后者是冻结实现的外部 API。见 `deviations.md`。
5. **没有重跑 `e_probe.py` / `d_dependence.py`，也没有重绘 15 张图**：
   改名后重新运行会产出 `static_greedy` 标签与更新后的图例/图标题，但重跑代价约 260s+184s，
   本轮按"原版产物不动 + 副本"的方式交付。**图必须重跑后才能体现新标签**（`e_budget_curve.png` 图例、
   `d_conditional_value_shift.png` 图例与标题）。

---

## 8. 验证记录

| 检查 | 结果 |
|---|---|
| `python -m py_compile e_probe.py d_l3_sequential.py d_l4_redundancy.py` | 通过（exit 0） |
| 清单 61 条 `replacement_text` 是否在目标文件中命中 | 61/61 命中，0 miss |
| 副本与原版逐行 `Compare-Object` | 差异仅出现在标签/文本行（CSV 数值列逐位一致；`e_order_definition.json` 仅键名与 `_rename_map`） |
| 全库残留扫描（`greedy`/`oracle`/`2–10`/`数学上无空间`） | 仅剩：命名映射说明、`p3c.orders.greedy_order` API、JSON 字段名 `oracle_*`、历史快照 `outputs/x/` |
| `git diff --stat` 范围 | 只涉及本任务指定的 10 个 `exp01_intrinsic` 文件 + 新增 `exp01_revision/**`；未触碰 `analysis_ready.csv`、`phase2_*`、`phase3_*`、根 `outputs/` |

---

## 9. 对下游的影响

- **EXP-02D（真实序贯实验）**：不要再引用"序贯选题无空间"。本轮只否定了 2 题 / 固定第一题 / 有限候选池 /
  总体 AUC 这一个点；表格请引用 `d_sequential_gain.csv` 的四个种子值与候选池内事后选择上界 +0.0032。
- **EXP-02 任何引用 `greedy` 的脚本**：改用 `static_greedy`（`e_probe.py` 已改，旧产物副本见 `renamed_artifacts/`）。
- **对外汇报**：凡是"没有空间/无收益"的句子，后面必须挂 §2 的标准限定句。
