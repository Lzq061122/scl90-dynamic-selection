# EXP-01-R4 deviations：偏离与取舍登记

> 规范依据：`RESEARCH_SPEC_ROUND2.md` §0.4 证据标准、§0.5 结论与证据范围一致、§0.6 命名规范、R4 一节。
> 凡与规范字面不完全一致的地方，逐条登记原因与影响。

---

## D1 交付目录名：`renamed_artifacts/` 而非规范里的 `r4_renamed_artifacts/`

- **规范原文**（R4 交付）：`exp01_revision/outputs/r4/` 下 `r4_claim_audit.csv`、`r4_renamed_artifacts/`、`SUMMARY.md`、`deviations.md`。
- **实际**：`exp01_revision/outputs/r4/renamed_artifacts/`（按派单原文的 `renamed_artifacts/`）。
- **原因**：目录已在 `outputs/r4/` 之下，再加 `r4_` 前缀是重复前缀；派单与本轮执行口径一致取短名。
- **影响**：仅路径名。若 Lead 汇总时按规范字面 grep，请以派单名 `renamed_artifacts/` 为准（必要时可在汇总报告里做一次符号链接/重命名，内容不受影响）。

## D2 `oracle_*` 字段名保留（只改展示层措辞）

- **规范要求**：Oracle 一律改称「候选池内事后选择上界」。
- **实际**：报告/汇报/SUMMARY/图注/脚本注释里的**展示文本**全部改称；但数据层标识符
  `oracle_gain`、`auc_oracle`、`oracle_gain_mean`、`k_oracle_by_value`（`d_sequential_gain.csv`、
  `d_sequential_summary.json`、`d_run_summary.json`、`lead/index.json`）**保持不变**。
- **原因**：这些列/键被 `d_l4_redundancy.py`（`r['oracle_gain']`）、`d_check.py`（校验列清单）、
  `lead/index.json`（产物索引）直接读取；改字段名会打断未在 R4 范围内的下游脚本与索引，
  属于超范围改动，且会让"复现性 83/85 bit 一致"的证据失效。
- **影响**：字段名仍叫 `oracle`，但任何**人读文本**处都已标注为"候选池内事后选择上界"。
  若 Lead 要求彻底一致，需在统一重跑阶段一并改字段名与下游读取（一次性成本：`d_dependence` 259.8s + 索引重建）。

## D3 `fixed_high_value` 的 "oracle 式" 改为「事后最优式」，未套用「候选池内事后选择上界」

- **原因**：两者语义不同。`fixed_high_value` 的上界性来自"用 train 全样本单题 AUC 排序"（部署时拿不到），
  与"在有限候选池内用验证集挑第二题"不是同一件事；若统一改成"候选池内事后选择上界"，
  会把一个正确的措辞改错（违反 §0.5 的同型纪律）。
- **实际**：`oracle 式高价值题序` → `事后最优式（用全 train 估计的）高价值题序`；
  `固定题序为 oracle 式上界` → `固定题序（高价值/static_greedy）为 train-only 事后最优式上界`。
- **影响**：文档里不再出现无限定的裸 `oracle` 词；`e/SUMMARY.md` 与 `e_probe.py` 生成的文案已同步。

## D4 未就地重写原版产物，但也未"重新生成"产物

- **规范**：原版产物一律保留，修正版写新目录。
- **实际**：`outputs/e/`、`outputs/d/` 的原版 CSV/JSON **未被覆盖**；改动写在 `renamed_artifacts/` 副本中，
  由 `exp01_revision/scripts/r4_rename_artifacts.py` 从原版读入、逐行/逐键替换标签后写出（可重跑）。
- **例外**：`outputs/e/SUMMARY.md`、`outputs/d/SUMMARY.md`、`outputs/d/deviations.md` 属文档，按派单要求就地改；
  `outputs/e/SUMMARY.md` 另在 `renamed_artifacts/e_SUMMARY.md` 留了一份对照副本。
- **影响**：副本经 `Compare-Object` 逐行核对，差异仅出现在标签/文本行；数值列逐位一致。

## D5 未重跑 `e_probe.py` / `d_dependence.py`，图未重绘

- **实际**：脚本已改名（重新运行会产出 `static_greedy`），但本轮没有执行重跑；15 张图仍是旧标签版本。
- **原因**：`e_probe.py` ≈184s、`d_dependence.py` ≈259.8s，且重跑会覆盖原版产物、破坏原版 bit 级复现记录；
  R4 的任务是命名与结论限定，不要求重建实验（规范 R4 第 6 条）。
- **影响**：`outputs/figures/e/e_budget_curve.png` 的图例、`outputs/figures/d/d_conditional_value_shift.png`
  的图例与标题**仍是旧文本**（`greedy 序`、`oracle 上界均值`）。需要统一重跑时这两张图必须一起重出。
  在重跑前，报告正文引用图时应以正文表为准。

## D6 `outputs/x/`（独立复核快照）与 `p3c.orders.greedy_order` 未改

- `outputs/x/AUDIT_PART1.md` L175 与 `outputs/x/audit_checks_part1.csv` 仍写 "`greedy_order`/greedy 题序"，
  `AUDIT_PART2.md` L181 写 "其他题序（greedy/hgb）"。
- **原因**：`outputs/x/` 是"复现性 83/85 产物 bit 级一致"的历史证据快照，改写会破坏该证据；
  且 `scripts/x_audit_part1.py` 里同一字符串是其产物文本的一部分，改脚本而不重跑会造成脚本与产物不一致。
- **影响**：历史快照保留旧词。若后续统一重跑复核，请用 `static_greedy` 并同时保留旧快照存档。
- `p3c.orders.greedy_order` 位于 `phase3_positive_heterogeneity/src/p3c`（冻结实现的外部 API），
  按 §0.3 写入边界不可修改；`e_probe.py` 里以 `from p3c.orders import greedy_order` 复用，属正常调用。

## D7 报告 §6 第 5/8 条与 C1⇒C3 段落：`handed_to_lead`，R4 未改

- **C1⇒C3**（报告摘要相关句、汇报 §3.1、汇报 §10 预答）：属 R1，Lead 执行。工作区里这些行的改动全部来自 Lead
  （已在分支上并存），`r4_claim_audit.csv` 以 `handed_to_lead` 登记、替换文本留空，避免把 Lead 的修改记在 R4 名下。
- **报告 §6 第 5 条（模式 top-1 口径）与第 8 条（校准口径）**：Lead 指示由 R2/R3 结论统一替换，R4 跳过。
- **影响**：本目录不宣称对上述两处做过任何修改。

## D8 汇报 §3.3「定制题库…这条路线被证伪」：复核后不改（`reviewed_no_change`）

- 该句属 EXP-01C 的群体定制结论（R4 只负责序贯），但问题同型：把"未观察到群体特异专家题"升格为
  "不存在空间、路线被证伪"。建议由 R5 或 Lead 统一处理，或按 §0.5 改成
  "在本数据、本预声明门槛下未确认群体特异专家题"。
- **原因**：不属于 R4 的 greedy 命名与序贯结论两块，按"只处理任务范围内表述"的边界行事。
- **影响**：该句仍在原处，已在清单中标记，便于 Lead 汇总时接手。

## D9 并发编辑（与 Lead 的 R1 同期）

- `EXP-01_汇报.md` 与 `EXP-01_数据内在规律研究报告.md` 在本轮执行期间被 Lead 同时修改（R1：C1⇒C3 段）。
- **处置**：全程使用逐字替换（不用整文件覆盖），并在每次写入前重新读取；收尾前已复核 Lead 的
  "经验蕴含而非逻辑必然""见证答卷""分布结果而非规则禁止"等改动仍在位，未被覆盖。
- **影响**：两份文件的 `line` 列是**原版（git HEAD）行号**，与当前工作区的实际行号会因 Lead 的增删而平移。

## D10 没做但值得做（留给统一重跑/EXP-02）

1. 改字段名 `oracle_*` → `pool_posthoc_*` 或 `pool_oracle_*`，并同步下游读取（见 D2）。
2. 重跑 `e_probe.py`、`d_dependence.py` 重出 3 张图，替换旧图例/标题（见 D5）。
3. 把 `outputs/x/` 复核快照与新命名做一次对照（见 D6）。
4. `EXPERIMENT_SPEC_EXP01.md` 的补记只在文档层；若要求"预注册文本零改动"，可把补记移到
   `outputs/d/deviations.md` 并在 spec 里只留一行指向。
