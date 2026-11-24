# EXP-02 五子实验独立复核 · SUMMARY

- 对象：02A/02B/02C/02D/02E + 环境 + 隐私。规范 `RESEARCH_SPEC_ROUND2.md` §0/§2.7–2.12。
- 方式：概率轨迹用缓存原始逐人数组重算；阈值/Platt/MH/BH-FDR/整簇置换**全部自己实现**；不复述他人结论。
- 交付：`outputs/x/AUDIT_PART2.md`、`audit_checks.csv`(30)、`audit_reconcile.csv`(113)、`audit_replay.csv`(7)、`audit_leakage.csv`(15)。

## 判定

**30 项检查 = PASS 23 / FAIL 4 / PARTIAL 2 / UNVERIFIED 1。** 4 个 FAIL 中只有 1 个 medium。

| 项 | 判定 | 关键证据 |
|---|---|---|
| 环境 | **通过** | 50 人 × 12 步 step 返回值与真实作答 **max\|Δ\|=0.0**；5 个负控全过（注入 total 无影响、伪造已答会改变预测） |
| 轨迹对齐 | **通过** | 50 人 0 例外；**从轨迹重算**的 recall/spec/G3/mean_items/median/share 与 CSV 全部 ≤1.8e-15 |
| 02A | **通过** | 阈值只在 calib（我重算 8 个阈值**逐位相同**）；9 格召回 ≤1e-6；**控制严重度确实不可识别**（severity 4 层 0 共存、flip×sev 14 层 0 共存），产物一律 NaN |
| 02B | **通过** | 反事实 `added_items` **50/50 = 后缀**（重跑会得前缀）；44/83 挽回、56/1123 新误报逐位复现；68 行组件归因**全单组件** |
| 02C | **通过** | 池 1416（阳 232/阴 1184，非事后筛漏报）；16 臂起点 **max\|Δp0\|=0**；独立 BH 复算 q（差 2e-16）**4/8 存活**；零挽回 NaN；协议 mtime 早于结果 |
| 02D | **通过** | 按 02D 的严格规则（superior 需 CI 下界>δ=2pp）复算 163 行 **162/163 一致** |
| 02E | **通过** | mtime 链 declared 20:29 → frozen 20:44 → val 表 20:44:57；`used_val=False`；**sha256 我独立重算与记录值相同**；40/40 配置逐位对上 |
| 隐私 | 基本通过 | 198 入库文件 0 命中禁用列 / 0 命中真实 `pattern_hash`；逐人 527 文件 0.32 GB 全在忽略路径；**但缺 `outputs/**/_detail/` 规则** |

## 必须处理（按严重度）

| id | 严重度 | 问题 | 修法 |
|---|---|---|---|
| **P-02** | **medium** | `exp02/.gitignore` **缺 `outputs/**/_detail/`**（exp01_revision 有）。后果已发生：我自己的两份底稿（`x2_02b_counterfactual_check.csv` 的 `row` 列、`x2_env_trace_summary.json` 的逐人 idx）被 20:51 的 `7bfecf8` 提交 | ① 补 ignore 规则；② 提交我**已清理**（删掉逐人索引）的版本 |
| E-03 | low | `BatchResult.n_asked` 与 docstring 不符（早停行 40 vs stop_step=5，**2035/2156 行**）；轨迹字段 `n_asked_total` 同病 | 改 docstring / 让 n_asked = stop_step / 轨迹字段改名 planned_steps。聚合未被污染（b_01 用 stop_step） |
| T-03 | low | 同一子实验两套行号约定：b 轨迹 `row`=数据集行号，b_counterfactual `row`=val 内位置 | cf 字段改名 `val_pos` |
| E2-03 | low | `e/SUMMARY` 把"本探针 ROC 上限 0.9450/0.8815"写成"97/98/99% **结构性**不可达" | 改"在本分类器与本候选池下不可达" |
| A-05 | low | `a_severity_controlled` 的 p 恒为 1/501（置换分辨率下限）；且 **K=5 的重叠人群 MH 差 +0.054（与 K=20 的 −0.017 反号）** | 写"p≤0.002"；点明"控制后差异消失"只对 K≥20 |
| D-02 | low | 69 行 `inconclusive` 里 **29 行 CI 排除 0**（例 +2.22pp [+0.94,+3.60]） | 正文别把 inconclusive 简写成"无差异"；d/SUMMARY 当前写法是对的 |
| P-04 | UNVERIFIED | 图表 manifest 的源表 header 我未独立复现（键结构不匹配，解析到 0 条） | 需要 env 给键名，或我按 manifest 原文重扫 |

## RQ1–RQ4

| RQ | 判定 |
|---|---|
| RQ1 隐性缺陷 | **证据支持**（G3 0.911 vs G7 1.000；控 flip_bin 后重叠人群 −1.65pp 不显著 ⇒ 缺陷在"贴边"而非"模式"） |
| RQ2 早停放大漏报 | **证据支持（有条件）**（44/83 可挽回、代价 56/1123 新误报；更严"同题量"口径下只剩 static_greedy 的 G3） |
| RQ3 定向复核 | **取决于对照臂**（vs random 支持=有序>乱序；vs fixed_review 不显著；`selective` 与 `severity_gated_review` 逐位相等 ⇒ 风险建模无独立增量） |
| RQ4 动态选题 | **证据不支持（本设定）**（02A −10.4pt；02D −8.89pp[−10.88,−6.92]；多步无 CI 下界 >δ 的格） |

## 给队长的收尾动作

1. **给 `exp02/.gitignore` 补 `outputs/**/_detail/`**，并提交我清理后的两份底稿（P-02）。
2. 报告正文按上表 6 条改措辞（E2-03 / A-05 / D-02 三条会直接影响结论强度）。
3. `e_frontier` 里未出现的 84 个 frozen curve_cells，建议在 `e_workpoints` 的 infeasible 标记里显式对照一次（我抽查的 40 个方向一致）。
