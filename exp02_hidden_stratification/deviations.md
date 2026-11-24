# deviations — t4（EXP-02 序贯环境与共享模块）

> 只记录**与 `RESEARCH_SPEC_ROUND2.md` 或派单原文有出入**的地方及影响。
> 不影响科学结论的实现细节不在此列。

## D1｜env.py 骨架由我全部实现（spec 2.3 写的是"Lead 已交付骨架"）

- **规范原文**：「`env.py`（**Lead 已交付骨架，`env` 成员完善**）」。
- **实际情况**：开工时 `exp02_hidden_stratification/` 整个目录不存在（`Test-Path` 为 False），
  没有可"完善"的骨架。
- **处理**：按 spec 2.2/2.3/2.4 的接口描述从零实现全部 7 个模块。
  接口签名严格按规范：`reset(ids) -> State`、`step(state, items) -> (scores, state)`、
  `observe(state) -> dict`，`State` 字段 `idx / answered / scores`（未答 NaN）。
- **影响**：其他成员的 import 路径以本目录 README 为准；无遗留的双份实现。

## D2｜`hard_near_boundary` 改用 `flip_distance`（初版误用 `min_satisfied_margin`）

- **初版**：`hard_near_boundary = hard_positive 且 min_satisfied_margin 位于阳性最低 25%`（n=1550）。
  这与 `data.py` 模块文档「分档用 `flip_distance`，不要用 `min_satisfied_margin` / `dist_to_boundary`」
  自相矛盾，且与 R6 的修正方向相反。
- **修正**：`hard_near_boundary = hard_positive 且 flip_distance ≤ 该子群 25% 分位`（n=1839，阈值 4.0 分）。
- **影响**：EXP-02A 的"困难子群"口径变化（1,550 → 1,839 人）。
  若下游已按旧口径起算，请重跑；`margin_*` 列仍保留，但只作描述性变量。
- **未影响的**：`hard_positive`（primary 层）定义未变（n=6,218），仍只用冻结分组。

## D3｜`hard_near_boundary` 实际占比 29.6% 而非 25%

- **原因**：`flip_distance` 取整数，25% 分位阈值落在 4.0，阈值处大量并列值被一并纳入。
- **处理**：不做随机掐断（那会引入不可复现的抽样噪声），如实报告 29.6% 并给出阈值与区间。
- **影响**：该层是"≤4 分即可翻转"的**并集**，比名义 25% 宽；解释时按"flip_distance ≤ 4"读，
  不要按"最低四分之一"读。

## D4｜`run_batch` 的早停语义：停止后仍在后台被提问

- **规范**：2.3 要求 `Trajectory` 含停止时刻与最终判断；2.8 要求对"被提前判阴的真实阳性"做强制继续测评的反事实回放。
- **实现**：批量锁步推进时，一旦 `stop_fn` 判定停止，就固定 `stop_step` 与 `stop_reason`，
  记录与指标只取 `[:stop_step]`；但该受测者**继续被 step**（回放无成本）。
  这样逐人选择仍是逐人的，同时避免为"已停止的行"写一套逐行分支。
- **风险与边界**：消费方**必须**用 `res.stop_step`（或 `res.record(i)`）切片，
  直接用 `res.items[:, -1]` 会读到停止之后的无效位。`record()` 已按此约定实现。
- **影响**：无指标污染（`pred` 只在 `stop_step` 处取概率）；但误用数组会得到错值，已在 README 与 docstring 标注。

## D5｜`worst_group_recall` 的样本量门槛按**阳性数**判定

- **规范** 0.4 只写「`n≥300` 可做推断」，未说明 n 是记录数还是阳性数。
- **处理**：召回率的分母是阳性，故按 `positives >= MIN_N_INFER` 取 min；未达标的组不参与"最差"。
  返回 `n_groups_used` 与 `note`，若没有组达标则返回 NaN + 说明（不静默报 0）。
- **影响**：在完整 `val`（2,156 人）下，G5（阳性约 61）、G6（约 71）会因不足 300 被排除，
  "最差主要亚组"实际在 G3/G7 之间取；报告需同时给逐组表，不能只报 worst。

## D6｜泄漏审计在小批次跳过"完全分离"检查

- **原因**：6 行 × 540 列 one-hot 会天然出现"某列恰好把 y 分干净"的巧合（期望 ≈8 个），
  那不是泄漏证据，会让自检假阳性。
- **处理**：`detect_feature_leak` 仅在 `n>=50` 且两类各 `>=5` 时做"整列等于标签/完全分离"检查；
  聚合量（total/pst/max_factor_mean）检查与掩码一致性检查**不设门槛**。
  自检的负控统一用 400 人批次，保证负控仍然真的会触发。
- **影响**：检查更严格（不会因为巧合报警），而不是更宽松；负控实测均触发。

## D7｜`calib` 子分区的比例与种子由我确定

- **规范** 2.6 只要求"超参/阈值在 calib 分区确定"，未给比例。
- **处理**：`CALIB_FRACTION_OF_TRAIN = 0.30`、`CALIB_SEED = 20261022`（`SPLIT_SEED+1`），
  按 `pattern_hash` 整组切分，实测 `fit=7042 / calib=3018`，两者 pattern_hash 交集为 0。
- **影响**：下游所有阈值选择都在 `calib` 上做；若某子实验需要更大 calib，
  请显式改 `config` 并在此登记，不得事后按结果调比例。

## D8｜`static_greedy` 只生成前 40 题

- **规范** 2.5 要求 `p3c.orders.greedy_order` 在训练集一次性生成固定题序（未指定长度）。
- **处理**：`k_max = config.BUDGET_MAX = 40`（本轮最大预算），其余题按原始顺序补齐成 90 题排列，
  以保证 `next_item` 在任意预算下都可用。生成代价 22.3 s，结果缓存在
  `outputs/cache/static_greedy_seed20261021_k40.json`（含 `history_balanced_accuracy` 与 `no_val_test_used=True`）。
- **影响**：若某子实验需要 >40 题的静态贪心题序，必须显式 `k_max>40` 重新生成（会变慢），
  第 41 题之后不再是贪心选择，不得当作贪心题序解读。

---

# 第二轮：r-seq 合成数据独立校验（42 项：34 PASS / 5 FAIL / 3 NOTE）后的修订

> 校验报告：`outputs/x_stat/validation_checks.csv` + `validation_summary.json`
> （r-seq 用已知真值的合成 DGP 独立复算，不由我提供对照值）。
> 修订后 `run_00_sanity.py` 由 66 项增至 **78 项**，全部通过。
> **行为变化逐条见下，数值口径变化见每条"下游影响"。**

## D9｜`worst_group_recall` 的门槛不再静默失效（r-seq C3c，FAIL/medium）

- **问题**：旧实现 `sub[sub['positives'] >= min_n] if 'positives' in sub.columns else sub`
  —— 传入的 df 没有 `positives` 列时**整段门槛被跳过**，把阳性 n=20 的小组当成"最差亚组"。
  "最差主要亚组召回"是 02A/02E 的主指标，门槛失效会让结论偏向小样本组。
- **修订**：缺列且 `min_n is not None` → 抛 `KeyError`（提示需显式 `min_n=None`）。
  跳过门槛时返回 `gate_applied=False`、`gate_metric="none"`，并在 `note` 写明"未施加样本量门槛"。
  另外新增 `groups_used` 列（参与了 min 的组名），便于对账。
- **下游影响**：任何传自定义汇总表（只有 `N`/`recall`）的旧调用会**报错**而不是静默给错值；
  请改传 `group_metrics()` 的输出（含 `positives`）。

## D10｜聚类 bootstrap / 配对检验一律校验长度（r-seq C10b，FAIL/medium）

- **问题**：传短 cluster 数组时，`point`（点估计）用全部记录、bootstrap 只用前一部分记录的
  cluster 结构，`n_clusters` 也只反映后者，且**不抛异常**。
- **修订**：新增 `evaluate.check_lengths(**arrays)`；`cluster_bootstrap_metric`、
  `cluster_bootstrap_paired`、`mcnemar_exact`、`binary_metrics`、`group_metrics`、
  `threshold_for_specificity`、`metrics_at_specificity`、`matched_specificity_compare`、
  `effective_n` 全部入口断言长度一致，不等即 `ValueError`（报出各数组长度）。
- **下游影响**：切片/过滤后忘记同步 `clusters` 的调用会立刻失败——这是期望行为。

## D11｜`threshold_for_specificity` 的 `feasible` 与真实特异度一致（r-seq C4d，FAIL/low）

- **问题**：旧版在"没有阈值能满足约束"时返回 `nextafter(max)`、`spec=1.0`、`feasible=False`。
  该点其实是**唯一可行解（全判阴）**，下游按 `feasible` 过滤会把它丢掉。
- **修订**：候选阈值集合里加入"全判阴"上限点，使约束在数学上总是可达；返回值中
  `feasible` 恒与 `specificity` 一致（`spec >= target` 即 True），另加
  `degenerate=True`（唯一解是全判阴 → `recall=0` 不可用）。同时返回
  `spec_target / n_positives / n_negatives / note`。
- **下游影响**：`feasible` 的语义变了（原来那个边界点由 False 变 True）。
  **判"不可行"请改看 `degenerate`**：`degenerate=True` 即"约束只能靠全判阴满足"，
  02E 标"不可行"就用它。凡是按 `feasible` 过滤后再比较召回的表，必须重算。

## D12｜门槛标签统一为 `gate_recall` / `gate_records`，并**移除裸 `gate`**（r-seq C9d，FAIL/low）

- **问题**：`binary_metrics` 的 `gate` 按**记录数**、`group_metrics` 按**阳性数**，同名不同义。
- **修订（v1.1）**：`binary_metrics` / `group_metrics` / `effective_n` 都输出
  `gate_recall`（阳性数）与 `gate_records`（记录数）。
- **修订（v1.1.1，同日）**：**裸 `gate` 字段彻底移除**。理由：留一个"谁都不该用"的
  兼容字段就是陷阱——`OUTPUT_CONVENTIONS.md` 明令出表不得出现 `gate`，而
  `group_metrics` / `matched_specificity_compare` 的输出还带着它，规范与实现会自相矛盾。
  移除后误用会 `KeyError`（与 D9 同一哲学：宁可崩，不要静默给错口径）。
- **下游影响**：`binary_metrics(...)["gate"]`、`group_metrics(...)["gate"]` 现在
  `KeyError`；`effective_n` 的 `gate` / `gate_positive` 改名为 `gate_records` / `gate_recall`。
  `group_metrics` 的 `gate` 值本身（按阳性数）未变，只是改名；凡引用过 `["gate"]`
  的表必须改列名（数值不需重算，除非那张表本来就拿 `binary_metrics["gate"]` 当推断依据）。

## D13｜配对 bootstrap 的 p 值改名并并报 McNemar（r-seq C9e，FAIL/low）

- **问题**：`p_two_sided` 是"重抽样分布跨零比例 ×2"，分布不跨零时恰为 0，
  会被误读成"极显著"（实测 CI=[+0.7367,+0.8402] 给出 p=0.000000）。
- **修订**：**删除 `p_two_sided`**；改返回
  `p_boot_descriptive`（描述性，附 `p_value_note` 说明不得单独当 p 报）+
  `p_mcnemar` / `mcnemar_b` / `mcnemar_c` / `p_value_recommended`（同人配对精确检验）。
- **下游影响**：任何读 `p_two_sided` 的脚本会 `KeyError`；请改用 `p_value_recommended`
  （= `p_mcnemar`），并在报告里注明"配对 McNemar 精确检验"。

## D14｜新增 `info_scope`：区分"仅已答 K 题"与"完整 90 题"（r-seq C10a，NOTE/medium）

- **问题**：同一批 y 下"仅已答 K 题"AUC=0.6321、"完整 90 题式分数"AUC=0.8580，
  旧实现返回字段完全相同、无任何告警 —— 与 EXP-01-R2 是同一类错误（后验上限冒充可部署结果）。
- **修订**：`binary_metrics` / `group_metrics` / `metrics_at_specificity` /
  `matched_specificity_compare` 都带 `info_scope`（默认 `"answered_k"`）：
  - 返回 `info_scope`、`usable_for_deployment`、`info_scope_warning`；
  - `"full90"` → `usable_for_deployment=False` + 告警文案；
  - 新增 `split_by_scope(df)` / `require_scope_column(df)`：混 scope 的汇总表直接报错。
- **下游影响**：字段只增不改，旧调用不报错；但**出表时必须带 `info_scope` 列**。
  02C/02D 若用完整答卷做过 oracle/上限对照，必须显式声明 `"full90"` 并单独出表，
  不得与可部署结果同列比较。

## D15｜采纳但未改代码的两条 NOTE（登记理由）

- **C4f（medium，`metrics_at_specificity(threshold=None)` 在 eval 上自选阈值）**：
  已按"发 `UserWarning` + 返回 `threshold_selected_in_sample=True`"处理，**不改成硬性报错**。
  理由：该函数在开发期自检（如 sanity 的合成数据）需要便捷调用；硬报错会让自检也得写临时阈值。
  正式报告必须显式传 calib 阈值（或用 `matched_specificity_compare`），README 与 docstring 已写明。
- **C10c（score 含 NaN）**：原本已由 sklearn 抛 `ValueError`（PASS）。改为在
  `binary_metrics` 内**显式**抛 `ValueError` 并给出可读原因（掩码分数最易产生 NaN），
  行为不变、报文更清楚；不做"自动 nan_to_num"（那会把未答混成 0 分，违反 D6 的同类纪律）。

## D16｜未采纳项：无

本轮 5 个 FAIL 全部修掉，3 个 NOTE 中 C4f/C10a 做了实现层防护、C10c 保持抛错并改善报文；
C1c-iid 与 C6a 属"实现正确但需在报告里注明"的 NOTE：
- **C1c-iid**：记录级 i.i.d. 抽样的覆盖不足是**对照下限**，本模块只提供聚类版本，无需改代码；
  报告里需写明"记录级抽样会把 CI 做窄、覆盖不足"，这一点已写进 `evaluate` 模块 docstring 第 2 条。
- **C6a**：`pr_auc` 实为 average precision（sklearn 口径），已加 `pr_auc_kind="average_precision"`
  并在 docstring 写明"不是梯形 AUPRC"，报告写 AUPRC 时必须注明口径。

## D17｜`evaluate.py` 于 v1.1.1 冻结（含 sha256），02A–02E 全部结果以此为版本锚点

- **背景**：r-seq 校验期间该文件被并发改写 4 次（18090 → 29948 → 30059 → **30172** B），
  每版都要重跑 42/50 项校验。若 02A–02E 产出期间再变，三名下游的 CI、样本量门槛、
  `degenerate` 判定就会建立在**不同版本的指标层**上，互相不可比。
- **冻结记录**（写进 `outputs/x/evaluate_version.json`，供 02 报告引用）：
  - 版本：**v1.1.1**（v1.1 的 5 处 r-seq 修复 + 移除裸 `gate` + bootstrap 结果带 `info_scope`）
  - 文件：`src/exp02/evaluate.py`
  - `sha256 = 12ac43cdc509c6a68ff484a8e635d9da8d543b5c1ed09a10ff7d90f81d3f7da6`
  - 大小：**30,172 B**
  - 冻结时点：2026-11-24T19:40+08:00
  - 该 sha256 与 r-seq 记录的 `12ac43cd…`/30172 B **一致** → r-seq 最终校验的就是这一版。
- **冻结时点的独立复跑**（我本机，固定 `seed_base=20261124`）：
  `python scripts/x_stat_synthetic_validation.py` → **50 项：49 PASS / 0 FAIL / 1 NOTE**
  （C1c-iid 属"记录级抽样是对照下限"，不是缺陷），用时 14.3 s；
  `scripts/run_00_sanity.py` → **80/80**。
- **冻结契约**：02A–02E 的全部产出（CI、门槛、`degenerate` 判定、p 值）均以该 sha256 为准。
  若必须再改，须先通知 **captain + e02ab + e02c + e02de + r-seq**，说明"哪些表必须重算"，
  改完更新 `outputs/x/evaluate_version.json` 的 sha256 与变更点。
- **下游影响**：三人**不需要**因冻结而重跑；冻结只是把"当前版本"钉死。
  需要重跑的仍是 D9–D14 列出的行为变化项（引用过 `p_two_sided`、按 `feasible` 过滤、
  引用过裸 `gate`、向 `worst_group_recall` 传自定义汇总表、出表未带 `info_scope`）。

## D18｜新增两份过程性规范/工具（不属于偏离，登记以便审计）

- `OUTPUT_CONVENTIONS.md`：出表规范（5 条硬规则 + 表骨架 + 自检脚本 + 门槛常量）。
  依据 `evaluate.py` v1.1.1 与 r-seq 校验结论；三名下游出表前必须对照。
- `scripts/x_table_lint.py`：只读 lint，按上述 5 条 + `degenerate` 列检查 `outputs/**/*.csv`；
  `--strict` 时有违规即非零退出。首次运行发现 1 处违规（`c/c_recovery_by_group.csv` 残留裸 `gate` 列），
  已通知 e02c 修（不是我能改的他人产物）。
- `scripts/x_privacy_scan.py`：隐私与入库审查（`--stage pre|final`），输出 `outputs/x/privacy_final.md`。
  检查：会入库 CSV 的 header、会入库 JSON 的逐人数组、`_traces/cache/private` 是否仍被 ignore、
  `outputs/**` 是否混入 `.py`、图表是否有"图→聚合表"manifest 且源表通过 header 检查。
- `scripts/x_fig_manifest.py`：图 → 源聚合表 manifest 的生成/检查（默认写 `outputs/x/fig_manifests/`，
  避免越界写他人 `figures/` 目录；`--inplace` 供图主人自行维护）。

## D19｜"图内容维度"永久标 UNVERIFIED（环境限制，作制度登记）

- **事实**：本环境的模型**无图像输入能力**，调用图像工具直接报错，原文：
  `cannot read "..." as an image: model "deepseek/deepseek-v4.1-flash" does not declare image input;
  switch to an image-capable model to read images`。`scripts/x_privacy_scan.py` 的
  `read_image` 尝试已实测失败，故**像素级内容在本次研究中无法核验**，这不是流程遗漏。
- **处理（制度）**：`privacy_final.md` 单列「审计局限」一节，结论写成两维：
  `逐人字段维度 PASS；图内容维度 UNVERIFIED（环境限制）`。**不得**把两维合成一个纯 PASS。
- **已做的代码级代理检查**（`figure_code_audit()`，可复算）：
  - 三组绘图脚本里 `.scatter(` 调用 **0 次**（只有 bar/line/fill）→ 可判定"无逐人散点图"；
  - `_traces` 只进聚合步骤，未直接进入绘图调用；
  - 9 张图的标题/角标：a/b 用 `suptitle`、c 用 `fig.text`，**均含 `info_scope=answered_k`**（3/3 子实验达标）。
- **仍未验证的三项**（代码判不了）：坐标轴是否暴露单个受测者；分组图 N 标注是否与源表一致；
  代码里写的角标是否真的渲染出来。
- **注**：早期我用单行正则检查"标题是否含 info_scope"，因 f-string 跨行而误得 0 处；
  已改为跨行匹配并复核。凡引用本目录结论的文档请以 `privacy_final.md` 的现版为准。
- **另一条更正**：`a_group_recall.csv` 与 `a_group_curve.csv` 曾字节相同（我据此报给 e02ab），
  e02ab 于 20:16 已按方案 (a) 拆分为 K=20 单预算（144 行）与 K=5..40 曲线（768 行），
  sha256 不同，登记在 `outputs/a/deviations.md` D-A3，并有 `scripts/ab_verify.py` 硬检查防回归。
  若将来退化为同一份内容，汇总按一份计。

## D20｜审计工具自身的缺陷：`git add -An` 计数随索引状态漂移（已修）

- **现象**：e02c 发现 `x_privacy_scan.py` 报"会入库 **5** 文件（CSV 2 / JSON 0）"，与上一轮 109 差两个数量级。
- **根因（工具 bug，不是产物问题）**：脚本原先用 `git add -An` 枚举"会入库的文件"。该命令等价于
  dry-run 暂存，**只列出尚未进入索引的差异**——一旦任何人执行过 `git add`，已暂存文件就不再出现。
  实测同一棵树：`git add -An` 报 **5** 个，而实际会入库 **162** 个。
  这与我在 D9 里立的规矩（"门槛/口径不许静默降级"）是同一类错误，只是发生在我自己的工具上。
- **修复**：改用 `git ls-files --cached --others --exclude-standard -- <exp02>`，
  即 tracked ∪ untracked（尊重 `.gitignore`），口径与索引状态无关；报告首部写明枚举方式。
- **影响**：修复前我发出的"会入库 88 / 96 / 106 / 109 / 115 文件"这些数字**都依赖当时的索引状态**，
  只反映"当时未暂存的文件"，**不是全量**。修复后全量为 **164 文件（CSV 60 / JSON 24）**，
  逐表 header、逐 JSON 逐人数组已按全量重扫，结论仍是 **BLOCK 0 / WARN 0**（覆盖比之前更广，
  所以结论强度是**上升**的，不是下降）。
- **教训（写给后续维护者）**：审计脚本里凡是"枚举待提交文件"的地方，都不要用
  `git add -An` / `git status --porcelain` 的未暂存子集；用 `git ls-files` 的三件套。
  另外：**审计工具本身也要被审计**——这条是下游成员发现的，不是自查出来的。

## D21｜哈希口径必须声明：我误判了一次"文件被改"（BOM/CRLF）

- **我做了什么（含错误）**：终审时我复算 `outputs/e/_calib_config_digest.csv` 的
  `sha256(raw) = 4184a9e0…`，与 `_workpoints_frozen.json` 的 `calib_config_table_sha256
  = d0093902…` 不一致，于是判定"补 `info_scope` 列导致哈希变了、文档过期"，并要 e02de 改文档。
- **实际根因（e02de 反证，我复核确认）**：该 CSV 由 pandas 以 `utf-8-sig` 写出，**带 3 字节 UTF-8 BOM**；
  frozen 里的字段是**去 BOM 后**在内存里算的。三种口径实测：
  ```
  raw        = 4184a9e0…125697      ← 文件原始字节（sha256sum）
  no_bom     = d0093902…3a5943      ← 与 frozen 字段一致
  no_bom_lf  = e97375a9…64e934
  ```
  即 **frozen 的字段一直是对的**；我拿 raw 去比 no_bom，才得出"不一致"。
  同源问题还有 `_workpoints_frozen.sha256`（旧值是 `no_bom_lf = 5179c02e…`，文件 raw 是 `00957945…`）。
- **e02de 的修复**（已核）：sidecar 改为 **raw**（`sha256sum -c` 兼容）；新增
  `outputs/e/_hash_manifest.txt`（13 个证据文件 × `bytes/raw/no_bom/no_bom_lf` 四列，
  并标明 frozen 里那个字段对应 **no_bom** 列）；`e_02_calib_select.py` 记账改为双口径 + `newline=""`。
  我逐项复算，三者完全对上。
- **教训（写进给 Lead 的口径）**：
  1. **任何哈希都必须连口径一起写**：`raw` / `no_bom` / `no_bom_lf` 三者可同时"正确"却互不相等；
     Windows + pandas `utf-8-sig` + `Path.write_text` 会同时引入 BOM 与 CRLF，**必然产生三个不同的指纹**。
  2. **审计方也要先对齐口径再报缺陷**：我这次差点把"口径不同"错报成"文件被改"，
     若 e02de 没反证，e/ 会被要求重跑一次冻结核验——那是纯粹的时间损失。
  3. 与 D20 同类：**都是"同一概念、两种默认口径"的静默分歧**（D20 是 git 索引状态，D21 是文件编码规范化）。
