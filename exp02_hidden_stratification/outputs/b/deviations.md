# EXP-02B deviations — 偏离记录

> 规范：`RESEARCH_SPEC_ROUND2.md` §2.8　｜　出表规范：`OUTPUT_CONVENTIONS.md` v1
> 依赖的 `exp02.evaluate`：**v1.1.1**（`p_value_recommended` / `gate_recall` / `info_scope`）。

---

## D-B1 固定题量格子复用 02A 轨迹；判定阈值在 02B 改为「跨步长统一」

- **复用**：`fixed_high_value / static_greedy / dynamic_greedy` 的固定题量格子直接用
  `a_00_run.py` 的 `k_max=40` 缓存（同一批受测者、同一起始状态、同一分类器、同一种子）。
  依据是前缀等价自检（`outputs/a/a_prefix_check.json`：题号/分数/概率逐位相等）。
- **不同**：02A 对每个 K 单独在 calib 上定阈值；02B 因为早停后**每人的题量不同**，
  必须用一个**跨步长统一**的阈值（calib 上把 k=1..40 的校准概率池化后取"满足特异度 0.90"的阈值）。
  因此同一策略同一 K 上，02A 与 02B 的召回可能差 0.1–1pt（例如 `static_greedy` K=20：
  02A 0.947 / 02B 0.927）。
- **影响**：**02A 与 02B 的表不能交叉引用绝对数字**；02B 内部的 8 格彼此可比（同一阈值口径），
  这是它设计上要的。任何"02B 的早停 vs 02A 的固定题量"的比较都是错的口径。

## D-B2 停止规则的族与参数是预声明的（但只试了一个族）

规则：`stop ⇔ min(p_cal, 1−p_cal) < τ 且 已答 ≥ K_MIN`，`K_MIN = 5`，
`τ ∈ {0.10, 0.15, 0.25}`，**主分析 τ=0.15**（在选择之前写定：取中间值，不用最优值）。
只测了"风险阈值型"这一个停止族，**没有**测"边际信息增益 < ε 即停""固定题数即停"
等其他族。
**影响**：SUMMARY §7 的"停止规则是主因"只在**这一族**内成立；换族可能改变权重分配。
这是**方法边界**，不是"停止不重要"。

## D-B3 反事实视界 = 40 题（不是 90 题）

"继续作答后能否挽回"只在 **40 题**内判断（`BUDGET_MAX`），没有续到 90 题。
**原因**：(1) 本轮所有预算上限是 40；(2) 90 题会让 `dynamic_greedy` 的选题开销再翻一倍以上
（单次 40 题为 35–39 s）而不改变结论方向。
**影响**：`recovered_rate` 是"40 题内可挽回"的下界；`static_greedy` 有 18.1% 的被提前判阴阳性
一直问到 40 题仍未过阈值，这部分在更长视界下的行为**未知**，SUMMARY 已注明。

反事实的实现方式（重要）：**不是重跑**。早停只切记录、不切环境——`run_batch` 里被停止的受测者
在后台继续被**同一策略**提问，概率轨迹逐题记录到 40 题。因此"继续"是读同一条轨迹上
`stop_step` 之后的步：同一起始状态、同一策略、同一分类器、逐题相同。
脚本另外核对了 `_traces/` 里已落盘的 `p_cal_trace` 与重算前缀逐位相等。

## D-B4 `historical_rl` 两格 = not_comparable（不填数）

依据 `outputs/x/historical_rl_status.json`（工作树无该代码 / README 明写不训练 RL-DQN /
唯一训练是 3 题二值合成任务 / 奖励口径不可映射 / 其 q 与经验条件分布不符）。
D1/D2 两格只写 `status=not_comparable` + 原因，**没有任何数字**，也不进任何图。

## D-B5 "只换分类器"只做在固定题序策略上（`dynamic_greedy` 不做）

`dynamic_greedy` 的**选题本身依赖探针**（`probe.greedy_choice`）。若把分类器换成 HGB，
选题也会跟着变——那就同时换了两个组件，不满足"只换一个"。
因此分类器对照只在 `fixed_high_value` 与 `static_greedy` 上做（这两者的题序与分类器无关）。
HGB 用 `p3c.models.fit_model("hgb", ...)` 的冻结超参（`PR_MODEL_PARAMS`，NaN 原生处理），
与主探针吃同一份 `observe(state)['scores']`。

## D-B6 逐人轨迹与隐私

- `outputs/_traces/b_<cell>/per_person.jsonl`：选题顺序、各题分数、**校准概率轨迹**、
  **风险轨迹**、停止时刻、停止原因、最终判断、真实标签/群体/翻转档、是否漏报/误报。
- `outputs/_traces/b_<cell>/trajectory.jsonl`：t4 定义的 `Trajectory` 标准格式（同源）。
- `outputs/_traces/b_counterfactual/per_person.jsonl`：55,818 条反事实逐人记录
  （停止步、p_stop、是否挽回、首次挽回步、追加题数、触发翻转的题号、是否反转、40 题时的判断、
  完整答卷的 C1/C2/C3 触发情况）。
- **全部不入库**（`outputs/_traces/` 已在 `.gitignore`），`outputs/b/*.csv` 无
  `record_id` / `pattern_hash` / `uid` / `row` / 90 题原答（`ab_common.write_csv` 与
  `check_table` 双重拦截）。

## D-B7 组件归因是「受控替换的边际效应」，不是方差分解

`b_component_attribution.csv` 的每一行都是"只改一个组件、其他两个固定、同人配对"的对比，
可以回答"哪一环是瓶颈"，**不能**回答"漏报里 X% 来自停止、Y% 来自选题"。
SUMMARY §7 的措辞严格按此限制写（"主要一环""等效"），没有给百分比归因。
另外**明确禁止**的做法也遵守了：没有用"固定题量 − 早停"的简单差值做因果归因——
每一行都标了 `controlled_for`（固定了哪两个组件）与 `delta_items`（题量差）。

## D-B8 互斥两组用簇水平随机化；配对用 McNemar

02B 的绝大多数对比是**同人配对**（同一受试者在固定题量 / 早停两种条件下各有一个判定），
用 McNemar 精确检验给 `p_value_recommended`，并给聚类 bootstrap 的差 CI。
百分位 bootstrap 的 p 只作 `p_boot_descriptive`，**不单独下结论**（r-seq C9e）。

## D-B9 τ 的敏感度全部报出，没有只报主 τ

`b_grid_results.csv` 与 `b_counterfactual_recovery.csv` 都含 τ=0.10/0.15/0.25 三档。
主表（SUMMARY §2）用 τ=0.15（预声明），但 τ=0.25 的"停得更早、可挽回更多"的结果
（§6）同样写出——因为它是"早停的漏报是信息不足"这一机制的关键证据，藏起来会误导。

## D-B10 图 6 属"补充图"

规范 §2.12 的第 1–5 图分别对应 02A 的图 1–3 与 02B 的图 4–5。
本子实验按要求出 3 张，第三张（`b_fig6_stop_and_recovery.png`）是**补充图**
（停止点分布 + 挽回累积曲线），不对应 §2.12 的编号 6（那张属 02C 的复核策略效率）。
已在 SUMMARY §11 与 `outputs/x/fig_manifests/b.json` 中标注。
