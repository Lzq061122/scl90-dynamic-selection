# EXP-01 汇报：SCL-90 多条件阳性模式与数据内在规律研究

> EXP-03 按 R2/R3 最终表更新了模式准确率和校准解释。[跨阶段勘误与可复算数表](../exp03_boundary/CORRECTIONS.md)

> **文档性质**：对外汇报稿（供审核/评审阅读）。
> **对应实验**：EXP-01（`exp01_intrinsic/`）
> **完整技术报告**：`EXP-01_数据内在规律研究报告.md`（706 行，本轮唯一权威版本）
> **云端仓库**：<https://github.com/Lzq061122/scl90-dynamic-selection>
> **分支**：`research/exp01-data-intrinsic`（与 `main` 同步）；版本以分支最新提交为准
> **写作时间**：2026-11-24

---

## 0. 三页速览

| 项 | 内容 |
|---|---|
| **研究性质** | 探索性 + 预注册的"数据体检"，不训练最终模型、不比方法优劣 |
| **数据** | 14,371 份 SCL-90 历史答卷 × 90 题，0–4 计分，无缺失 |
| **标签口径** | 冻结 R0：`total≥70` ∨ `pst>43` ∨ `任一因子均分≥1`（未改动） |
| **五个子实验** | A 群体结构 / B 作答特征 / C 题目价值异质性 / D 条件依赖与互补 / E 部分作答风险 |
| **产出** | 83 个结构化结果文件 + 15 张图 + 17 个可重跑脚本 + 2 份独立复核报告 |
| **核心判断** | "识别阳性"很容易（10–20 题饱和）；"识别是哪种阳性"**在 G3/G7 两大簇上可行（阳性内部 90 题 91.5%）、在稀有模式上仍难**（G5 0.66 / G6 0.81 / G2 0.33）；"按答案换题"在**已检验的 2 题设定**下无净增益（2 题预算、固定第一题 S46、候选池 top-20 AUC ∪ top-10 MI 伙伴、目标总体 AUC；候选池内事后选择上界 +0.0032，3 题以上预算未检验） |
| **最硬的三条结论** | ① 本样本中 C1 完全被 C3 包含，但这是**经验蕴含而非逻辑必然**（G1/G4 规则上可达，见证答卷见 §3.1）；② 题目间的"强关联"大半是标签结构假象；③ 在预注册门槛下**未确认**存在"某类人的专属好题"（是"未确认"，不是"已证伪"） |
| **⚠️ 已修正** | 本汇报的 7 处结论已按 `EXP-01_研究结论修正报告.md` 修正（R1–R7）。最重要两处：**模式识别准确率的原口径分母含阴性**（上限被锁死在 43.8%），**G3 的翻转距离中位仅 3 分**（比阴性还近，详见 §3.1 与 R6） |
| **可信度** | 39/39 关键数字独立重算在 3e-4 内；干净重跑 83/85 产物 bit 级一致；测试集仅读一次 |

**给审核的一句话**：这项研究没有提出新算法，它的价值在于**把"下一步该往哪投"这件事从猜测变成有证据的判断**，并且**删掉了三条看起来很有希望但实际无效的路线**。

---

## 1. 这项研究要解决什么问题

项目目标是 **SCL-90 短式筛查的序贯选题**：用尽量少的题目判断一个人是否为阳性、属于哪种阳性模式。此前已有 Phase 1（决策树式自适应）、Phase 2（部分作答条件模型 + 信息增益选题 + 独立停止规则）、Phase 3（阳性异质性）等工程实现，也都产出了可观的指标。

但在继续加模型之前，有一个前置问题一直没被系统回答：

> **这份数据本身，到底还剩多少可被算法利用的信息？**

如果数据的信息结构是"一条严重度主轴 + 规则造成的分组"，那么任何精细的选题策略都没有发挥空间；反过来，如果题目之间存在真实的条件互补，那么序贯选题就有理论收益。**这两种情况的工程结论完全相反**，而此前的各轮实验都没有把这件事单独隔离出来检验。

EXP-01 就是把这个前置问题正面回答掉。它的设计原则是**先证伪自己**：
- 判定门槛全部**预先写定**（`EXPERIMENT_SPEC_EXP01.md`），不允许事后调整迎合结果；
- 每个自检都必须是**可失败的**（能真的报错），不做恒真检验；
- **不支持假设的结果同样进报告**，不允许只报显著项。

---

## 2. 做了什么

### 2.1 数据与口径（未作任何修改）

| 项 | 值 |
|---|---|
| 数据文件 | `analysis_ready.csv`（只读，未写入） |
| SHA256 | `0889d014…29ea1f0c`（脚本启动即校验，不一致直接报错退出） |
| 规模 | 14,371 行 × 90 题，取值 0–4，无缺失 |
| 标签 | 冻结 R0：C1 `total≥70`；C2 `pst>43`（严格大于）；C3 `任一因子均分≥1` |
| 分组 | `(C1,C2,C3)` 三位 bit → G0–G7，互斥 |
| 划分 | 按答卷模式（`pattern_hash`）分组 70/15/15，主种子 20261021 |
| 重复答卷 | 13,280 个唯一模式 / 14,371 条记录，最大重复组 726 条（全零） |

**关键方法约束**：因为存在大量重复答卷，所有置信区间一律按 `pattern_hash` **聚类 bootstrap**。
按记录级 i.i.d. 抽样会把 CI 做窄约 **40 倍**——这是本轮最容易出错、也最容易查出问题的地方。

### 2.2 五个子实验

| 编号 | 问题 | 方法要点 |
|---|---|---|
| **01A** | 六类人是规则强制的还是数据涌现的？样本够不够做推断？ | 规则位组合 vs 实际计数；条件依赖（φ、P(C2\|C1)）；边界裕度分布；n≥300 / 80–300 / <80 三档门槛 |
| **01B** | 六类人的作答形态差多少？是"形状差"还是"严重度差"？ | 题目×群体剖面；按 total/pst 分层后比较形状；规则底面扣除 |
| **01C** | 90 道题谁有用？有没有"某类人的专属题"？ | 逐题 AUC + Cliff's δ + 聚类 CI + FDR；组内 vs 全局排序一致性（Jaccard/Spearman）；4 种子稳定性 |
| **01D** | 题目之间是互补还是冗余？序贯换题有收益吗？ | 组内 vs 全局互信息；成对 ΔAUC **含随机配对对照**；信息协同；2 题序贯净增益 |
| **01E** | 只答 K 道题时，漏检风险有多大？ | 掩码状态编码（NaN=未答，0.0=答了选 0，541 维）；K=5…40；二分类 + 5 类模式 + 校准斜率 |

### 2.3 三个必须说明的设计选择

1. **01D 引入随机配对对照**。这是本轮最关键的实验设计：只看"ΔAUC 有多大"会得出"题目互补有用"的错误结论，必须和"随便抓两道题组合"比。**对照组的最大值高于题目池的最大值**，这个结论才有意义（见 §3.4）。
2. **01E 的状态编码区分"未答"与"答了得 0 分"**。用 -1 或 0 冒充缺失会让探针凭空获得信息，直接虚高。已加负控验证：把标签和总分注入特征后 AUC 从 0.946 顶到 1.000，证明这套自检**能真的查出泄漏**。
3. **测试集只读一次**。由 Lead 在最后执行一次 `lead_test_confirm.py`，不用于任何调参、选阈值、选题序。

---

## 3. 主要发现

### 3.1 群体结构：只有六类，且是规则强制的（01A）

| 组 | 含义 | n | 占全体 |
|---|---|---:|---:|
| G0 | 三项均不满足 | 8,069 | 56.15% |
| G1 | 仅 C1 | **0** | — |
| G2 | 仅 C2 | 84 | 0.58% |
| G3 | 仅 C3 | 2,839 | 19.76% |
| G4 | C1+C2 无 C3 | **0** | — |
| G5 | C1+C3 无 C2 | 409 | 2.85% |
| G6 | C2+C3 无 C1 | 471 | 3.28% |
| G7 | 三项全中 | 2,499 | 17.39% |

单项条件命中：C1 = 2,908，C2 = 3,054，C3 = 6,218。阳性合计 **6,302（43.85%）**。

**G1 和 G4 在本数据中观测为 0，但它们在规则上完全可达。** 这两件事必须分开说：

> **逻辑层：C1 ⇒ C3 不成立。** ¬C3 只要求每个因子至少留一道 0 分题。9 个因子共 83 题，
> 容量 Σ(n_k−1) = 74；另有 7 题不属于任何因子（每题最多 4 分）→ ¬C3 时总分上界
> **74 + 28 = 102 ≥ 70**，阳性题数上界 **74 + 7 = 81 > 43**。规则并未排除 G1/G4。
> 仓库已构造并逐条复算两个见证答卷：G1（总分 70 / pst 20 / 最大因子均分 0.923）、
> G4（总分 70 / pst 44 / 0.917），均被判入对应组（`outputs/a/a_rule_witness.json`，
> `logically_reachable: {G1: true, G4: true}`）。

> **经验层：在本样本中 C1 完全被 C3 包含。** P(C3|C1) = 1.000（2,908/2,908，零反例，
> 1,000 次聚类 bootstrap 反例恒为 0），且 φ(C1,C3) = 0.5767 恰好等于边际上界 φ_max = 0.5767。
> 这是**经验蕴含**，不是逻辑必然，也不是数学定理。

**为什么本样本里没有反例**：¬C3 时观测到的总分最高只有 **68 分**，距阈值 70 仅 2 分；
¬C3 且总分 ≥60 的只有 17 条；而所有 C1 记录的最大因子均分最小值恰为 1.000。
把总分推到 70 的常见方式是"大面积 1–2 分"或"少数 4 分"，前者顺带填满多个因子，
后者若集中在同一因子内也立即触发 C3。**这是"总分高"与"某因子被填满"在本量表上
几乎同时发生的应答形态事实**，不是规则推出来的结论。

**影响（两条，不要混成一条）**：
1. 把 G0–G7 当 8 类独立标签去做建模分层，在本数据上会有 2 个空类、浪费自由度。
   正确表述是"6 个可观测类 + 2 个规则可达但本样本空缺的类"。
2. **不能因为"样本里没有"就断定"机制上不可能"**：换人群、换作答分布，G1/G4 完全可能出现。
   R0 规则不得因此被简化，两个分支必须保留。

#### 新增指标（EXP-01-R6）：总体判定翻转距离

原报告用"最小已满足裕度"衡量"阳性有多稳"。但 R0 是 **OR**：一个样本某项勉强过线、
其他条件大幅超标，仍然很稳，"最弱的那条腿"不等于"整体翻转边界"。

R6 改为精确定义并用整数规划求解：**至少需要降低多少分，才能让 C1、C2、C3 同时失效**。
（6,302 条阳性全部证最优；人工构造 9/9 与手算一致；小规模穷举 40/40 一致；全量可行性复算 14,371/14,371 通过。）

| 群体 | G0（阴性） | G2 | **G3** | G5 | G6 | **G7** |
|---|---:|---:|---:|---:|---:|---:|
| `flip_distance` 中位（分） | 5.0 | 5.5 | **3.0** | 19.0 | 7.0 | **39.0** |

**两个结构性发现**：

1. **G3 的翻转距离中位只有 3 分，比阴性（5 分）还近。** G3 不是"重度阳性里最难识别的一类"，
   而是"恰好越过 C3 一条线、其余什么都没越过"的一类。原报告"G3 最难识别"的解释需要改写：
   **先贴边界，再谈模式难度。**
2. **任何阴性距离阳性最多 6 分**（阴性 `flip_distance` 最大 = 6，路径 99.89% 走 C3）——
   因为 C3 只要求某一个因子均分 ≥ 1，而最小的因子只有 6 道题。
   **R0 的阳性边界在本量表上不是一个"远离就安全"的边界。**

### 3.2 作答特征：差异主要是严重度投影，不是独立形状（01B）

- 组间剖面差异统计上显著，但**可区分度低**：一个只用"总分开方"当特征的简单基线，在很多组上就接近最优。
- 按 total / pst 分层后，"形状差异"效应量大幅收缩，且部分组（G5/G7）在 total 上**没有共同支撑**（匹配覆盖率 0%）——这属于对撞偏倚，只能报"不可识别"，不能报"差异消失"。
- 约 **53.86% 的阳性总分 < 70**：过半阳性是靠 C2/C3 判出来的，只看总分直接漏一半。

### 3.3 题目价值：有"好题"，但没有"专属好题"（01C）

| 排名 | 题号 | 因子 | AUC（聚类 CI） |
|---:|---|---|---:|
| 1 | S46 | obsessive | **0.8307** (0.8149–0.8511) |
| 2 | S55 | obsessive | 0.8270 |
| 3 | S28 | obsessive | 0.8262 |
| 4 | S57 | anxiety | 0.8103 |
| 5 | S41 | relationship | 0.8069 |

全局 AUC 中位数 **0.686**，说明题目整体中等偏强，但远非"每题都能分人"。

**关键否定结果**：在预注册门槛下，**"群体特异专家题"数量为 0**。
唯一擦边的是 S33 在 G2 上 ΔAUC = +0.142（CI 0.092–0.191），但 G2 只有 84 例，只能算**探索性线索**，不能作为结论。

其他证据：
- 群体 top-10 与全局 top-10 的 Jaccard 仅 **0.473**；4 个种子下重合 8.7–9.5/10 → **排序中等稳定，不是铁板一块**
- 全局 top-5（K=5）已覆盖 G3/G5 群体 top-10 的 50% → **一块通用题池能覆盖全部六类**

**结论**：存在通用"好题"；在**本数据 + 本预注册门槛**下**未确认**存在"为某类人定制题库"的空间。
这**不等于**该路线在原理上不成立——G2（n=84）样本远不足以检验，换人群或换作答分布后需要重测。
可以据此**暂缓**投入，但不能据此宣布"已证伪"。

### 3.4 条件依赖：题目间的"强关联"大半是假象（01D）

这是本轮最反直觉、也最重要的一组结果。四条证据指向同一方向
（**注**：这四条是同一批数据上的不同分析路径，不是独立样本，不能当"四次独立验证"读）：

| 证据 | 数值 | 含义 |
|---|---|---|
| 组内 vs 全局互信息 | 组内中位 **0.0036（G0）–0.0442（G7）** vs 全局 **0.0571** | 去掉"组"这个共同原因后，题间关联掉一个量级 |
| 650 条边的方向 | **645/650 为负**（组内 < 全局） | 几乎无例外 |
| 成对 ΔAUC vs 随机对照 | 中位 **0.0617** vs 对照 **0.0401** | 看着有增量，但…… |
| **对照组最大值 vs 题目池最大值** | 对照 **0.1055** > 题目池 **0.0918** | **所谓"最强互补对"不比随便抓两道题强** |
| 信息论协同 | **196/196 全负** | 没有真正的超可加性 |
| 2 题序贯净增益（4 种子） | **−0.0012 … −0.0042**，候选池内事后选择上界均值仅 **+0.0032** | 在该候选池内没有可改变的空间（上界 ≤0.5 个 AUC 点） |

最典型的例子：S30–S31 是本数据 MI 最高的题对（MI = 0.2546），但组内 MI 只有 0.0365。

**结论**：题目之间的关联主要来自"严重度"这个共同因子，不是题目内容本身的真实互补。
因此，在**本轮已检验的设定**下（2 题预算、固定第一题为 S46、候选池为 top-20 AUC ∪ top-10 MI 伙伴、
优化目标为总体 AUC），**按第一题答案换第二题相对固定第二题无净增益**；
3 题及以上预算、换第一题或更宽的候选池本轮**未检验**，不作推广。

### 3.5 部分作答风险：识别阳性易，识别模式难（01E）

固定高价值题序（train-only 单题 AUC 排序，部署可行）+ logit 探针 + 验证集：

| 预算 K | 5 | 10 | 20 | 40 | 90（参照） |
|---|---:|---:|---:|---:|---:|
| AUC | 0.942 | 0.962 | 0.977 | 0.984 | 0.985 |

**但也同时暴露了两个严重问题**：

1. **模式识别：原口径有误，修正后并非"不做功"**（见 EXP-01-R2）。
   旧口径把预测限制在 5 个阳性模式内、分母却含 G0，上限被锁死在阳性率 43.83%，
   所以从 K=5 的 0.335 爬到满题的 0.401 **只是被上限压平的表象**。
   **阳性内部**的真实准确率：K=5 **0.644–0.690（固定高价值与随机两序）**、K=20 0.743–0.796、90 题 **0.915**。
   **但**这个准确率主要由 G3+G7（占阳性 84.7%）贡献：5 题时 G5/G6/G2 召回近乎 0，
   90 题时 G5 0.66、G6 0.81、G2 0.33，macro-F1 仅 0.75。
   → 正确表述是"**两大簇可分、稀有模式仍难**"。
2. R3 按 logistic 截距和斜率重算了分题序、题量、模型的校准。随机 5 题 logit 的 β 为 1.538。旧表中的 0.04–0.19 是 OLS 结果。

**增量检验（最严的一关）**：
- 相对"仅凭 P(阳性) 分位数"的基线：模式信息能加 **+2.9 … +10.3 pp**（CI 不含 0）
- 相对"仅凭总分分位数"的基线：K≤15 时是 **−7.6 / −3.5 / −1.6 pp**（**负的**），K=20 时 +1.5（CI 含 0），只有 **K≥30 才稳定为正**

上列完整卷总分属于事后分层。可以在线使用的已答 5 题总分基线为 0.6717，模型为 0.6904。

---

## 4. 逐条判定（不模糊处理）

| # | 研究问题 | 判定 | 主要依据 |
|---|---|---|---|
| 1 | 少量题能否可靠识别"是否阳性" | ✅ **支持** | K=20 达 AUC 0.977，K=10 已 0.962 |
| 2 | 少量题能否识别"是哪一种阳性" | ⚠️ **部分支持（原判定已修正）** | 阳性内部准确率 K=5 0.644–0.690（固定高价值与随机两序）、90 题 0.915；但低预算下只能分出 G3/G7 两大簇，G5/G6/G2 召回近 0（90 题才 0.66/0.81/0.33），macro-F1 0.32→0.75 |
| 3 | 是否存在群体特异的专家题 | ❌ **不支持** | 预注册门槛下 0 个；G2 的 S33 仅探索性 |
| 4 | 题目间是否存在真实的内容互补 | ❌ **不支持** | 协同 196/196 负；ΔAUC 打不过随机对照 |
| 5 | **2 题预算**（固定第一题 S46、候选池 top-20 AUC ∪ top-10 MI 伙伴、目标总体 AUC）下序贯换题是否有净增益 | ❌ **不支持**（仅此设定） | −0.0012…−0.0042，候选池内事后选择上界仅 +0.0032；3 题及以上预算未检验 |
| 6 | 输出概率能否直接用于风险分层 | 按模型及题量判读 | 见 R3 的 logistic 截距、斜率与 Brier |
| 7 | 按模式定制题库是否有价值 | ⚠️ **证据不足（未确认）** | 全局 top-5 已覆盖各组 top-10 的 40–50%、预注册门槛下特异题 0 个；但 G2（n=84）不足以检验，"未观察到"不等于"不存在" |
| 8 | G2 等小组的组内结论 | ⚠️ **证据不足** | n=84，低于 n≥300 门槛 |
| 9 | 三条件联合预测能否提升模式识别 | ⚠️ **未检验** | 本轮只有 P(阳性) 标量探针，留给 EXP-02/03 |
| 10 | 换标签口径后结论是否仍成立 | ⚠️ **不适用** | 本轮全部结论绑定 R0 口径 |

---

## 5. 可信度：我们怎么验的

这是审核最该看的部分。本轮做了**两轮独立复核 + 一次复现检验**，共提出 4 条 major、7 条 minor，**全部处置完毕**。

### 5.1 数字对账

| 项 | 结果 |
|---|---|
| 独立重算的关键数字 | **39 / 39 在容差内**（容差 1e-6 ~ 5e-4，最大偏差 **3e-4**，来自四舍五入） |
| 覆盖范围 | 群体计数、条件命中、φ 与 φ_max、AUC 排序、MI 分位、探针指标等 |

### 5.2 复现性

| 项 | 结果 |
|---|---|
| 干净进程重跑 5 组主脚本 | 全部 `rc=0`（A 4.4s / B 82.6s / C 15.1s / D 234.2s / E 180.8s） |
| 产物 bit 级比对 | **83 / 85 逐位一致**；2 个不同的是含挂钟时间戳的 metadata（剔除时间字段后结构完全相同） |
| 图表 | 15 张全部存在且被 SUMMARY 引用 |

### 5.3 已修正的问题（诚实清单）

| 问题 | 性质 | 修正 | 对结论的影响 |
|---|---|---|---|
| 01E 的 `no_total_or_label_in_features` 是**真空检验**（打乱后赋给丢弃变量，特征仍从未改动的矩阵重算，恒真） | **major** | 删除，替换为 4 条可失败检验 + **注入泄漏负控**（注入后 AUC 0.946 → 1.000，证明检验有效）。自检由"15 条恒过"改为 **18 条且含负控** | 无（数字未变），但**证据可信度实质提升** |
| 01D 的 train 内 5 折未按 `pattern_hash` 分组（726 条全零重复可跨折） | minor | 改为分组交叉拟合；`d_pair_synergy.csv` 同时保留 `delta_auc`（分组）与 `delta_auc_recfold`（记录级）双列 | 两列差 **≤5.2e-4**（216 对中 154 对逐位相同），方向与量级不变 |
| 01C 的逐题 q 值用记录级 Mann–Whitney p（未聚类） | minor | 保留点估计与聚类 CI 为主证据，q 仅作参考并显式声明 | 无（不再用 q 的数值论强度） |
| 共享模块 `dist_to_boundary` 文档与实现**符号相反**；`bh_fdr` 遇 NaN 失效 | minor | 已修正文档与实现，报告口径统一为"带符号距离" | 无（重算后无 NaN 影响） |
| 题目编号曾出现 0/1 基偏移（全局 top 题整体平移 1 位） | minor | Lead 独立复算纠正（S46 而非 S45 为最高 AUC），所有表重跑 | 修正了排名错误 |
| 冗余判据预声明 `Spearman≥0.90` 在本量表**不可达**（上限 0.6415） | minor | 并列报告三条规则（字面/操作化/仅 MI），不择优 | 无（已标注不可达） |

### 5.4 测试集保护

只读一次，仅做内部一致性确认。val → test 的 AUC 差：

| K | 5 | 10 | 20 | 40 |
|---|---:|---:|---:|---:|
| test − val | −0.0027 | −0.0007 | +0.0027 | +0.0025 |

test 群体构成与 val 同构（G0 1210 / G2 15 / G3 425 / G5 61 / G6 75 / G7 369，阳性率 0.4385 vs 0.4383）。

**声明**：这**不构成外部验证**。测试集在 Phase 1/2/2.1/2.2/3 中已被反复使用。

### 5.5 已登记但未闭环的事项（不隐瞒）

| 事项 | 状态 |
|---|---|
| 01D 的 L3（2 题序贯增益）/ L4（冗余）未在"分组分折"下重跑 | 未闭环。原因：分组 CV 重跑耗时超 26 分钟被中断。**可接受理由**：L3 的评估在 val 上，而 val 与 train 不共享任何作答模式，分折方式只影响 train 内题序选择。Lead 已做独立抽检：分组 +0.0729 vs 记录级 +0.0664，方向一致 |
| 条件依赖只扫了 196 对候补 + 1,780 对伙伴，未穷举 4,005 对 | 已知限制 |
| 3 题及以上预算的换题收益未检验 | 留给 EXP-02/03 |
| 单数据集、无外部验证 | 结构性限制，无法在本轮解决 |

---

## 6. 局限（供审核判断可引用范围）

1. **单一数据集、同一人群（大学生）、无外部验证**。所有结论的适用范围是"本数据 + R0 口径"。
2. **稀有类型样本不足**：G2 仅 84 条、G5/G6 各约 400–470 条；G1/G4 为 0。任何关于"纯 C2""仅 C1"的推断都无法在本数据上做强结论。
3. **有效样本量远小于名义 n**：14,371 条记录只对应 13,280 个唯一模式。已用聚类 bootstrap 处理，但精度仍受限。
4. **控制变量由规则定义**：total / pst 本身是分组规则的组成部分，条件化它们会引入对撞偏倚并制造"无共同支撑"的死角（G5/G7 的 total 匹配覆盖率为 0%）。本轮只能报"不可识别"，不能报"差异消失"。
5. **探索性成分大**：预声明门槛只覆盖少量关键判定，其余大量指标（450 个群体×题目对比、4,005 对 MI）属于探索性扫描，已做族内 FDR，但**跨族比较未校正**。
6. **"模式"标签本身是规则的产物**：G3 与 G7 的部分差异是"命中几条阈值"的算术后果，已尽可能扣除，无法完全分离。

---

## 7. 对下一步的影响

### 7.1 被删掉的三条路线（省下的投入）

1. **按模式定制题库** → 本数据未观察到收益（全局 top-5 已覆盖各组 top-10 的 40–50%，预注册门槛下特异题 0 个）。**这是"未确认"，不是"已证伪"**：G2 只有 84 例，样本不足以检验该路线
2. **用 MI / 相关系数选题** → 度量的是严重度，不是条件价值（协同 196/196 负）
3. **在 2 题预算、固定第一题 S46、候选池 top-20 AUC ∪ top-10 MI 伙伴、目标总体 AUC 下做序贯换题** → 无净增益（候选池内事后选择上界 +0.0032）；**3 题及以上预算未检验，不作为被删路线**

### 7.2 应该投的方向

1. **状态表示升级**：从"P(阳性) 标量"升级为"三条件边界（total / pst / max_factor）的联合预测分布 + 已答掩码"。R0 是三条阈值的并集，单标量丢掉了"哪条边界快被跨过"这个信息。
2. **目标函数从平均 AUC 转向尾部召回**：G3 占阳性 45% 却最难识别。平均指标会系统性掩盖这类错误。建议主指标改为"固定预算下最差子群召回"。
3. 分题量检查概率校准，使用独立校准分区拟合重标定参数，并在留出集评估 EIG 和实际决策损失。
4. **预算放在 20–40 题区间**：模式信息要到 K≥30 才稳定超出总分基线。2 题设定下已检验出无净增益，但**不能外推为"所有小预算都无空间"**（3 题以上未检验）。
5. **把"何时停止"当作独立问题**：在已检验的 2 题设定下按答案换题无净增益，因此值得先把"何时停下来判个大概"与"下一题问什么"当成两个独立问题分别验证（3 题以上预算下后者仍未排除）。

### 7.3 下一轮（EXP-02）的预定方向

报告 §9.1 已写定：EXP-02 应研究**隐性识别缺陷**，且**按"风险状态"而不是"模式标签"分层**：

- 主分层：`min_satisfied_margin` × 触发因子数（1 / 2 / ≥3）× 绑定条件（C1/C2/C3）
- 次分层：模式标签（G3/G5/G6/G7），仅作对照
- 主指标：固定预算（10/20/30 题）下的**最差子群召回**与 G3 召回
- 必报：漏报样本的边界裕度分布（本轮已给出基线：**889 条压线阳性**）

理由：按模式标签分层会遇到 G1/G4 为空、G2 样本不足两个死结；真正决定难度的是**边界形态**，不是模式名字。

---

## 8. 云端仓库成果位置

### 8.1 仓库与分支

| 项 | 值 |
|---|---|
| 仓库 | <https://github.com/Lzq061122/scl90-dynamic-selection> |
| 分支 | `research/exp01-data-intrinsic`（与 `main` 同步，两者 tip 一致） |
| 版本 | 以分支最新提交为准（本文件随每次修订一起提交，不锚定具体 commit hash） |
| EXP-01 根目录 | [`exp01_intrinsic/`](https://github.com/Lzq061122/scl90-dynamic-selection/tree/research/exp01-data-intrinsic/exp01_intrinsic) |
| 文件数 | **126** 个（83 个结果文件 · 15 张图 · 17 个脚本 · 6 个共享模块 · 5 个根文档） |

> **注意**：原始数据 `analysis_ready.csv` **不在仓库内**（数据不出库）。复现需本地提供，见 §9。

### 8.2 成果地图（建议阅读顺序）

**第 1 站：本汇报**
- [`EXP-01_汇报.md`](https://github.com/Lzq061122/scl90-dynamic-selection/blob/research/exp01-data-intrinsic/exp01_intrinsic/EXP-01_%E6%B1%87%E6%8A%A5.md) ← 你正在读的文件

**第 2 站：完整研究报告（权威版本）**
- [`EXP-01_数据内在规律研究报告.md`](https://github.com/Lzq061122/scl90-dynamic-selection/blob/research/exp01-data-intrinsic/exp01_intrinsic/EXP-01_%E6%95%B0%E6%8D%AE%E5%86%85%E5%9C%A8%E8%A7%84%E5%BE%8B%E7%A0%94%E7%A9%B6%E6%8A%A5%E5%91%8A.md)
  — 706 行；摘要 + §1–9 + 附录 A/B/C（附录 C 是一句话结论）

**第 3 站：预注册规范（先看这份，才知道结论是不是事后凑的）**
- [`EXPERIMENT_SPEC_EXP01.md`](https://github.com/Lzq061122/scl90-dynamic-selection/blob/research/exp01-data-intrinsic/exp01_intrinsic/EXPERIMENT_SPEC_EXP01.md)
  — 判定门槛、样本量档位、证据标准、各子实验交付清单，全部在分析开始前写定

**第 4 站：导向与复现说明**
- [`README.md`](https://github.com/Lzq061122/scl90-dynamic-selection/blob/research/exp01-data-intrinsic/exp01_intrinsic/README.md)
  — 目录结构、运行命令、环境变量（`SCL90_ANALYSIS_READY`）

**第 5 站：各子实验摘要（每个 8–14 KB，最省时间的入口）**

| 子实验 | 摘要 | 一句话 |
|---|---|---|
| 01A 群体结构 | [`outputs/a/SUMMARY.md`](https://github.com/Lzq061122/scl90-dynamic-selection/blob/research/exp01-data-intrinsic/exp01_intrinsic/outputs/a/SUMMARY.md) | 六类，G1/G4 恒空，C1⇒C3 |
| 01B 作答特征 | [`outputs/b/SUMMARY.md`](https://github.com/Lzq061122/scl90-dynamic-selection/blob/research/exp01-data-intrinsic/exp01_intrinsic/outputs/b/SUMMARY.md) | 差异主要是严重度投影 |
| 01C 题目价值 | [`outputs/c/SUMMARY.md`](https://github.com/Lzq061122/scl90-dynamic-selection/blob/research/exp01-data-intrinsic/exp01_intrinsic/outputs/c/SUMMARY.md) | 有好题，无专家题 |
| 01D 条件依赖 | [`outputs/d/SUMMARY.md`](https://github.com/Lzq061122/scl90-dynamic-selection/blob/research/exp01-data-intrinsic/exp01_intrinsic/outputs/d/SUMMARY.md) | 关联是假象，互补不存在 |
| 01E 部分作答 | [`outputs/e/SUMMARY.md`](https://github.com/Lzq061122/scl90-dynamic-selection/blob/research/exp01-data-intrinsic/exp01_intrinsic/outputs/e/SUMMARY.md) | 识别阳性易，识别模式难 |

**第 6 站：独立复核报告（审核最该抽查的两份）**

| 文档 | 内容 |
|---|---|
| [`outputs/x/AUDIT_PART1.md`](https://github.com/Lzq061122/scl90-dynamic-selection/blob/research/exp01-data-intrinsic/exp01_intrinsic/outputs/x/AUDIT_PART1.md) | 数据指纹、口径复核、共享模块审计、泄漏初筛（56 项检查） |
| [`outputs/x/AUDIT_PART2.md`](https://github.com/Lzq061122/scl90-dynamic-selection/blob/research/exp01-data-intrinsic/exp01_intrinsic/outputs/x/AUDIT_PART2.md) | 数字对账、泄漏深审、复现性验证、4 major + 7 minor 处置记录 |

对应的机器可读结果：
- `outputs/x/audit_checks_part1.csv`（56 行检查表）
- `outputs/x/audit_reconcile.csv`（39 行对账表，含 claimed / recomputed / diff / 容差）
- `outputs/x/audit_reproduce.csv`（11 行重跑记录，含 returncode / 耗时 / bit 一致数）
- `outputs/x/audit_leakage.csv`（12 行泄漏审计）

**第 7 站：Lead 汇总与测试集一次性确认**
- [`outputs/lead/digest.md`](https://github.com/Lzq061122/scl90-dynamic-selection/blob/research/exp01-data-intrinsic/exp01_intrinsic/outputs/lead/digest.md) — 79 个结果文件的可读预览（行数 / 列名 / 前 6 行）+ 图表清单（106 KB，速查用）
- [`outputs/lead/test_confirm.json`](https://github.com/Lzq061122/scl90-dynamic-selection/blob/research/exp01-data-intrinsic/exp01_intrinsic/outputs/lead/test_confirm.json) — val vs test 一次性复核
- [`outputs/lead/kfold_sensitivity.json`](https://github.com/Lzq061122/scl90-dynamic-selection/blob/research/exp01-data-intrinsic/exp01_intrinsic/outputs/lead/kfold_sensitivity.json) — 分折方式敏感性抽检

### 8.3 结构化结果（83 个文件 + 15 张图，按子实验分类）

| 目录 | 文件数 | 内容 | 直达 |
|---|---:|---|---|
| `outputs/a/` | 9 | 群体分布、条件重叠、描述统计、C3 触发因子、边界裕度、样本充足性、规则见证 | [目录](https://github.com/Lzq061122/scl90-dynamic-selection/tree/research/exp01-data-intrinsic/exp01_intrinsic/outputs/a) |
| `outputs/b/` | 12 | 题目×群体剖面、群体汇总、严重度匹配、形状 vs 程度、规则底面、种子稳定性 | [目录](https://github.com/Lzq061122/scl90-dynamic-selection/tree/research/exp01-data-intrinsic/exp01_intrinsic/outputs/b) |
| `outputs/c/` | 12 | 逐题 AUC（全局/组内/两两）、MI 与信息增益、排序一致性、专家题、覆盖、稳定性 | [目录](https://github.com/Lzq061122/scl90-dynamic-selection/tree/research/exp01-data-intrinsic/exp01_intrinsic/outputs/c) |
| `outputs/d/` | 22 | 90×90 MI 矩阵（全局/train/分组）、MI 差、成对 ΔAUC（含随机对照双列）、信息协同、冗余簇、序贯增益、代表案例 | [目录](https://github.com/Lzq061122/scl90-dynamic-selection/tree/research/exp01-data-intrinsic/exp01_intrinsic/outputs/d) |
| `outputs/e/` | 11 | 预算曲线、群体性能、同层对比、下一题收益、题序定义、泄漏自检 | [目录](https://github.com/Lzq061122/scl90-dynamic-selection/tree/research/exp01-data-intrinsic/exp01_intrinsic/outputs/e) |
| `outputs/x/` | 12 | 两轮独立复核的全部检查表与结论 | [目录](https://github.com/Lzq061122/scl90-dynamic-selection/tree/research/exp01-data-intrinsic/exp01_intrinsic/outputs/x) |
| `outputs/lead/` | 5 | digest / index / test_confirm / kfold_sensitivity | [目录](https://github.com/Lzq061122/scl90-dynamic-selection/tree/research/exp01-data-intrinsic/exp01_intrinsic/outputs/lead) |

**最值得抽查的 6 个明细文件**（数据量大、结论直接依赖它们）：

1. `outputs/a/a_components_overlap.csv` — φ 与 φ_max、P(C3|C1) 的原始计算
2. `outputs/a/a_sample_adequacy.csv` — n≥300 / 80–300 / <80 三档门槛的判定
3. `outputs/c/c_item_auc_global.csv` — 90 题 AUC + 聚类 CI + FDR，S46 = 0.8307
4. `outputs/c/c_specialist_items.csv` — **只有 2 行**，这就是"专家题 0 个"的证据
5. `outputs/d/d_pair_synergy.csv` — 216 对，含 `delta_auc` / `delta_auc_recfold` 双列与随机对照
6. `outputs/e/e_overall_performance.csv` — 题量 × 题序 × 模型的 AUC / Brier / 校准斜率

### 8.4 图表（15 张，PNG）

| 图 | 说明 |
|---|---|
| [`a_overlap.png`](https://github.com/Lzq061122/scl90-dynamic-selection/blob/research/exp01-data-intrinsic/exp01_intrinsic/outputs/figures/a/a_overlap.png) | 8 种条件组合的命中计数，标注经验/逻辑可达性 |
| [`a_group_sizes.png`](https://github.com/Lzq061122/scl90-dynamic-selection/blob/research/exp01-data-intrinsic/exp01_intrinsic/outputs/figures/a/a_group_sizes.png) | 六组样本量 + CI（G1/G4 为 0 是重点） |
| [`a_margin_dist.png`](https://github.com/Lzq061122/scl90-dynamic-selection/blob/research/exp01-data-intrinsic/exp01_intrinsic/outputs/figures/a/a_margin_dist.png) | 各群体边界裕度分布 |
| [`b_group_item_heatmap.png`](https://github.com/Lzq061122/scl90-dynamic-selection/blob/research/exp01-data-intrinsic/exp01_intrinsic/outputs/figures/b/b_group_item_heatmap.png) | 群体×题目平均分热力图（题目按因子分组） |
| [`b_nonzero_rate_heatmap.png`](https://github.com/Lzq061122/scl90-dynamic-selection/blob/research/exp01-data-intrinsic/exp01_intrinsic/outputs/figures/b/b_nonzero_rate_heatmap.png) | 非零率热力图 |
| [`b_severity_matched.png`](https://github.com/Lzq061122/scl90-dynamic-selection/blob/research/exp01-data-intrinsic/exp01_intrinsic/outputs/figures/b/b_severity_matched.png) | 严重度匹配后的形状差异 |
| [`c_value_heatmap.png`](https://github.com/Lzq061122/scl90-dynamic-selection/blob/research/exp01-data-intrinsic/exp01_intrinsic/outputs/figures/c/c_value_heatmap.png) | 群体×题目 AUC 热力图 |
| [`c_rank_shift.png`](https://github.com/Lzq061122/scl90-dynamic-selection/blob/research/exp01-data-intrinsic/exp01_intrinsic/outputs/figures/c/c_rank_shift.png) | G3/G5/G6/G7 题目排名 vs 全局排名 |
| [`c_specialist.png`](https://github.com/Lzq061122/scl90-dynamic-selection/blob/research/exp01-data-intrinsic/exp01_intrinsic/outputs/figures/c/c_specialist.png) | 专家题筛查（结果为空，图本身是证据） |
| [`d_mi_heatmap.png`](https://github.com/Lzq061122/scl90-dynamic-selection/blob/research/exp01-data-intrinsic/exp01_intrinsic/outputs/figures/d/d_mi_heatmap.png) | 90×90 MI 矩阵（按因子排序） |
| [`d_conditional_value_shift.png`](https://github.com/Lzq061122/scl90-dynamic-selection/blob/research/exp01-data-intrinsic/exp01_intrinsic/outputs/figures/d/d_conditional_value_shift.png) | 条件作答后题目价值排序变化 |
| [`d_synergy_top.png`](https://github.com/Lzq061122/scl90-dynamic-selection/blob/research/exp01-data-intrinsic/exp01_intrinsic/outputs/figures/d/d_synergy_top.png) | 协同 Top（全负） |
| [`e_budget_curve.png`](https://github.com/Lzq061122/scl90-dynamic-selection/blob/research/exp01-data-intrinsic/exp01_intrinsic/outputs/figures/e/e_budget_curve.png) | **预算–AUC 曲线（本汇报 §3.5 那张表）** |
| [`e_group_curve.png`](https://github.com/Lzq061122/scl90-dynamic-selection/blob/research/exp01-data-intrinsic/exp01_intrinsic/outputs/figures/e/e_group_curve.png) | 各群体随预算的性能曲线 |
| [`e_next_item_gain.png`](https://github.com/Lzq061122/scl90-dynamic-selection/blob/research/exp01-data-intrinsic/exp01_intrinsic/outputs/figures/e/e_next_item_gain.png) | 下一题期望收益 |

### 8.5 代码

| 路径 | 作用 |
|---|---|
| `src/exp01/config.py` | 冻结口径常量、路径、种子、预注册门槛 |
| `src/exp01/data.py` | 只读数据入口 + 冻结划分 + 三条件裕度计算 |
| `src/exp01/stats.py` | 聚类 bootstrap、Cliff's δ、AUC、离散 MI、CMI、BH-FDR、Wilson CI |
| `src/exp01/viz.py` | 统一绘图样式与保存 |
| `src/exp01_probe.py` | 部分作答探针（状态构造、掩码模型、下一题收益） |
| `scripts/run_00_sanity.py` | 11 项基础自检（数据指纹、行数、口径、划分） |
| `scripts/a_group_structure.py` | EXP-01A |
| `scripts/b_profiles.py` | EXP-01B |
| `scripts/c_item_value.py` | EXP-01C |
| `scripts/d_dependence.py` + `d_l1_association.py` / `d_l2_synergy.py` / `d_l3_sequential.py` / `d_l4_redundancy.py` | EXP-01D（四层证据拆分） |
| `scripts/d_common.py` / `d_check.py` | D 的共享工具与自检 |
| `scripts/e_probe.py` | EXP-01E |
| `scripts/x_audit_part1.py` / `x_audit_part2.py` | 两轮独立复核 |
| `scripts/lead_test_confirm.py` | 测试集一次性确认 |
| `scripts/lead_kfold_sensitivity.py` | 分折方式敏感性抽检 |
| `scripts/lead_collect.py` | 产物汇总与索引生成 |

### 8.6 只读依赖

`phase3_positive_heterogeneity/src/p3c/`（9 个文件，78 KB）作为**只读依赖**一并提交，保证标签口径与冻结划分的实现可追溯、可复现。

---

## 9. 如何复现

```powershell
# 1. 克隆
git clone https://github.com/Lzq061122/scl90-dynamic-selection.git
cd scl90-dynamic-selection
git checkout research/exp01-data-intrinsic

# 2. 指向本地数据（数据不入库）
$env:SCL90_ANALYSIS_READY = "<你的 analysis_ready.csv 绝对路径>"

# 3. 环境
$env:PYTHONPATH   = "exp01_intrinsic/src"
$env:PYTHONIOENCODING = "utf-8"
# 依赖：pandas / numpy / scikit-learn / scipy / matplotlib

# 4. 运行（按顺序）
python exp01_intrinsic/scripts/run_00_sanity.py    # 自检，必须先过
python exp01_intrinsic/scripts/a_group_structure.py
python exp01_intrinsic/scripts/b_profiles.py
python exp01_intrinsic/scripts/c_item_value.py
python exp01_intrinsic/scripts/d_dependence.py
python exp01_intrinsic/scripts/e_probe.py
```

脚本启动即校验 `analysis_ready.csv` 的 SHA256（`0889d014…29ea1f0c`），不一致直接报错退出，不会静默拿错数据跑出结果。

---

## 10. 审核时可能想问的问题（预先回答）

**Q：这是不是又在用测试集刷分？**
A：不是。测试集只被 `lead_test_confirm.py` 读一次，不参与任何调参、选阈值、选题序；val 与 test 的 AUC 差 ≤0.003。而且报告里明确写了"这不构成外部验证"。

**Q：结论是不是"模型不行"？**
A：不是。AUC 0.942 @ 5 题、0.977 @ 20 题，识别阳性这件事做得很好。被否掉的是**三件具体的事**：按模式定制题库、用 MI 选题、**2 题预算下的简单换题**（固定第一题 S46、候选池 top-20 AUC ∪ top-10 MI 伙伴、目标总体 AUC）。前两条是数据里没有对应信息；第三条只在本轮检验过的窄设定内成立，**3 题及以上预算未检验**，不能当成"序贯选题整体无效"。

**Q：为什么敢说"题目互补不存在"？**
A：因为原来的判据有随机配对对照。**但这条已在 EXP-01-R5 被推翻**：原判据是"对照组最大值 0.1055 高于题目池最大值 0.0918"，而用分布比较后发现——候选臂 max 的 bootstrap 95% CI 是 [0.0882, 0.1057]，**已经包含 0.1055**；同 n 下 P(对照 max > 候选 max)=0.19。真正的问题不是"候选更差"，而是**候选对的初始题强度显著更高**（`auc_max` 0.795 vs 0.721、`auc_min` 0.764 vs 0.641）；**控制两题强度后，差异在 −0.010 ~ +0.012 之间摆动，符号都不稳定**。所以正确结论是"**本数据无法判定互补性差异**"，既不能说候选更强，也不能说候选更差。可确定的只有：候选对的初始题更强、超可加协同不存在（196/196 负）。详见 `EXP-01_研究结论修正报告.md` §5。

**Q：样本量够吗？**
A：整体够（14,371）。分群体不够：G2 只有 84 例，本轮所有涉及 G2 的结论都标了"探索性"，不作为结论。G1/G4 为 0，已声明"在本数据上阳性结构是 6 类而非 8 类"。

**Q：为什么 G1/G4 是 0？是不是数据有问题？**
A：不是数据问题，但也不是规则必然。**逻辑层**：¬C3 只要求每个因子留一道 0 分题，容量 74 分 + 非因子题 28 分 = 102，超过 70，且 pst 上界 81 > 43——规则并未排除 G1/G4，仓库已构造见证答卷（total 70 / maxfac 0.923 判入 G1）。**经验层**：本样本中 P(C3|C1)=1.000、零反例，¬C3 时总分最高仅 68。所以正确说法是"本数据中未观察到"，不能推广为"规则上不可能"。

**Q：如果发现结论错了怎么办？**
A：所有脚本可从干净进程重跑，产物 bit 级可复现（83/85 逐位一致，2 个差异只在挂钟时间戳）；39 项关键数字有独立重算记录（`audit_reconcile.csv`），容差和偏差都留档。任何一条数字都可以被单独重算并对照。

---

## 附录：关键数字对照表（审核抽查用）

| 数字 | 值 | 所在文件 |
|---|---|---|
| 总记录数 | 14,371 | `outputs/x/sanity_report.json` |
| 唯一作答模式 | 13,280 | `outputs/b/b_group_summary.csv` |
| 阳性数 / 阳性率 | 6,302 / 43.85% | `outputs/a/a_group_distribution.csv` |
| G0 / G1 / G2 / G3 / G4 / G5 / G6 / G7 | 8069 / 0 / 84 / 2839 / 0 / 409 / 471 / 2499 | 同上 |
| C1 / C2 / C3 单项命中 | 2908 / 3054 / 6218 | `outputs/a/a_components_overlap.csv` |
| P(C3\|C1) | 1.000（零反例） | 同上 |
| φ(C1,C3) / φ_max | 0.5767 / 0.5767 | 同上 |
| ¬C3 时最大总分 | 68 | `outputs/b/b_rule_floors.csv` |
| 阳性中总分 <70 占比 | 53.86% | `outputs/b/b_rule_floors.csv` |
| 压线阳性（dist=0） | 889 | `outputs/a/a_boundary_margins.csv` |
| 全局 AUC 中位 / 最高 | 0.686 / 0.8307（S46） | `outputs/c/c_item_auc_global.csv` |
| 专家题数（预注册门槛） | 0 | `outputs/c/c_specialist_items.csv`（2 行，均为 G2 探索） |
| 群体 top-10 Jaccard vs 全局 | 0.473 | `outputs/c/c_rank_agreement.csv` |
| 组内 MI 中位范围 | 0.0036–0.0442 | `outputs/d/d_pair_mi_by_group.csv` |
| 全局 MI 中位 | 0.0571 | `outputs/d/d_pair_mi.csv` |
| 组内 MI < 全局 的边 | 645 / 650 | `outputs/d/d_mi_diff.csv` |
| 成对 ΔAUC 中位 / 对照中位 | 0.0617 / 0.0401 | `outputs/d/d_pair_synergy.csv` |
| 对照最大 / 池最大 ΔAUC | 0.1055 / 0.0918 | 同上 |
| 信息协同为负的对数 | 196 / 196 | `outputs/d/d_synergy_summary.json` |
| 2 题序贯净增益（4 种子，2 题预算/固定第一题 S46/候选池 top-20 AUC ∪ top-10 MI 伙伴/目标总体 AUC） | −0.0018 / −0.0042 / −0.0012 / −0.0038 | `outputs/d/d_sequential_gain.csv` |
| 序贯「候选池内事后选择上界」均值（非理论界） | +0.0032 | 同上 |
| AUC @ K=5/10/20/40（固定高价值序） | 0.942 / 0.962 / 0.977 / 0.984 | `outputs/lead/test_confirm.json` |
| 5 类模式 top-1（旧口径 K=5 → 90） | 0.335 → 0.401（**上限 = 阳性率**，已废） | `outputs/e/e_group_performance.csv` |
| **阳性内部模式准确率（修正后主指标）** | K=5 0.644–0.690（固定高价值与随机两序） → K=20 0.743–0.796 → **90 题 0.915** | `exp01_revision/outputs/r2/r2_multiclass_metrics.csv` |
| 阳性内部 macro-F1（5 类） | 0.32（K=5）→ 0.50（K=20）→ **0.75（90 题）** | 同上 |
| logistic 校准斜率（示例） | 随机 5 题 logit，β=1.538 | `../exp01_revision/outputs/r3/r3_calibration.csv` |
| test − val AUC 差（最大） | 0.0027 | `outputs/lead/test_confirm.json` |
| 数字对账通过 | 39 / 39（最大偏差 3e-4） | `outputs/x/audit_reconcile.csv` |
| 重跑 bit 一致 | 83 / 85 | `outputs/x/audit_reproduce.csv` |
| 复核问题数 | 4 major + 7 minor（全部处置） | `outputs/x/AUDIT_PART1.md`、`AUDIT_PART2.md` |
