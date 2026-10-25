# SCL-90 动态选题 PoC：开发报告

> 本文记录**工程实现**：系统如何搭建、关键决策及其理由、遇到的问题与修复、测试与验证、发布方式。
> 实验结论、指标与统计解释见同目录 `SCL90_Dynamic_Selection_PoC_Report.md`；数据层面的审计见 `data_audit.md`。
> 文中所有数字均来自本仓库脚本的实际输出（`results.csv`、`outputs/*.csv`、`pytest` 运行日志），未使用估算值。

---

## 1. 目标与范围

### 1.1 交付目标

用一份可复现的离线管线回答：**只给题号与作答分数，决策树能否学出"看人下题"的策略；它相对固定短表到底有没有优势。**

工程上要满足四条硬约束：

1. **信息隔离**：模型只能读题号、分数、已答集合；不得读题目文本、维度归属、IRT 参数，也不得读最终标签。
2. **回放安全**：模拟时必须真的"问一题、拿一题分"，不能提前读取未访问题目的答案。
3. **可复现**：固定种子、固定划分、固定选优规则，产物可从此目录完整重建。
4. **不污染**：不修改上级工程的原始数据与既有研究成果，全部新增文件放在独立目录。

### 1.2 明确不做

- 不实现强化学习、不做在线服务、不做前端；
- 不生成合成受测者数据；
- 不把个人级记录（原始答卷、逐人预测）发布到远端仓库；
- 不根据测试集反复调参——测试集只在最终评估时使用一次。

---

## 2. 数据与环境基线

| 项目 | 实测值 |
|---|---|
| 分析用数据 | `../phase1_audit/outputs/analysis_ready.csv`（14,371 × 122，SHA256 `0889d014…`） |
| 原始数据 | `../scl90-research/Data_collegestudent.csv`（14,372 × 113，SHA256 `73a5aaa0…`） |
| 题项 | 90 题，全部 int64，无缺失，0–4 编码 |
| 因子结构 | 9 个主要因子共 83 题；7 个附加题不计入因子 |
| 主标签 R0 | `C1: ΣS≥70` 或 `C2: PST>43` 或 `C3: 任一主要因子均分≥1`，阳性 6,302（43.85%） |
| 重复结构 | 726 条全零答卷；13,280 个唯一作答模式；1,203 条记录落在重复组内 |
| 运行环境 | Python 3.14.7、pandas 3.0.6、numpy 2.5.2、scikit-learn 1.9.1、matplotlib 3.11.2、joblib 1.6.0、pytest 9.1.1 |

标签口径沿用上级工程已冻结的 R0，**未做任何修改**；`data_audit.md` 中另列 R_inclusive（6,310）与 R_strict（5,632）作为敏感性口径，三者只用于对照，不互相替代。

### 2.1 划分结果（主划分 `S1_group`）

| split | 记录数 | 阳性 | 阳性率 | 唯一模式数 | 全零记录 |
|---|---:|---:|---:|---:|---:|
| train | 10,060 | 4,412 | 43.86% | 8,969 | 726 |
| val | 2,156 | 945 | 43.83% | 2,156 | 0 |
| test | 2,155 | 945 | 43.85% | 2,155 | 0 |

划分单位是**作答模式的 BLAKE2b-128 哈希**：同一模式的记录必然落在同一集合，因此全零组 726 条整体进入 train，val/test 中不存在重复模式。这是有意的代价——测试集不再包含重复样本，因此测试指标不反映"重复提交"带来的乐观偏差，该偏差单列在敏感性分析里。

---

## 3. 系统架构

### 3.1 分层

```
数据层      data.py        读 CSV、算 R0 三分量、模式哈希、全零标记
划分层      splits.py      分组/随机/去重三套划分，分层逼近目标比例
策略层      tree_models.py 决策树训练、阈值搜索、节点→提问映射
            baselines.py   固定题序 top-K（LR / 树）
            replay.py      回放引擎 + AnswerGuard（信息隔离的执行点）
评估层      metrics.py     混淆矩阵、Wilson CI、AUROC、Brier、题量分位
            stability.py   多划分 × 多种子 × 多标签口径的配对比较
报告层      report.py      由真实指标对象生成 Markdown，不手填数字
入口        train.py       调参 → 选阈值 → 重拟合 → 存模型
            evaluate.py    三套划分回放 + 基线 + 图表 + 报告
            scripts/       审计与稳健性批处理
```

### 3.2 关键接口

**逐题调用（供未来接入交互系统）**

```python
from scl90ml.replay import next_question

state = {}                                  # {题号: 0..4}
out = next_question(tree, state)
# 叶节点：  {"next_item": None, "proba_positive": 0.71, "leaf_id": 137}
# 内部节点：{"next_item": 28,   "proba_positive": None, "leaf_id": None}
```

`next_question` 只接收"已答字典"，返回下一题或停止信号；它不接触数据集、不接触标签，天然满足"运行时不得读取未问题目"的要求。

**回放引擎的安全契约**

`AnswerGuard` 是唯一的数据入口：

- `ask(item)` 把题目标记为"已提问"，并返回真实分数；
- `get(item)` 只允许读取**已 ask** 的题，否则抛 `PermissionError`；
- 同一路径重复 `ask` 同一题抛 `RuntimeError`。

决策树沿路径下行时，如果同一特征在路径上再次出现（树允许重复分裂同一特征），回放器**读缓存而不重复提问**，因此"路径步数"与"实际提问题数"严格相等（实测两者均为 8.64）。

### 3.3 目录

```
ml_dynamic_selection/
├─ train.py / evaluate.py
├─ src/scl90ml/            config data splits replay metrics tree_models baselines stability report
├─ scripts/                audit_data.py  stability.py
├─ tests/test_pipeline.py  14 个用例
├─ model/                  dynamic_tree.joblib  dynamic_tree_trainfit.joblib
│                          fixed_order.json   train_config.json
├─ outputs/                results.csv tree_grid.csv errors.csv test_predictions.csv
│                          path_stats.json stability_*.csv figures/
├─ data_audit.md  README.md  results.csv（根目录副本）
└─ SCL90_Dynamic_Selection_PoC_Report.md
```

---

## 4. 关键工程决策

### 4.1 用决策树而不是"自适应线性模型"

树的分裂节点天然对应"问哪一题、答多少走哪边"，不需要额外发明决策机制；线性模型要表达"根据已答分数改变下一题"必须人为构造特征交互，反而引入了我们想避免的先验。

**代价**：树在同一路径上可能重复分裂同一题、深度受限时表达力弱。实测 265 个分裂节点只覆盖 67 个题号，说明它确实在"复用"少数题。

> 补充：早期尝试过"均值插补 + 掩码 + 贪心熵减"的线性方案，因线性打分在稀疏 0–4 特征上系统性判阳（预算 6–20 全部输出阳性，特异度 0），已废弃，不进入交付。这次失败也说明：**动态性必须由回放验证，不能由公式声称**。

### 4.2 阈值在验证集选，不在训练集选

训练集拟合出的叶节点概率在训练集上过于乐观。因此流程是：

1. 训练集拟合 `dynamic_tree_trainfit`；
2. 验证集上按 0.05–0.90（步长 0.01，另加叶概率去重后的候选点）搜索阳性判定阈值，目标为平衡准确率；
3. 用选中的超参与阈值在 train+val 上重拟合 `dynamic_tree`，测试集只评估。

### 4.3 预注册的选优规则

> 在验证集平衡准确率不低于最优值 −0.002 的配置中，取平均提问数最少者；再平局取更浅的树、更大的叶。

这条规则写在 `train.py` 常量里并输出到 `train_config.json`，避免"看到测试结果再换模型"。它也是稳健性实验里每个种子独立复用的同一规则。

### 4.4 基线必须"同信息、同划分、同指标"

- **B1 固定短表 + LR**：题序按训练集单题 AUC 排序，取前 K 题训练逻辑回归；K ∈ {5,6,7,8,10,12,15,20,25,30,40,50,60,70,80,90}。
- **B2 固定短表 + 树**：同样的前 K 题，按验证集在 depth/leaf/class_weight 上选型，用于回答"动态的收益是否只是树的收益"。
- **D 确定性上下界早停**：完整复现上级工程的 Fixed / Balanced 两套题序，作为"低成本非学习方法"的参照；其判定规则保证不漏报，因此准确率按构造为 100%，只用于比较题量。

### 4.5 成本口径统一

所有方法的成本都以"决策时所实际读取的题目数"计：固定短表为 K，动态树为路径长度，早停为触发时的已答数。这样 B1 的 K 与 C 的 8.64 可以直接比较。

### 4.6 报告由代码生成

`report.py` 接收指标对象并渲染 Markdown，正文中的每个百分比、每个计数都来自同一批 DataFrame。这样重跑后报告自动更新，杜绝"表格是旧的、结论是新的"。

---

## 5. 实现过程

| 阶段 | 主要工作 | 产物 | 耗时 |
|---|---|---|---|
| 1. 审计 | 定位数据、核对 90 题结构、复算 R0 三分量、统计重复与全零 | `data_audit.md`、`scripts/audit_data.py` | 约 3 小时 |
| 2. 管线 | 划分、回放引擎、指标、树训练与阈值搜索 | `src/scl90ml/*`、`train.py` | 约 4 小时 |
| 3. 评估 | 三套划分回放、四类基线、图表、报告生成 | `evaluate.py`、`results.csv`、报告 | 约 3 小时 |
| 4. 加固 | 逐人记录、逐题接口、稳健性实验 | `test_predictions.csv`、`stability.py` | 约 3 小时 |
| 5. 发布 | 脱敏快照、建仓、推送 | GitHub 仓库（41 个文件） | 约 1.5 小时 |

模型规模：树深 10、531 个节点、266 个叶、265 个分裂、使用 67 个题号；`dynamic_tree.joblib` 43 KB。

---

## 6. 问题与修复记录

| # | 现象 | 根因 | 修复 | 验证 |
|---|---|---|---|---|
| 1 | 自适应线性策略在预算 6–20 全部输出阳性 | 稀疏 0–4 特征 + 均值插补使线性打分落在正侧；掩码增广与迭代插补均无效 | 放弃该路线，改以决策树为主模型，失败记录保留在报告中 | 预算扫描特异度恒为 0 |
| 2 | 主表里 B1/B2 的混淆矩阵合计不等于 2,155 | `report.py` 按 K 建字典时遍历了全部 split，后写入的 `S3_dedup` 覆盖了 `main` | 只取 `split=="main"` 的行 | 每行 tp+fp+tn+fn 与 n 一致 |
| 3 | `S3_dedup` 的 C/D 行显示成主划分的数字 | 同一字典按键覆盖 | 改为按 `(split, method, params)` 建键 | 三套划分数字互不相同且各自自洽 |
| 4 | §8 写"平均路径步数略大于去重题数"，与同段数字矛盾 | 树内存在同题多次分裂，我误以为会重复提问 | 实测两者都等于 8.64，改为"相等"并解释缓存机制 | `path_stats.json` |
| 5 | 正文称"首题也不唯一" | 实际根节点固定为 Q28，100% 样本首题相同 | 改为"首题固定，个体化发生在第二题之后" | `path_stats.json` 首题分布 |
| 6 | 远端文件内容与本地提交不一致（18 个 blob 不同） | Python 在 Windows 写出 CRLF，git 入库时按 autocrlf 归一化为 LF | 上传前对文本文件做 CRLF→LF 规范化 | 远端 tree 与本地 `HEAD^{tree}` 同为 `86056d8a…` |
| 7 | `git push` 反复 HTTP 408 / TLS handshake 失败 | git 的 schannel 经本机代理握手失败，而 WinHTTP 正常 | 改用 GitHub Git Data API 直接构建 tree/commit | `git ls-remote` 不可用，API 读回一致 |
| 8 | `gh auth login` 设备码两次超时 | 授权页未在时限内完成确认 | 改用系统凭据管理器已有凭据；token 仅驻留内存 | `GET /user` 200 |
| 9 | 报告中文化名/路径写死，换机器不可复现 | 早期脚本硬编码上级目录 | `config.py` 支持 `SCL90_ANALYSIS_READY` / `SCL90_RAW_CSV` 环境变量 | 重新运行 `evaluate.py` 成功 |
| 10 | 逐人预测文件含可识别路径与 record_id | 调试期直接落盘原始字段 | 发布前脱敏；该文件与原始数据一起列入 `.gitignore` | 仓库内 `record_id` 命中数为 0 |

---

## 7. 测试与验证

### 7.1 单元测试（`pytest`，14 passed）

| 用例 | 覆盖的风险 |
|---|---|
| `test_r0_label_uses_three_component` | 标签三分量是否都被计入 |
| `test_group_split_keeps_identical_patterns_together` | 相同模式是否跨集合泄漏 |
| `test_group_split_is_roughly_stratified` | 分层比例是否失衡 |
| `test_answer_guard_rejects_unasked_access` | 回放是否可能偷看未答题 |
| `test_replay_never_asks_same_item_twice_on_a_path` | 重复提问 |
| `test_next_question_adapts_to_previous_answer` | 接口是否真的随答案改变 |
| `test_next_question_stops_at_leaf` | 是否在叶节点返回停止 |
| `test_bound_early_stop_positive_detected_early` | 早停规则是否与旧工程一致 |
| `test_bound_early_stop_all_zero_negative_only_after_factor_bounds_clear` | 阴性早停不能提前下结论 |
| `test_binary_metrics_confusion` | 指标实现 |
| `test_item_stats_quantiles` | 题量分位 |
| `test_label_versions_match_frozen_counts` | 三种标签口径计数 6,302 / 6,310 / 5,632 |
| `test_dedup_split_covers_unique_patterns_once` | 去重划分覆盖 13,280 |
| `test_stability_summary_paired_ci` | 配对差 CI 汇总 |

运行：`python -m pytest -q` → `14 passed`。

### 7.2 端到端验证

- `train.py`：120 组超参 + 阈值扫描，产出 `train_config.json`；选型结果 depth=10 / leaf=10 / balanced / threshold=0.4445。
- `evaluate.py`：三套划分 × 四类方法，约 30 秒完成，生成 `results.csv`、图表与报告。
- `scripts/stability.py`：10 种子 × 3 划分 × 3 标签口径，实跑 100 行，输出 `stability_runs.csv` / `stability_summary.csv`。
- 接口抽查：取测试集真实记录，用 `next_question` 逐题驱动，得到的路径与 `test_predictions.csv` 中该记录的 `items/answers` 完全一致。
- 数据完整性：全程只读 `analysis_ready.csv`，运行前后 SHA256 不变（`0889d014…`）。

### 7.3 反作弊检查

- 超参与阈值从未用测试集选择；`train_config.json` 记录 `threshold_source=validation split`。
- 全判阳性的退化策略被单独排除：所有方法都报告特异度与 MCC，B1/B2/C 的特异度均在 80% 以上。
- 动态树与固定短表使用同一划分、同一标签、同一指标函数。

---

## 8. 性能与资源

| 环节 | 规模 | 实测耗时 |
|---|---|---|
| 数据审计 | 14,371 × 90 | 约 10 秒 |
| 训练（网格 + 阈值 + 重拟合） | 120 组超参 | 约 1 分钟 |
| 评估（三划分 × 全部方法） | 2,155 条测试 × 8.6 步 | 约 30 秒 |
| 稳健性（100 次拟合/评估） | 10 种子 × 10 组 | 5–10 分钟 |
| 单次回放 | 1 条记录 | 亚毫秒级 |

内存峰值低于 1 GB；不需要 GPU；全部计算在单机完成。

---

## 9. 复现步骤

```bash
python -m pip install -r requirements.txt
python scripts/audit_data.py     # 重新生成 data_audit.md
python train.py                  # 产出 model/
python evaluate.py               # 产出 results.csv、图表、报告
python scripts/stability.py      # 产出 outputs/stability_*.csv（报告 §15）
python -m pytest -q              # 14 passed
```

顺序约束：`evaluate.py` 依赖 `model/`；`scripts/stability.py` 独立，仅读数据；报告 §15 读取 `stability_summary.csv`，缺失时写"未运行"。

输入路径默认指向上级工程，可用环境变量覆盖：

```bash
export SCL90_ANALYSIS_READY=/path/to/analysis_ready.csv
export SCL90_RAW_CSV=/path/to/Data_collegestudent.csv
```

---

## 10. 交付物与仓库

- 仓库：<https://github.com/Lzq061122/scl90-dynamic-selection>（private，`main`）
- 内容：`src/`、`scripts/`、`tests/`、`train.py`、`evaluate.py`、`model/`、聚合结果与图、`data_audit.md`、实验报告、本开发报告、`README.md`、`requirements.txt`
- 未发布：原始答卷、`analysis_ready.csv`、`errors.csv`（含姓名）、`test_predictions.csv`（逐人）、`splits_*.csv`（可反推个人分数）
- 许可证：未附。代码与数据的使用范围由作者另行决定，默认保留所有权利。

---

## 11. 已知限制

1. **没有外部验证集**。所有结论都建立在这 14,371 份答卷的同分布划分上，跨机构、跨年代的泛化未知。
2. **动态树的首题固定**。根节点恒为 Q28，个体化从第二题开始；因此它更接近"有分支的短表"而非完全个性化。
3. **重复样本的影响只做了隔离，没有做加权**。全零组整体在训练集，测试集无重复模式，这会让测试指标偏保守（不含重复提交的乐观偏差），但没有量化"若按真实提交分布抽样"的差异。
4. **阈值与超参只按平衡准确率优化**。若临床更看重灵敏度，需要重新设定目标函数并重跑。
5. **单机、无 CI**。测试与报告生成靠手动执行；换机器或升级 sklearn 后数值可能有微小漂移。
6. **发布通道非标准**。`git push` 在当前网络不可用，远端由 API 构建；本地与远端内容一致但提交历史不同。

---

## 12. 后续开发建议

- **优先级 1：外部样本验证**。拿到另一批完整答卷后，冻结当前模型直接评估，不做任何调参。这是判断"是否值得继续"的唯一硬证据。
- **优先级 2：把"停止"从叶节点解耦**。当前只能在叶节点停；若引入"置信度足够即停"，需要单独标定停止阈值并防止过早停。
- **优先级 3：固定短表的上限探测**。B1 K=10–20 的曲线尚未饱和，先把静态短表做到最优，再谈动态增益，否则容易把"静态方案没调好"误读成"动态有效"。
- **不建议**在外部验证之前投入强化学习：当前证据只支持"动态与静态在 1 个百分点内相当"，RL 的状态空间与奖励设计缺乏可校准的基线。
