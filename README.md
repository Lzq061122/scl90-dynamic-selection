# SCL-90 总体阳性自适应测评研究

> **当前研究方向（Phase 3）：学习基于完整历史答卷的状态依赖选题与停止策略。** 不把 Q-learning 预设为必选算法；优先研究能否通过长期行动价值，在保持总体阳性召回率/特异度的前提下减少平均题量。详见 [最新研究目标](RESEARCH_OBJECTIVE.md) 和 [Phase 3 实验设计](research/phase3-sequential-policy-learning/EXPERIMENT_DESIGN.md)。

> 下文保留 **Phase 1 的历史 README 说明**，它描述第一轮决策树可行性验证，不代表最新研究目标。Phase 2—2.2 的实验也作为历史基线保留，尚无 Phase 3 模型训练结果。

## Phase 1：第一轮可行性验证

用一个决策树从历史完整答卷里学"下一题问什么"，在离线回放中模拟个体化动态选题，并与固定题序短表、确定性上下界早停做同划分、同标签、同指标的对照。

- 数据：14,371 份完整 SCL-90 答卷（0–4 编码，90 题），标签为既有冻结口径 R0。
- 约束：模型只看到题号与作答分数；不使用题目文本、九维度归属、IRT 参数或人工规则。
- 结论：动态机制可学、可回放、可解释，但在本数据上**没有优于固定短表**。详见 `SCL90_Dynamic_Selection_PoC_Report.md`。

## 环境

- Python 3.14（实测 3.14.7）
- pandas 3.0.6、numpy 2.5.2、scikit-learn 1.9.1、matplotlib 3.11.2、joblib 1.6.0、pytest 9.1.1

```bash
python -m pip install -r requirements.txt
```

## 目录

```
ml_dynamic_selection/
├── train.py                 # 调参、选阈值、重拟合、保存模型
├── evaluate.py              # 测试集回放、基线对照、图表、报告
├── results.csv              # 汇总结果（evaluate.py 生成）
├── data_audit.md            # 数据审计（scripts/audit_data.py 生成）
├── SCL90_Dynamic_Selection_PoC_Report.md
├── DEVELOPMENT_REPORT.md    # 开发报告：工程实现、关键决策、问题修复、测试与发布
├── scripts/audit_data.py、scripts/stability.py
├── src/scl90ml/             # config / data / splits / replay / metrics / tree_models / baselines / stability / report
├── tests/test_pipeline.py   # 标签、划分、回放安全、指标、稳定性汇总
├── model/                   # dynamic_tree.joblib、dynamic_tree_trainfit.joblib、fixed_order.json、train_config.json
└── outputs/                 # results.csv、tree_grid.csv、errors.csv、test_predictions.csv、path_stats.json、
                             # stability_runs.csv、stability_summary.csv、splits_*.csv、figures/
```

输入数据来自上一级工程，只读：

- `../phase1_audit/outputs/analysis_ready.csv`
- `../scl90-research/Data_collegestudent.csv`

## 运行

```bash
python scripts/audit_data.py   # 重新生成 data_audit.md（约 10 秒）
python train.py                # 120 组超参 + 阈值搜索，约 1 分钟
python evaluate.py             # 三套划分 + 基线 + 图表 + 报告，约 30 秒
python scripts/stability.py    # 10 种子 × 3 划分 × 3 标签口径（§15），约 5–10 分钟
python -m pytest -q            # 单元测试
```

顺序：`evaluate.py` 依赖 `model/`；`scripts/stability.py` 只读数据、独立写 `outputs/stability_*.csv`。
报告 §15 由 `evaluate.py` 读取 `outputs/stability_summary.csv` 生成，未运行稳定性脚本时会写明"未运行"。

## 方法要点

1. **标签**：`C1: ΣS>=70`、`C2: PST>43`、`C3: 任一主要因子均分>=1`，`Y = C1 or C2 or C3`。与既有工程逐位一致，未修改。
2. **划分**：以 90 题答案的 BLAKE2b 哈希为组，按标签分层逼近 70/15/15；同一模式绝不跨集合。另跑 `S2_random`（记录级随机，泄漏对照）与 `S3_dedup`（每模式取一条）。
3. **动态模型**：`DecisionTreeClassifier`，分裂节点即"提问该题"，按真实作答走分支，叶节点输出阳性概率。阈值在验证集选。运行时接口是 `replay.next_question(tree, answered)`：传入已问题目与分数，返回下一题或停止。
4. **回放安全**：`AnswerGuard` 只允许读已提问的题；同一路径重复出现的题只读缓存，不重复提问。
5. **对照**：完整 90 题（参考）、固定题序 + LR（K=5…90）、固定题序 + 树（同 K）、确定性上下界早停（自然序/平衡序）。
6. **选优规则（预先登记）**：验证平衡准确率不低于最优值 0.002 的配置中，取平均题量最少者。

## 结果文件

`results.csv` 每行一个（划分 × 方法 × 参数）组合，列为：

`split, method, params, threshold, n, positives, negatives, tp, fp, tn, fn, accuracy, sensitivity, specificity, ppv, npv, balanced_accuracy, mcc, auroc, brier, *_ci_low/high, items_mean, items_sd, items_median, items_p90, items_p95, items_min, items_max`

常用筛选：

```python
import pandas as pd
r = pd.read_csv("results.csv")
r[(r.split == "main") & (r.method == "C_dynamic_tree")]
```

## 运行时接口（逐题调用）

先让 `scl90ml` 可导入：在项目根执行 `set PYTHONPATH=src`（PowerShell 用 `$env:PYTHONPATH="src"`），或 `pip install -e .`。

```python
import joblib
from scl90ml.replay import next_question

tree = joblib.load("model/dynamic_tree.joblib")
answered = {}
while True:
    step = next_question(tree, answered)      # 只看 answered 里的题
    if step["next_item"] is None:
        print("阳性概率", step["proba"]); break
    q = step["next_item"]
    answered[q] = ask_participant(q)          # 外部负责真正提问
```

`next_question` 不会读取 `answered` 之外的任何题目；同一题在路径上重复出现时只从 `answered` 取值，不会重复提问。

## 注意事项

- `analysis_ready.csv` 中的 `total`、`gsi`、因子列为 1–5 编码；`*_3` 列才是 0–4 均分。标签计算统一用 0–4 的 `S1..S90`。
- 726 份全零答卷同属一个模式，分组划分下整体进入训练集；测试集没有全零记录。
- 模型、超参、阈值全部由训练集/验证集确定；测试集只用于报告与回放，未据此反调配置；报告数字全部由脚本写入，没有手工填写的单元格。
- 原始数据与既有工程未被修改；本目录可整体删除，不影响上级工程。

## Phase 2

第二轮（成本敏感的序贯选题与停止）在独立分支 `research/phase2-cost-sensitive-selection`
的 `phase2_cost_sensitive/` 下，入口看该目录的 `README.md`，结论看
`phase2_cost_sensitive/PHASE2_RESEARCH_REPORT.md`。

简要结论：动态选题没有跑赢固定排序；动态停止相对**强化后的贪心固定短表**只省约 1 题
（95%CI 跨 0），且召回 ≥95% 时完全不可行。第一轮的“动态比固定省一半题”主要来自固定
短表未被优化到位。
