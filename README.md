# SCL-90 动态选题：第一轮可行性验证

用决策树从历史完整答卷中学习"下一题问什么"，在离线回放中模拟个体化动态选题，并与固定题序短表、确定性上下界早停做同划分、同标签、同指标的对照。

- 数据：14,371 份完整 SCL-90 答卷（0–4 编码，90 题），标签为既有冻结口径 R0。
- 约束：模型只看到题号与作答分数；不使用题目文本、九维度归属、IRT 参数或人工规则。
- 结论：动态机制可学、可回放、可解释，但**没有优于固定短表**。10 个种子 × 3 种划分的重复实验中，没有一组支持动态方案稳定更优，其中 2 组固定短表显著略优（0.7–1.0 个百分点）。详见 `SCL90_Dynamic_Selection_PoC_Report.md`。

## 数据与隐私

本仓库**不包含任何个体答卷**。原始数据与逐人派生产物均不随仓库分发：

| 不在仓库中 | 原因 |
|---|---|
| `scl90-research/Data_collegestudent.csv` | 原始答卷，含个人作答 |
| `phase1_audit/outputs/analysis_ready.csv` | 清洗后逐人数据 |
| `outputs/errors.csv` | 逐人误判明细（含行号） |
| `outputs/test_predictions.csv` | 逐人选题路径与作答 |
| `outputs/splits_*.csv` | 划分明细（行号可回指原始数据） |

仓库内的 `results.csv`、`stability_summary.csv`、`path_stats.json` 等都是**聚合结果**：只有计数、比例、题号频率与匿名路径（`test-tp-1` 之类），不含可回指个体的标识。`path_stats.json` 中的样本路径已用匿名编号替代内部行号。

复现需要自备上述输入文件，并让 `scl90ml.config` 能找到它们。默认假定仓库位于 `scl90` 工程目录下（与 `phase1_audit/` 同级）；独立克隆时用环境变量指定：

```bash
export SCL90_ANALYSIS_READY=/path/to/analysis_ready.csv
export SCL90_RAW_CSV=/path/to/Data_collegestudent.csv   # 仅审计脚本需要
```

```powershell
$env:SCL90_ANALYSIS_READY = "D:\data\analysis_ready.csv"
$env:SCL90_RAW_CSV = "D:\data\Data_collegestudent.csv"
```

## 环境

- Python 3.14（实测 3.14.7）
- pandas 3.0.6、numpy 2.5.2、scikit-learn 1.9.1、scipy 1.18.1、matplotlib 3.11.2、joblib 1.6.0、pytest 9.1.1

```bash
python -m pip install -r requirements.txt
```

## 目录

```
scl90-dynamic-selection/
├── train.py                 # 调参、选阈值、重拟合、保存模型
├── evaluate.py              # 测试集回放、基线对照、图表、报告
├── requirements.txt
├── data_audit.md            # 数据审计（scripts/audit_data.py 生成）
├── SCL90_Dynamic_Selection_PoC_Report.md
├── scripts/
│   ├── audit_data.py        # 重新生成 data_audit.md
│   └── stability.py         # 多划分 × 多种子 × 多标签口径（报告 §15）
├── src/scl90ml/             # config / data / splits / replay / metrics /
│                            # tree_models / baselines / stability / report
├── tests/test_pipeline.py   # 标签、划分、回放安全、指标、稳定性汇总（14 个用例）
├── model/                   # dynamic_tree.joblib、dynamic_tree_trainfit.joblib、
│                            # fixed_order.json、train_config.json
└── outputs/                 # 聚合结果与图：results.csv、tree_grid.csv、path_stats.json、
                             # stability_summary.csv、figures/ 等
```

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
3. **动态模型**：`DecisionTreeClassifier`，分裂节点即"提问该题"，按真实作答走分支，叶节点输出阳性概率。阈值在验证集选。
4. **回放安全**：`AnswerGuard` 只允许读已提问的题；同一路径重复出现的题只读缓存，不重复提问。
5. **对照**：完整 90 题（参考）、固定题序 + LR（K=5…90）、固定题序 + 树（同 K）、确定性上下界早停（自然序/平衡序）。
6. **选优规则（预先登记）**：验证平衡准确率不低于最优值 0.002 的配置中，取平均题量最少者。

## 结果文件

`outputs/results.csv` 每行一个（划分 × 方法 × 参数）组合，列为：

`split, method, params, threshold, n, positives, negatives, tp, fp, tn, fn, accuracy, sensitivity, specificity, ppv, npv, balanced_accuracy, mcc, auroc, brier, *_ci_low/high, items_mean, items_sd, items_median, items_p90, items_p95, items_min, items_max`

常用筛选：

```python
import pandas as pd
r = pd.read_csv("outputs/results.csv")
r[(r.split == "main") & (r.method == "C_dynamic_tree")]
```

主要数字（主划分，测试集 2,155 人）：

| 方案 | 平均题量 | 平衡准确率 | 灵敏度 | 特异度 |
|---|---|---|---|---|
| 完整 90 题 | 90 | — | 1.000 | 1.000 |
| 动态树 | 8.64 | 0.888 | 0.894 | 0.881 |
| 固定 LR K=8 | 8 | 0.883 | 0.884 | 0.883 |
| 固定 LR K=10 | 10 | 0.897 | 0.890 | 0.903 |
| 固定树 K=8 | 8 | 0.868 | 0.865 | 0.871 |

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
- 本仓库未附许可证，默认保留所有权利；如需复用请先联系作者。
