# EXP-03 实验复现

研究问题、三指标前沿、消融和解释见 [研究报告](REPORT.md)。历史勘误见 [CORRECTIONS.md](CORRECTIONS.md)，下一阶段抽样及预设判据见 [EXP04.md](EXP04.md)。所有表均为群体汇总结果。

[研究报告 PDF（8 页）](REPORT.pdf) · [独立复现包 ZIP](EXP-03-repro.zip)。复现包对应研究提交 `126f1b3`。解压后从《阅读说明》开始，`SHA256SUMS.txt` 可用于核对包内的 97 个研究文件。

## 从公开结果核对

| 文件 | 读法 |
|---|---|
| `results/frozen_workpoints.csv`、`results/lock.json` | 选择集工作点、阈值、各档赢家及对照、模型与源码内容摘要 |
| `results/workpoints_test.csv` | 每个方法和目标各一行。items 为平均题数，tp/fn/tn/fp 为人数，boundary_fn 为临界阳性漏报人数。lower_* 为单侧精确二项下限；frozen_winner 标记选择集赢家 |
| `results/frontier_test.csv` | 三个识别指标越高越好，题量越低越好。分别在两条信息路线内计算非支配点，保留并列 |
| `results/paired_test.csv` | difference、low95、high95 是新方法减对照的配对差及区间。题量负值表示节省，三个率的差乘 100 为百分点 |
| `results/actions_test.csv`、`fixed_test.csv`、`risk_calibration_test.csv` | 候选动作损失与分歧、固定预算分类指标、按模型及判定方向分箱的预测/实际误判风险 |
| `results/subgroups_test.csv`、`stop_distribution_test.csv` | 错判和题量分层、逐题停止计数。小组保留分子分母；部分率按原协议留空 |
| `results/development_grid.csv.gz`、`results/iteration1/` | 全部 499,788 个最终开发配置及第一轮冻结记录 |
| `results/verification.json`、`simultaneous_sensitivity.csv` | 计数一致性、训练复现记录以及全部 468 个端点的同时下限 |
| `results/historical_*.csv`、`historical_recount.json`、`legacy_test.json` | 旧分母、特异度阈值迁移、候选池比较与旧工作点原样回放 |

## 本地复跑

复现环境为 Windows、CPython 3.14.7、单线程数值计算。自仓库根目录或复现包解压后的根目录运行。先解压到独立目录，脚本会在该副本的 `exp03_boundary/results` 写入该次结果。

```powershell
python -m pip install -r exp03_boundary/requirements.txt
python -m pytest -q exp03_boundary/test_protocol.py
```

上述 8 个测试使用合成答卷。它们覆盖确切翻转距离与独立整数规划对拍、规则证书、部分作答可见性、动态选题、停止边界、成本、配对与非支配比较。正式复跑需取得原始授权输入 `analysis_ready.csv`。SHA-256 为 `0889d014bc969eb8030ff4c30fa3088c304d402c7e8426a20db9f89929ea1f0c`。在原项目的标准相邻目录可直接定位源文件，在其他机器上设置变量指向同一文件。

```powershell
$env:SCL90_ANALYSIS_READY = 'D:\授权数据\analysis_ready.csv'
python exp03_boundary/run.py
```

脚本依次运行以下步骤，首次异常即退出。可用对应的单个 Python 脚本重跑一个阶段。

1. `train.py` 从 fit 学习分类器与候选路径，用 risk 学习风险模型。
2. `extend.py` 生成第二轮的潜在判定方向模型与规则取证策略。
3. `freeze.py` 从 value 学习选题，在 val 上生成全部工作点与锁文件。原始开发记录见 [PROTOCOL.md](PROTOCOL.md) 与 [ITERATION.md](ITERATION.md)。
4. `confirm.py` 检查锁文件列出的模型、代码和阈值，回放指定 test，生成性能、成本、亚组和配对结果。
5. `historical.py` 复算旧 val 并与已发布标量核对。`verify.py` 核对计数、冻结赢家、题量积分与同时下限。
6. `design04.py` 计算下一阶段独立受测者样本量。`figures.py` 从汇总表重画两张结果图；中文标注需可用的微软雅黑、思源黑体或黑体。

`private/` 由训练过程在本机生成。复现包附带静态题序、旧冻结参数、必要的历史模块与聚合表；原环境如有 R6 个体距离文件，将逐行与新算法核对，缺省时直接计算精确距离。首次实验在读取留出结果前进行了两次独立训练，已归档的 `verification.json` 记录开发工作点与固定预算表的文件摘要。跨平台或修改依赖时，先比较计数、题量和阈值；模型序列化与平台版本可改变文件摘要。
