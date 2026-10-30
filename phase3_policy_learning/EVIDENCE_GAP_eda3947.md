# 配对区间分析：产物核对、事实边界与证据收集方案

对应裁定 `phase3_policy_learning/reviews/REVIEW_eda3947_PAIRED_SCOPE.md`（提交 `bb4c45e`）。
本单**没有运行真实配对分析**，原因见第 2 节：原冻结运行没有留下逐人证据，也没有可加载模型。

## 1. 原运行目录核对（只读，未改动任何文件）

目录 `phase3_policy_learning/outputs/smoke-1e338b9/`（本地私有，`.gitignore` 忽略）：

| 文件 | 字节 | SHA256 |
| --- | --- | --- |
| `report.json` | 178,750 | `f3c1b542c15200615f005cac9353734deaf2c7110fbbe622e6cc608213f00012` |
| `results.csv` | 2,443 | `9ff9c31d85a194e20d72da037c95073942dcf3e6cb65fdf157ee660a2ddd97d3` |
| `bound.json` | 1,134 | `24b498df1c060b44a2b4d883b5f29a789e8ba8354513eda6c27c489a0a980172` |
| `bound.prestart-import-failure.json` | 1,788 | `46daf7e30fe9c3055d72cce5115baef9badd0ea277f19aaddc430ecd5194a157` |

q 诊断目录 `outputs/qdiag-1e338b9/`：`report.json` 35,586 字节
`da2cdab7b6c1b023431470367ab654e718bc864f09a6484935ea0793d2688443`、`bound.json` 787 字节
`b28d2c9b7817104ec080428b005c3cbb7ffd23a43f518eba5586511aa5a974fe`。

结构与内容核对：

- `report.json` 顶层键只有 `calibration` / `config` / `diagnostics` / `limits` / `manifest` /
  `results` / `split` / `stop_selection` / `test_partition_used`。
- `results` 每条策略一个聚合对象，字段是一组标量与 `stop_reasons` 计数；
  **没有** 逐人 `prediction`、`asks`、`items`、`values` 数组。
- `results.csv` 共 13 行（表头 + 12 条策略），每策略一行聚合。
- 目录内没有 `.pkl`、`.npy`、`.npz`、模型文件或前缀概率缓存。
- `scripts/smoke_baselines.py` 只调用 `write_json(report)` 与 `to_csv`，没有调用
  `p3.cache.save_model`；`save_model` 只在 `src/p3/cache.py` 内定义与导出，
  **没有任何脚本调用它**。

## 2. 事实边界（按裁定第 4 节的四条逐一判定）

| 判定项 | 实测 | 结论 |
| --- | --- | --- |
| 已有逐人向量（两方法 ID 对齐） | 无 | 不可直接 bootstrap |
| 只有冻结的逐人前缀/路径 | 无（`calibration` 只存分层聚合，不含逐人概率） | 不可零训练复算 |
| 只有冻结模型 + 两条原题序/策略参数 | 模型未持久化，`model_params_hash` 只是哈希不是可加载对象 | 不可取证回放 |
| 均未保存 | **是本轮情形** | 交付缺口 |

因此按裁定原文：**「聚合不足以生成配对区间」**。模型哈希不能替代模型，聚合表不能反推逐人配对。

需要说明的一点：逐人向量在一次运行中**曾在进程内存里存在**——`_simulate_sequential` 会返回
`run` 里的 `predictions`/`asks`/`rewards` 数组，`_summarise` 消费它们后只输出聚合，
`run_smoke` 最终返回的也是聚合，CLI 再只写 JSON/CSV。所以缺口的位置是"汇总后没有导出"，
不是"从未计算过"。这不改变结论：没有落盘证据就无法事后配对。

## 3. 证据收集方案（仅提方案，本单不执行）

### 3.1 前提

- 代码用 `83f6832`（原运行的实际执行字节），不改任何 workpoint、seed、q、p(s)、预算。
- 允许新增一个**只读导出**开关，不改变已有默认输出，也不改变任何算法路径。
- 不需要重新拟合也能补逐人证据的前提不成立（模型未持久化），因此本节必须包含一次
  "按冻结条件重放"的取证运行；这一点须由裁定方单独确认是否放行。

### 3.2 冻结与校验

- `HGB.fit` 必须是 1 次（与主对照相同：fit 8,551 行、seed 20261101、`max_iter=300`、
  `mask` 配置不变），完成后必须核对 `model_params_hash == 94166ad1…0aa6`；
  不一致即停止，不靠调参对齐。
- 强题序必须复用冻结的 `order_fingerprint == cd867dd9…afced45`；不一致即停止。
- 停止器必须使用冻结工作点 `primary`（0.95/0.80）下已选定的 per-method 参数，
  不得重新选阈值（EIG 与 fixed_auc 各自的 `hi/lo/thr` 从原 `report.json` 的
  `stop_selection.per_method` 读取）。
- 评价集必须是原 256 人：由 `build_splits(X, y, seed=20261030)` 的 `outer_val` 索引
  与 `run_smoke` 内相同的抽样规则复现，并核对 `n=256`、阳性 120/阴性 136、
  两方法混淆矩阵分别等于 EIG `114/6/111/25`、fixed_auc `117/3/105/31`、
  总题数 1,431 / 1,405。

### 3.3 额度（按裁定第 5 节）

| 项 | 上限 |
| --- | --- |
| episode | ≤ 512（两方法 × 256） |
| 实际 ASK | ≤ 20,480 |
| 前缀预留 | ≤ 20,480 |
| 外层进程时限 | 900 s（`run_bounded.py`） |

目录：`phase3_policy_learning/outputs/evidence-replay-<执行SHA>/`，不覆盖原 run。
只导出完成这两条方法配对所需的最小字段：稳定 ID（本地）、模式组键（本地）、y、
两方法各自 `prediction` 与 `ask_count`、`complete`。

### 3.4 之后才允许的分析

1. 先逐项对拍原聚合（不一致则按执行环境协议核对产物哈希与执行路径，停止分析）。
2. 再跑**一次** 2,000 draw 的组级分层 bootstrap（seed 20261031，墙钟 ≤300 s），
   不因区间宽追加次数、不更换方法。

## 4. 本轮已交付的代码（不产生真实结论）

- `src/p3/paired.py`：证据读取与对齐校验（重复 `subject` 直接拒绝）、冻结聚合对拍、
  组级分层重采样（每层按原组数有放回抽、组内记录一起进出、组含多标签时退回全组并标注）、
  无效 draw（缺正/负例）单独计数且不填 0、个体级重采样只作敏感性、
  `draws_valid/draws_invalid` 与组大小分布如实报告。
- `scripts/paired_analysis.py`：`--evidence --out --draws --seed --expect-a --expect-b
  --individual-sensitivity --max-seconds`；对拍失败退出码 1 且不写结果；
  输出只含聚合、不写逐人行。
- 测试 14 项（`tests/test_paired.py` 12 + `tests/test_scripts.py` 2）覆盖：
  错位/重复 ID 拒绝、组作为抽样单位、常数差与全零差的已知结果、同 seed 确定性、
  缺类 draw 记无效、混合标签组不拆分且标注 `stratified=false`、
  个体级只作敏感性、输入文件哈希前后不变、聚合缺类时指标为 `NA` 而非 0。

工具本身在合成证据上验证过；**真实 2,000 draw 未运行**，因为第 2 节的前提不成立。

## 5. 结论边界

- 本单不产生任何关于 EIG 与 fixed_auc 差异的不确定性结论；点估计仍是
  EIG 召回 0.9500 / 特异 0.8162、fixed_auc 召回 0.9750 / 特异 0.7721，
  平均题数 5.59 / 5.49，属误判取舍而非全面更优。
- 不放行第二 seed、512 行、secondary、多折、RL。
- 不根据任何区间反调阈值、奖励或题序。
