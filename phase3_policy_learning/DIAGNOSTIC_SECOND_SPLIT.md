# 第二划分稳定性检查（seed 20261031）

本文件记录一次**预先冻结的内部稳定性检查**，不是外部验证，不是正式多折，
也不构成新的人群样本。

## 1. 冻结条件（运行前确定，事后不改）

- 划分 seed `20261031`（第一划分 `20261030` 保持不动），`workpoint=primary`（召回 0.95 / 特异 0.80）。
- 模型训练 seed `20261101`、遮蔽 seed `20261102`，其余模型与遮蔽参数沿用原配置。
- 256 行、预算 40 题、不扫 secondary/dev、不调 λ、不改 q。
- 15 条策略、五条主比较（`fixed_auc` / `fixed_l1` / `fixed_greedy` / `eig` / `dynamic_greedy`），
  其余十条仅作辅助。
- 主比较方向事前固定为 `eig − fixed_auc`。
- 额度：episode ≤ 5000、ASK ≤ 200000、前缀揭示 ≤ 200000、整次外层 7200 s。
- 每方法在新 inner 上用同一 80 组网格重新选工作点，新 outer 只评分，不反调。

## 2. 运行前准备

逐人证据由 run 自带（`--evidence-dir`）：模型在唯一一次拟合后立刻落盘，
划分/题序/停止器在策略运行前落盘，逐人行按方法追加。本次没有取证重训。

## 3. q 预检（新 fit 列联表 + 新 inner 固定抽样）

1,536 probe / 1,164 个唯一状态 / 256 位受测者 / `independent_units="subject"`；
HGB.fit = 0，列联表与探针 seed 均为 `20261031`，墙钟 1.5 s（配额 300 s）。
（第一划分那次是 1,163 个唯一状态；两个数字分属不同划分，不可混引。
唯一状态数也不改变 1,536 条记录来自 256 人的独立性边界。）

| 指标 | q | fit 边际基线 | 配对差 |
| --- | --- | --- | --- |
| log loss | 0.7680 | 0.9318 | −0.1638 |
| Brier | 0.4100 | 0.4870 | −0.0770 |

按题数分层 log loss：n=0 .8618、1 .7930、5 .7948、10 .6920、20 .7765、40 .6901。
稀有层 161 条 log loss 2.4862（真值概率低 + clip），其余 1,375 条 0.5668。

两项指标都优于边际基线，未出现非法或非有限概率，**主 run 放行**。

## 4. 资源与完成状态

外层 `run_bounded` 2998.06 s（上限 7200），脚本自报 2996.47 s。
`stopped_by=completed`、`complete=true`、partial 0。

| 项目 | 值 |
| --- | --- |
| 受测者（抽样/执行） | 256 / 256 |
| episodes | 2,560（10 方法 × 256） |
| 环境 ASK | 32,191 |
| 前缀揭示 | 138,240（上限 200,000） |
| 强序 LR 拟合 | 2,841（= 上界；L1 21 次 0.89 s，Greedy 2,820 次 14.19 s，合计 15.22 s） |
| 模型 | `model_params_hash=5fbd5a9f…fcf9`（与第一划分不同，属预期） |
| 题序指纹 | `5c79e207…1b69` |

## 5. 五条主比较（新 outer，256 例）

先看**可行性**，这是本轮最重要的结果：

| 主方法 | inner 可行配置（共 80） | 新 outer |
| --- | --- | --- |
| `fixed_auc` | 19 | 8.67 题，召回 .9492，特异 .7609 |
| `fixed_l1` | 20 | 10.97 题，召回 .9492，特异 .8841 |
| `fixed_greedy` | 31 | 6.11 题，召回 .9492，特异 .7971 |
| `eig` | **0（infeasible）** | — |
| `dynamic_greedy` | **0（infeasible）** | — |

`fixed_asc`、`fixed_balanced`、`fixed_desc` 在同一工作点上也不可行（各 0 个可行配置）。
三条可行主方法的 outer 召回都是 112/118 = .9492，略低于 .95 门槛；
inner 上它们分别选到 .9750 / .9500 / .9583。

TP/FN/TN/FP：`fixed_auc` 112/6/105/33、`fixed_l1` 112/6/122/16、`fixed_greedy` 112/6/110/28。

辅助方法：`fixedK_10/20/30/40` 固定 10/20/30/40 题（召回 .8051/.8220/.8729/.8898，
特异 .7754/.7971/.8478/.8623）；`all_positive` 召回 1、特异 0；`all_negative` 反之；
`all_ask_r0` 90 题、召回 1、特异 1。

## 6. 与第一划分的关系

两个划分来自同一份 14,371 份答卷，**不是两个人群**。

- 全体 13,280 个作答模式组、13,168 个单例组、最大组 726 人（即全零答卷）；
  726 个全零行全部落在 fit 分区，两个划分的 inner 与 eval 都不含全零行。
- fit 8,551 / inner 1,509 / eval 2,156（两次划分块大小相同）。
- 第二 eval 与第一 eval 重叠 **8 人**、与第一 fit 重叠 **135 人**、与第一 inner 重叠 **28 人**；
  两个 fit 之间重叠 5,350 人。
- 第二 eval 的 256 人**全部**是单例组，与第一划分一样，组级 bootstrap 仍退化为个体级。
- **R0 规则阳性比例**（不是临床患病率，R0 只是完整问卷规则下的代理标签）：
  第二 eval .4609，第一 eval .4688。

因此两次 256 行不能相加成 512 个独立受测者；两表并列，不做 n=2 的统计检验。

## 7. 配对区间

`eig` 在新 inner 上不可行，按裁定配对差标 **NA**，本轮**不生成**配对区间，
也不改阈值或降低目标使其可比。`paired_input.json` 未生成（导出器只在两方法都有完整
逐人行时才写），已确认目录中只有 `model.pkl`、`meta.json`、`per_person.jsonl`（2,560 行）
与 `summary.json`。

## 8. 结论边界

- **联合可行性不稳定**：第一划分 `eig` 可行、`dynamic_greedy` 不可行；第二划分两人都不可行，
  连 `fixed_asc` 也不可行。同一个 0.95/0.80 工作点在不同划分上给出不同的可行集合，
  这说明「谁能同时满足召回与特异」本身依赖划分，不能把某一划分的可行集合当作系统配置。
- 三条可行主方法在 outer 上的召回都停在 .9492，与门槛同量级但略低；
  `fixed_l1` 特异最高（.8841）。**这不能表述为「方向与第一划分一致」**：第一划分三者中
  特异最高的是 `fixed_greedy`（.8750），`fixed_l1` 为 .8309，`fixed_auc` 为 .7721。
  召回维度在第二划分三者并列，无法复现第一划分「`fixed_auc` 召回最高」的顺序。
- 因此本轮只提供稳定性线索：**尚未证明任何方法优越**，也没有证明两者等效。
  区间缺失是原因之一（`eig` 不可行），样本规模小是另一原因。
- 下一步优先级应按裁定讨论任务约束、外部数据与是否值得长期价值最小试验，
  不自动跑第三 seed、十 seed 或 512 扩样。secondary、多折、RL/DQN、部署均未授权。

## 9. 复现命令

```bash
python phase3_policy_learning/scripts/run_bounded.py --timeout 7200 \
  --out phase3_policy_learning/outputs/second-split/bound.json -- \
  python phase3_policy_learning/scripts/smoke_baselines.py \
    --data <analysis_ready.csv> --seed 20261031 --workpoint primary \
    --max-subjects 256 --max-episodes 5000 \
    --max-asks 200000 --max-predictions 200000 --wall-seconds 7200 \
    --expect-sha256 0889d014bc969eb8030ff4c30fa3088c304d402c7e8426a20db9f89929ea1f0c \
    --evidence-dir phase3_policy_learning/outputs/second-split/evidence \
    --out phase3_policy_learning/outputs/second-split/report.json \
    --csv phase3_policy_learning/outputs/second-split/results.csv
```

执行提交为 `720eb35`（证据导出开关加入后）。`outputs/` 不进仓库，
模型、逐人行与索引属于本地私有产物。
