# phase3_policy_learning

SCL-90 Phase3 的受约束回放环境与非 RL 验证层。**不训练 RL/DQN，不做正式多折或大规模搜索。**

本目录只新增代码，只读复用 `src/scl90ml/`、`phase2_1_stop_audit/src/p21/`、
`phase2_cost_sensitive/src/p2/`、`phase2_2_fair_baseline/src/p22/`，不修改历史代码、结果、
模型与报告。

## 1. 它做什么

1. `src/p3/env.py`：单份完整答卷上的部分可观察回放环境，动作只有 `ASK(j)` / `STOP_POS` / `STOP_NEG`，
   策略只能看到已揭示的题与 `mask`，看不到未答项、行号、模式哈希、真实标签或人口学。
2. `src/p3/stop.py`：共同停止器，沿用 p21 的 S3 语义（预算优先，`p >= hi` 判阳、`p <= lo` 判阴，
   等号进入对应分支），所有策略共用同一实例、同一预算与同一停止权利。
3. `src/p3/greedy.py`：真正动态的风险下降 Greedy，每步重算
   `L(s)=min(C_FN·p(s), C_FP·(1-p(s)))` 与
   `U(j|s)=L(s)-Σ_k q(k|s,j)·L(s⊕(j,k))-1`，并列取最小题号，`U ≤ 0` 不额外获得停止权。
4. `src/p3/eig.py`：期望信息增益选题，作为历史动态机制的对照，不改名、不混称风险下降。
5. `src/p3/split.py`：按答卷模式分组的 train/val/test 划分，并在 train 内再切 fit / inner-val。
   **split 先于 mask 与轨迹生成，外层 test 全程不读。**
6. `src/p3/exact.py`：2–8 题的独立递归最优解，用于合成环境对拍（`γ=1`，terminal bootstrap=0）。
7. `src/p3/model.py`：共同预测器（`HistGradientBoostingClassifier`），fit 分区内做**随机遮蔽训练**
   （`k ∈ {0,1,5,10,20,40}` 题可见，其余置缺失），未答任何题时统一返回 fit 集阳性率先验。
8. `src/p3/calibration.py`：Brier、log loss、可靠性分箱与按题数分层的校准诊断（含边际基线）。
9. `src/p3/stop_selection.py`：约束式停止器选参——同一 80 组网格下，每个方法在自己的
   inner-val 前缀矩阵上筛 `recall ≥ min_recall`、`specificity ≥ min_specificity`，
   再取最省题配置；无可行解报 `infeasible`，不静默放宽。
10. `src/p3/smoke.py`：受限真实烟测编排（固定序 / 固定 K / EIG / 动态 Greedy / 全阳 / 全阴 / 全答 R0），
    含 `Ledger` 额度账本：只 fit 一次、每策略执行前分配额度、`stopped_by ∈ {asks, episodes, wall, completed}`。

## 2. 契约摘要

- 状态 `s=(mask, values, N)`，未答为 `-1`，已答 0–4；`0 分` 与 `未答` 必须可区分。
- ASK 只揭示一题、收费 `c=1`；`N = B` 后 ASK 全部屏蔽，必须显式 STOP。
- 终止奖励：`-λ_FN·1[y=1,ŷ=0]/p_+ - λ_FP·1[y=0,ŷ=1]/p_-`，`p_±` 只从 fit 分区估计。
- 非法动作（越界 / 重复 / bool / 小数 / 字符串 / 预算耗尽 / terminal 之后再 step）抛 `ActionError`，
  不静默纠正，且不改变状态。
- R0 标签冻结：总分 ≥ 70，或正分题数 > 43，或任一主因子分数和 ≥ 该因子题数；附加 7 题只进总分与正分题数。
- 停止器工作点**按方法各自选择**（同一网格、同一约束），共享阈值只作消融对照；
  主方案 `min_items=0`，另报 `min_items=1` 敏感性。
- 额度口径分三类：`asks_used`（真实揭示）、`predicted_reveals`（选参与敏感性对照的前缀计算）、
  `reference_asks = 90 × 受测者数`（全答参考成本，不计入 `max_asks`）。

完整契约见 `SPEC.md`。

## 3. 运行

在仓库根目录（工作树 `scl90-phase3-dev`）执行：

```powershell
$env:PYTHONPATH="src;phase2_cost_sensitive/src;phase2_1_stop_audit/src;phase2_2_fair_baseline/src;phase3_policy_learning/src"
python -m pytest -q phase3_policy_learning/tests

python phase3_policy_learning/scripts/verify_environment.py --out phase3_policy_learning/outputs/synthetic

python phase3_policy_learning/scripts/audit_data.py --data "$env:SCL90_ANALYSIS_READY" --out phase3_policy_learning/outputs/audit

python phase3_policy_learning/scripts/smoke_baselines.py --data "$env:SCL90_ANALYSIS_READY" --seed 20261030 --max-subjects 512 --max-episodes 5000 --max-asks 200000 --wall-seconds 7200 --out phase3_policy_learning/outputs/smoke
```

`SCL90_ANALYSIS_READY` 必须显式指向 `analysis_ready.csv`；空路径不会自动搜索其他副本。
`audit_data.py` 支持 `--expect-sha256`，摘要不符会记为 `hard_failures` 并以退出码 1 结束。
`smoke_baselines.py` 同样支持 `--expect-sha256`（不符即退出码 1、不写报告），并在输出 JSON 的
`manifest` 里记录数据摘要/字节数/行数、解释器与依赖版本、`git_commit`。

## 4. 产物

- `outputs/audit.json`：行数/列数/schema、R0 双算法对拍、重复模式、四块划分摘要、文件 SHA256。
- `outputs/synthetic/env.json`：解释器、依赖版本、常量与数据可用性。
- `outputs/smoke.json` / `outputs/smoke.csv`：策略对照结果、停止阈值选择、额度使用与诊断。
- `outputs/` 已被 `.gitignore` 忽略，不进入提交。

## 5. 结论边界

- 机制层（环境、停止器、R0 对拍、分组划分、泄漏、精确解、混淆矩阵）由 `tests/` 覆盖，
  其中停止器与 p21 逐点对拍、R0 与 `scl90ml.data.compute_r0_labels` 逐位对拍。
- 真实层是**受限烟测**，证明管线在真实数据上可运行、上限与分区纪律被遵守，
  **不证明** Phase3 有学习收益。动态 Greedy 无收益不能推出长期无收益。
- 已知限制：首版真实烟测中共同预测器对「尚未回答任何题」的全缺失输入输出极低概率
  （`diagnostics.empty_state_probability` 远低于 `train_prior`），使自适应策略在第 0 题判阴。
  该问题已在本轮整改：fit 分区加入随机遮蔽训练，空状态统一回退 fit 先验；
  **但真实烟测未获授权重跑，因此旧结果不再代表当前实现**，也不据此宣称方法收益。
