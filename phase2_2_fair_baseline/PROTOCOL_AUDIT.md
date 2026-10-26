# Phase 2.1 固定短表实验的协议缺陷审计

本文件只记录「协议层」缺陷：哪些数据在什么阶段被用了几次。具体数字影响见
`p3_ablation.csv` 与 `PHASE2_2_RESEARCH_REPORT.md`。

审计对象：`phase2_1_stop_audit/`（P4 公平化固定短表）与它所依赖的
`phase2_cost_sensitive/src/p2/baselines.py`。

## 判定标准

一个「公平」的固定短表比较必须满足三条：

1. **题序**只由训练数据决定。任何用验证集挑出来的题序，都会让固定表在验证集上偏乐观。
2. **最终模型**只用训练数据拟合。用验证集拟合，等于把评估集让给了基线一部分。
3. **K 与阈值**只用验证集选一次，且验证集不得再参与拟合。

动态基线（Phase 2 的 D）在三条上都满足：模型与关联表在 `X_tr` 上拟合，题序是运行时按信息增益选的，停止参数只在 val 上扫描。固定基线只要有一条不满足，两者就不可比。

## 缺陷 1：最终固定模型只用验证集拟合（问题 A）

`phase2_1_stop_audit/scripts/run_p4_fair_fixed.py:112`

```python
model = fit_fixed_lr(X_va, y_va, order, best["k"], 0)
```

- 拟合样本：val，约 2,156 份（10 种子的 15%）。
- 动态模型拟合样本：`X_tr`，约 10,060 份（70%）。
- 结论：固定表在「样本量只有动态模型 21%」的条件下与动态模型比题数。这是不对称比较，且方向有利于「固定表需要更多题」这一结论。

## 缺陷 2：10 个种子复用同一个题序（问题 B）

`run_p4_fair_fixed.py:62`

```python
order = [int(x) for x in np.load(PHASE2_OUTPUT / "ext_cache_20261021_R0.npz")["order_auc"]]
```

`order` 在 seed 循环之外生成，循环内不再重算。因此 10 个种子的 train/val/test 划分不同，但固定表的 40 题顺序完全相同，都来自种子 20261021 的 `X_tr`。

后果：
- 对种子 20261021，题序与划分匹配；对其余 9 个种子，题序是用另一份训练集选的，属于跨划分泄漏。
- 题序的方差被人为抹掉：10 次重复不再是 10 次独立实验，而是「同一题序 × 10 个划分」。
- 报告里的标准差低估了真实不确定性。

## 缺陷 3：L1 题序在验证集上选 C

`phase2_cost_sensitive/src/p2/baselines.py:99-121` 的 `l1_order(X_tr, y_tr, X_val, y_val)`
在 `C ∈ C_GRID` 上逐个用 **outer val** 评分，选最优 C 后再按 `|coef|` 排序。

调用点：
- `phase2_cost_sensitive/src/p2/robustness.py:75`
- `phase2_cost_sensitive/src/p2/extensions.py:101`

于是 `order_l1` 以及由它构造的固定 l1 轨迹（`FS_*`）都含有 val 信息。Phase 2.1 的 P4 没有直接用 l1 序，但 Phase 2 的「固定 l1」基线与本轮的 B2 都用这条路径，属于同一类泄漏。

## 缺陷 4：贪心题序在验证集上做前向选择

`phase2_cost_sensitive/src/p2/baselines.py:68-96` 的
`greedy_forward_order(X_tr, y_tr, X_val, y_val)`
每一步都在 **outer val** 上评估平衡准确率，选出下一题。

Phase 2 随后又在**同一份 val** 上选 K 与阈值（`robustness.py` 的 `sweep_stop`）。同一位验证集被用了两次：一次选题序，一次选停止参数。这会让 G 基线的题序与超参都向 val 过拟合，再在 test 上报告，属于选择性偏差。

## 缺陷 5：验证集被使用三次

在 P4 内部，同一位 val 的用途是：

| 步骤 | 代码位置 | 用途 |
|---|---|---|
| 1 | `run_p4_fair_fixed.py:85-92` | 5 折 OOF，选 K 与 thr |
| 2 | `run_p4_fair_fixed.py:112` | 重新拟合最终模型 |
| 3（间接） | 缺陷 2 的题序 | 由种子 20261021 的 `X_tr` 生成，但对其他种子等于外部信息 |

第 3 条只影响 9 个种子，但第 1、2 条对每个种子都成立：先用 val 的 OOF 预测选超参，再用整份 val 重训，等于把 val 的标签信息通过模型参数带回 val 自身，再在 test 上评估。

## 与动态基线的不对称汇总

| 环节 | 动态 D（Phase 2） | 固定表（Phase 2.1 P4） |
|---|---|---|
| 模型拟合数据 | train（70%，10,060） | val（15%，2,156） |
| 题序来源 | 运行时信息增益 | 跨种子复用的 `order_auc` |
| 题序是否用 val | 否 | 是（缺陷 2 对 9 个种子） |
| K / thr 选择 | val 一次 | val 内 OOF 一次 |
| val 是否参与拟合 | 否 | 是（缺陷 1） |

因此 Phase 2.1 的「固定表 95% 召回需约 28.33 题」不能直接与动态基线的题数比较，也不能作为「固定表更费题」的证据。

## 本轮修法

见 `EXPERIMENT_SPEC.md` 第 3、4、8 节。要点：

- 题序全部 train-only：AUC 序、L1 序（C 用 train 内 5 折 CV）、greedy 序（train 内 80/20 inner split）。
- 最终固定模型只用 train 拟合。
- val 只选 K/thr/停止参数，选定后不再参与拟合。
- test 只评估一次。
- 每个种子独立生成题序。

## 复刻校验

`run_ablation.py` 的 A0 变体按上述旧协议逐行复刻，必须与
`phase2_1_stop_audit/outputs/p4_fair_fixed.csv` 在相同 `(seed, target)` 上一致。
若不一致，先修 A0，再谈归因。
