# phase3_positive_heterogeneity — Phase 3-C（C0/C1）

**研究问题**：SCL-90 的多条件总体阳性判定（`C1 总分≥70 ∨ C2 PST>43 ∨ C3 因子均分≥1`）
是否导致不同阳性作答模式之间存在**系统性的识别难度差异**？如果存在，它是否值得
用新的风险感知序贯决策机制来解决？

**本轮只做 C0（问题是否存在）与 C1（问题从哪来），不实现新算法。**
结论：`CONDITIONAL GO`（详见 `RESEARCH_FEASIBILITY_REPORT.md`）。

---

## 结果速览

| 结论 | 数字 | 证据文件 |
|---|---|---|
| 历史 82 例漏报 / 72 例单条件阳性**可精确复现** | 15/15 项检查 PASS；冻结模型重放逐位一致 | `outputs/historical_fn_audit.csv` |
| 阳性内部分层稳定且量级大 | S1 召回 0.77–0.91（随方法）vs S3 0.98–1.00；24/24 组合方向一致 | `outputs/subgroup_metrics.csv` |
| 主种子风险差 / 风险比 | **13.8pp**（聚类 CI 10.4–17.1）/ **26.4**（9.2–62.0） | `outputs/subgroup_risk_comparison.csv` |
| 不是阈值距离造成的 | 匹配 429 对后 **12.1pp**，McNemar p=2.7e-10；4/5 裕度带 p<0.05 | `outputs/threshold_margin_analysis.csv` |
| 不是模型能力问题 | HGB/logit/ET 在 S1 上差 ≤1.4pp | `outputs/model_capability.csv` |
| 是信息覆盖问题 | 决定性因子覆盖率：EIG 30% vs 固定 L1 序 72%（K=10） | `outputs/selection_information_diagnostics.csv` |
| 继续提问（同策略）几乎无效 | ≤10 题内纠正率中位 **1.4%** | `outputs/oracle_continuation_diagnostic.csv` |
| 补问决定性因子（Oracle 上界）有效 | ≤10 题内纠正率 10–32% | 同上 |
| 常规重加权不足 | 4 种变体 S1 召回最高 0.873（<0.90） | `outputs/simple_mitigation_results.csv` |
| 固定 10 题 L1 短表已很强 | S1 召回 **0.899**，总体 0.946/0.818，4/4 种子联合达标 | `outputs/overall_metrics.csv` |

---

## 目录

```text
phase3_positive_heterogeneity/
├── EXPERIMENT_SPEC.md              预注册协议（口径、网格、H1–H4 门槛）
├── DATA_AND_PROTOCOL_AUDIT.md      仓库/数据/历史产物审计与不一致记录
├── C0_HETEROGENEITY_REPORT.md      C0：分组、可达性、历史复现、亚组性能、统计检验
├── C1_ERROR_MECHANISM_REPORT.md    C1：阈值距离、模型、选题、早停、简单缓解
├── RESEARCH_FEASIBILITY_REPORT.md  十个必答问题 + GO/NO-GO 裁决 + 下一步机制
├── DEVELOPMENT_VERIFICATION.md     环境、执行顺序、测试、偏离、未运行项
├── src/p3c/                        实现（config, data, groups, models, orders,
│                                   engine, metrics, pipeline）
├── scripts/                        可执行入口（见下）
├── tests/                          49 项测试
└── outputs/                        所有结果表、图与裁决 JSON
```

## 模块职责

| 模块 | 职责 |
|---|---|
| `config.py` | 冻结口径、路径、种子、网格、判定门槛；与 `scl90ml.config` 逐字对齐 |
| `data.py` | 只读加载、R0 分量、互斥分组、冻结划分的独立重实现 |
| `groups.py` | 可达性见证答卷、聚合组、重复模式影响 |
| `models.py` | 三个部分答卷模型族（HGB / 多项 logit / ExtraTrees），NaN 遮蔽训练 |
| `orders.py` | 固定题序（natural/L1/贪心/随机）与 EIG 动态选题 |
| `engine.py` | 批量锁步回放、p21 停止语义、提前停止反事实 |
| `metrics.py` | 亚组指标、Wilson/Newcombe/Katz 区间、Holm、聚类 bootstrap |
| `pipeline.py` | 方法定义、轨迹缓存、验证集选参、测试集评价 |

## 复现

```bash
# 0) 环境：Python 3.14 + numpy/pandas/scikit-learn/scipy/matplotlib（版本见 DEVELOPMENT_VERIFICATION.md）
# 1) 数据与划分只读核验
python phase3_positive_heterogeneity/scripts/run_audit.py
# 2) 测试（应输出 49 passed）
python -m pytest phase3_positive_heterogeneity/tests -q
# 3) C0（首次约 6 分钟；有轨迹缓存后约 1 分钟）
python phase3_positive_heterogeneity/scripts/run_c0.py
# 4) C1（约 12 分钟）
python phase3_positive_heterogeneity/scripts/run_c1.py
python phase3_positive_heterogeneity/scripts/run_c1_oracle.py
# 5) 图与裁决
python phase3_positive_heterogeneity/scripts/make_figures.py
python phase3_positive_heterogeneity/scripts/run_decision.py
```

可选参数：`run_c0.py --seeds 20261021 --methods eig_stop --skip-risk`（快速冒烟）。
所有脚本不依赖当前工作目录；数据路径在 `src/p3c/config.py`（或环境变量
`SCL90_ANALYSIS_READY` 由 `scl90ml.config` 支持）。

## 数据与合规

- 原始数据**只读**：`analysis_ready.csv`（SHA256 `0889d014…`，14,371×122）与
  `Data_collegestudent.csv`（`73a5aaa0…`）运行前后指纹一致。
- 历史阶段目录未被写入；本轮产物全部在本目录内。
- `outputs/sample_margins.csv`（逐样本派生指标）与 `outputs/cache/` 已在
  `.gitignore` 中排除，不进入版本库。
- 标签是**规则代理**，不等于临床诊断；所有结论为**内部探索性/内部验证**。

## 与历史阶段的关系

- 复用（只读）：`src/scl90ml/*`（R0、划分）、`phase2_cost_sensitive/outputs/*`
  （逐样本预测、概率轨迹、冻结模型）、`phase2_1_stop_audit/src/p21/stop_semantics.py`
  （停止语义基准）。
- 本轮新建：`src/p3c/*`（独立实现，含对拍测试）。
- EIG 选题器与 Phase 2 `p2.question_selector` **同构**，并用冻结模型验证到
  概率轨迹逐位一致；因此本轮的方法对照是"同一算法的可复现实现"，不是"新算法"。
