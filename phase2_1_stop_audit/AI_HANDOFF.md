# AI HANDOFF — SCL-90 动态选题（Phase 2.1 完成态）

> 本文件写给**接续此项目的外部 AI**。目标：只读本文件即可定位代码、数据、结论与约束，不需要重新推导 Phase 1/2 的历史。
> 所有数字均为本地真实运行结果，可在 `phase2_1_stop_audit/outputs/` 的对应 CSV 中逐行核验。未标注来源的数字视为不可信。

---

## 0. 阅读顺序

1. 本文件（状态与约束）
2. `phase2_1_stop_audit/PHASE2_1_RESEARCH_REPORT.md`（完整论证与七问回答）
3. `phase2_1_stop_audit/DEVELOPMENT_VERIFICATION.md`（测试与验收记录）
4. 需要动代码时：`phase2_1_stop_audit/src/p21/stop_semantics.py`（唯一权威停止语义）

---

## 1. 仓库与版本控制

| 项 | 值 |
|---|---|
| 本地根目录 | `E:\lzq的文件\大学\03_竞赛与项目\心理组\scl90-dynamic-selection` |
| 远程仓库 | https://github.com/Lzq061122/scl90-dynamic-selection |
| 当前分支 | `research/phase2-1-stop-policy-audit` |
| 远程分支页 | https://github.com/Lzq061122/scl90-dynamic-selection/tree/research/phase2-1-stop-policy-audit |
| 基线分支 | `research/phase2-cost-sensitive-selection`（Phase 2 成果，**不要改**） |
| `main` | 未合并任何 research 分支，**不要直接改 main** |
| 已推送提交 | `344040f`（实验与代码）、`707b529`（报告修订） |
| 创建 PR | https://github.com/Lzq061122/scl90-dynamic-selection/pull/new/research/phase2-1-stop-policy-audit |

推送时刻的远程校验：`git ls-remote --heads origin research/phase2-1-stop-policy-audit` → `707b529c76e5f02210ccb0f239d02f667f276ffc`，与本地 `HEAD` 一致。若你看到的 HEAD 比它新，说明有人在你之前继续提交，先 `git pull --ff-only`。

提交信息语言为英文，**不加 AI 署名或 co-author 行**（项目硬要求）。

---

## 2. 项目一句话与当前结论

这是一个 SCL-90（90 题心理症状自评）的**动态选题**研究：每答一题后用部分作答模型预测阳性概率，再决定下一题问什么、何时停止，目标是在尽量少的题数下达到给定召回率。

Phase 2.1 的结论：

1. Phase 2 的停止实现有真实缺陷，但**没有污染**已报告的主结论。
2. 关闭提前判阴**不能**达到 95% 召回。
3. 概率校准**不能**改善过早停止，反而增加题量。
4. 修正静态基线选参协议后，**动态选题相对固定题序仍无显著优势**（平衡准确率配对 CI 跨 0）。
5. 下一阶段应转向固定短表 + 阈值校准 + 外部验证，停止动态选题调参。

---

## 3. 目录与关键文件

```
scl90-dynamic-selection/
├── src/scl90ml/                     # Phase 1 共享库（数据加载、切分、指标、固定基线）
├── phase1_audit/                    # Phase 1 审计成果（只读）
├── phase2_cost_sensitive/           # Phase 2 成果（只读，不覆盖）
│   ├── src/p2/                      # 旧停止实现、选题器、部分作答模型
│   ├── scripts/                     # train / evaluate / robustness / extensions
│   └── outputs/                     # 缓存（.npz/.joblib，未入库）
└── phase2_1_stop_audit/             # 本轮全部新增
    ├── src/p21/config.py            # 路径、种子、网格
    ├── src/p21/stop_semantics.py    # ★ 唯一权威停止语义
    ├── src/p21/policy_eval.py       # 四策略网格、约束选参、目标分类
    ├── scripts/                     # P0–P5 可执行脚本
    ├── tests/                       # 19 passed
    ├── outputs/                     # 本轮 16 个 CSV/JSON（已入库）
    └── PHASE2_1_RESEARCH_REPORT.md  # 技术报告
```

关键文件职责：

| 文件 | 职责 | 注意 |
|---|---|---|
| `phase2_1_stop_audit/src/p21/stop_semantics.py` | `StopRule`、`decide`、`apply_stop`、`legacy_decide`、`apply_stop_legacy`、`rule_from_dict` | **任何停止逻辑必须先改这里**，再改调用方；离线与逐步回放共用同一判定 |
| `phase2_1_stop_audit/src/p21/policy_eval.py` | `mode_grid`、`sweep_policy`、`select_constrained`、`evaluate_policy`、`classify_target` | 选参排序键必须与 Phase 2 一致：`(cost_mean, -recall, -specificity)` |
| `phase2_cost_sensitive/src/p2/stopping_policy.py` | Phase 2 旧实现 | 只读参考，**不要修**，修改会破坏可复现性；差异见 §6 |
| `phase2_cost_sensitive/src/p2/evaluation.py` | Phase 2 旧 `apply_stop` / `sweep_stop` | 只读参考 |
| `src/scl90ml/splits.py` | `stratified_group_split(y, groups, seed)` | 必须按 `pattern_hash` 分组，防同一作答复用于多个 split |

---

## 4. 环境与数据

| 项 | 值 |
|---|---|
| Python | 3.14.7 |
| numpy / pandas / scikit-learn | 2.5.2 / 3.0.6 / 1.9.1 |
| 数据 | `个人研究/scl90/phase1_audit/outputs/analysis_ready.csv`（14,371 × 90，5.2 MB） |
| 原始数据 | `个人研究/scl90/scl90-research/Data_collegestudent.csv`（仅作溯源，不要重新清洗） |
| 阳性率 | 6,302 / 14,371 = 43.85%（R0 口径） |

### ⚠️ 克隆仓库后你会缺三样东西

1. **数据 CSV 不入库**（`.gitignore` 含 `analysis_ready*.csv`、`Data_collegestudent*.csv`）。需要向用户索取，或用环境变量 `SCL90_ANALYSIS_READY` 指向它。
2. **轨迹缓存不入库**（`.gitignore` 含 `phase2_cost_sensitive/outputs/*.npz`）。P1–P5 全部依赖：
   - `traj_cache_20261021.npz`（`PS_va` / `PS_te`，20 步）
   - `rob_cache_{20261021,1..9}.npz`（`PS_va/PS_te/FS_va/FS_te`，20 步）
   - `ext_cache_{20261021,1,2}_{R0,R_inclusive,R_strict}.npz`（40 步，含 `order_l1/order_auc/X_tr/y_tr`）
3. **模型文件不入库**（`*.joblib`）。

重建顺序（在 `phase2_cost_sensitive/` 下执行，约数分钟）：

```
python scripts/train.py --seed 20261021
python scripts/evaluate.py --seed 20261021
python scripts/robustness.py --workers 6
python scripts/extensions.py --seeds 20261021,1,2 --workers 4
```

先确认 `python -c "from scl90ml.config import _locate_analysis_ready; print(_locate_analysis_ready())"` 能打印出 CSV 路径（它支持环境变量、相邻目录、上两级嵌套三种定位方式）。

---

## 5. 复现命令（有缓存时）

```
cd phase2_1_stop_audit
python -m pytest tests -q                      # 应为 19 passed
python scripts/audit_stop_consistency.py       # P0 全网格对拍
python scripts/audit_selection_replay.py       # P0 选参重放
python scripts/p0_replay_check.py              # P0 AnswerGuard 逐题回放
python scripts/run_p1_p2.py --cases all        # P1/P2 四策略
python scripts/run_p3_calibration.py           # P3 校准
python scripts/run_p4_fair_fixed.py            # P4 公平固定短表
python scripts/run_p5_robustness.py            # P5 稳健性与错误机制
python scripts/compare_p4_vs_dynamic.py        # P5 动态 vs 公平固定
```

全部脚本幂等，重跑会覆盖 `outputs/` 下对应 CSV。**不需要重跑 Phase 2 的任何脚本**，除非缓存丢失。

---

## 6. 权威停止语义（改代码前必读）

`apply_stop(PS, rule)` 的判定顺序，与 Phase 2 旧实现有两处**故意不同**：

1. **预算优先**：`n >= max_items` 先于早停判定。Phase 2 的 `StoppingRule.decide` 先判 `hi/lo`，预算点在越界时给出早停标签，与离线 `minimum(first, limit)` 矛盾。
2. **早停标签按触发侧判定**：`p <= lo` 停止即判 0、`p >= hi` 停止即判 1，不再用统一 `thr` 重判。Phase 2 的 `pred = PS[arange, cost] >= thr` 在 `thr <= lo` 时会把早停阴性样本判成阳性。

`StopRule` 的四模式（`mode ∈ {S0,S1,S2,S3}`）通过 `allow_positive` / `allow_negative` 布尔开关关闭动作，**不要**用 `hi=1.01`、`lo=-1.01` 这类有限数值模拟关闭。

已知边界：轨迹首列（0 题）概率恒为 `0.422914173115411`（模型全遮蔽先验）。因此 `lo >= 0.45` 会让所有样本 0 题早停。这是被显式保留的行为，标签按早停侧判定。

---

## 7. 已核验结论（附溯源）

### 7.1 95% 召回目标（20 步，10 种子）

来源：`outputs/p1_policy_summary_rob.csv`

| 选题 | 停止 | val 可行 | test 题量 | test 召回 | test 特异 | 达标种子 |
|---|---|---|---|---|---|---|
| 动态 | S0 | 0/10 | — | — | — | 0 |
| 动态 | S1 | 0/10 | — | — | — | 0 |
| 动态 | S2 | 0/10 | — | — | — | 0 |
| 动态 | S3 | 0/10 | — | — | — | 0 |
| 固定 | S0 | 10/10 | 17.50 | 94.88% | 88.88% | 4 |
| 固定 | S1 | 10/10 | 9.59 | 94.95% | 81.27% | 3 |
| 固定 | S2 | 8/10 | 14.97 | 94.58% | 88.62% | 2 |
| 固定 | S3 | 10/10 | 7.42 | 94.92% | 81.28% | 4 |
| 固定 | 内层 CV 短表 | 6/10 | 28.33 | 94.57% | 90.73% | 5 |

**不要把动态的四行读成"测试未达标"**——它们是"验证集找不到可行配置"（`val_infeasible`），根本不存在测试评估。

### 7.2 40 步、三标签口径（9 case）

来源：`outputs/p1_policy_summary_ext.csv`

- 95%：动态仅 S1 可行 2/9，测试召回 92.90%（`ext_20261021_R_strict`，hi=0.50/thr=0.30/max 40）与 93.55%（`ext_2_R_inclusive`，hi=0.65/thr=0.30/max 40）。
- 98%：动态 0 可行；固定仅 S1 有 1/9 达标。

### 7.3 90% 目标四策略（20 步，10 种子）

来源：`outputs/p1_policy_summary_rob.csv`

动态：S0 12.33 题 / 88.87% / 87.75%，S1 6.28 / 90.03% / 82.84%，S2 10.56 / 88.66% / 87.95%，S3 4.17 / 89.83% / 83.12%。
固定：S0 9.20 / 90.95% / 87.01%，S1 5.56 / 90.66% / 80.98%，S2 7.66 / 90.03% / 87.57%，S3 4.05 / 90.38% / 81.38%。

### 7.4 配对差异（10 种子，bootstrap 10,000 次）

来源：`outputs/p5_paired_ci.csv`、`outputs/p5_dynamic_vs_fair_fixed.csv`

| 对比 | 指标 | 差值 | 95%CI | 跨 0 |
|---|---|---|---|---|
| 动态 S3 − 固定 S3 | 题量 | +0.12 | −0.36 … +0.57 | 是 |
| 动态 S3 − 固定 S3 | 召回 | −0.55pp | −1.40 … +0.25 | 是 |
| 动态 S1 − 固定 S1 | 题量 | +0.72 | +0.05 … +1.38 | 否 |
| 动态 S3 − 公平固定短表 | 题量 | −2.63 | −3.94 … −1.26 | 否 |
| 动态 S3 − 公平固定短表 | 召回 | −1.76pp | −2.99 … −0.58 | 否 |
| 动态 S3 − 公平固定短表 | 平衡准确率 | −0.25pp | −1.27 … +0.74 | **是** |

**判据**：平衡准确率跨 0 即"动态方法无显著优势"成立；题量与召回各自显著但方向相反。

### 7.5 校准（`outputs/p3_calibration.csv`）

90% 目标 S3 题量：无校准 3.83 → Isotonic 4.75 → Platt 5.87；召回 89.3%–89.6% 基本不变。95%/98% 在三种校准下均 0/10 可行。

### 7.6 错误机制（`outputs/p5_error_mechanism.csv`、`p5_stop_timing.csv`）

主划分测试集 n=2,155，动态 S3 90%：召回 91.32%、特异 81.74%。
- FN 82 例：72 例（87.8%）三条阳性规则只过一条；78.0% 由提前判阴造成；平均总分 46.3、平均最高因子均分 1.218。
- FP 221 例：99.1% 由提前判阳造成；86.9% 只问 ≤3 题；平均 2.96 题（真阳性平均 2.15 题）。
- 停止时机：60.9% 在 ≤3 题内停止；阴性判定最早出现在第 3 题；仅 2.8% 用满 20 题。

### 7.7 全零答卷（`outputs/p5_zero_respondent.csv`）

726 份（5.05%）全部属于同一作答模式，整组落入训练集，测试集 0 份，指标变化 0.00pp。

### 7.8 P0 缺陷影响面（`outputs/p0_config_diff.csv`）

16,506 个配置中 2,536 个预测有差异（最大 2,156 样本，等于整个验证集），但 **cost 全部与旧实现一致**。10 种子选参重放新旧实现选出完全相同配置，测试指标逐位相同（90%：0.897566 / 0.898307，取决于阈值网格）。

---

## 8. 已撤回或改写的断言

| 原断言 | 状态 | 现行表述 |
|---|---|---|
| 校准可以缓解过早停止 | **撤回** | 实测题量上升、召回不变 |
| 0 题早停是无害边界情形 | **撤回** | 轨迹首列恒为 0.4229，`lo ≥ 0.45` 时全样本 0 题早停，旧语义下会整批翻转标签 |
| 离线评估与运行时一致 | 改写 | 仅在 `thr ∈ (lo, hi)` 时一致；越界配置对抗回放一致率 51.67% |
| 两套阈值网格结果相同 | 改写 | `evaluate.py:112`/`robustness.py:87` 未传 `thrs`，实际用 0.35–0.60；脚本常量是 0.30–0.70。两套都跑过，结论一致，但必须明写 |
| 固定短表 95% 需 11.40 题 | 改写 | 内层 CV 下需 28.33 题；11.40 是同一份 val 用两次的乐观值 |
| 动态选题没有价值 | 保留并加强 | 补配对 CI，不再只靠单点比较 |

---

## 9. 硬约束（违反即作废）

1. **不修改原始答卷**，不上传任何个人级数据（逐人作答、逐人预测、逐人概率序列都不入库）。
2. **不覆盖 Phase 1 / Phase 2 已归档成果**：`phase1_audit/`、`phase2_cost_sensitive/` 只读。
3. **不直接改 `main`**；新工作从当前分支拉出。
4. **不反复用测试集选模型**：任何选参只许在验证集上做，测试集只评估一次。
5. **不做前端、部署、强化学习**。
6. **提交不写 AI 署名**。
7. 缓存与模型不入库是既有约定，不要 `git add -f` 把它们塞进去。

---

## 10. 下一步可执行任务

按优先级，每项都给了验收条件。**不要在未确认的情况下自行扩大范围。**

### T1（高）固定短表的外部验证

- 做：把 28 题公平短表（`p4_fair_fixed.csv` 中 95% 目标选出的 K 与阈值）在独立数据集上评估，不改任何超参。
- 验收：报告外部数据上的召回 / 特异 / 题量，并与本轮 94.57% / 90.73% / 28.33 并列。

### T2（中）按因子分层的短表

- 做：FN 集中在"单因子高、总分低"（平均最高因子均分 1.218）。在固定短表中显式加入 10 个因子的关键题，而非依赖动态选题。
- 验收：在 90% 与 95% 目标下，与现短表比较召回，给出配对 CI。

### T3（中）停止规则的临床解释

- 做：S3 前 3 题判阳共 989 例，而全部 FP 中 86.9% 只问了 ≤3 题（`p5_stop_timing.csv`、`p5_error_mechanism.csv`）。评估是否必须设置 `min_items ≥ 2` 来延缓"1 题判阳"。
- 验收：给出 `min_items=0/1/2/3` 四档的题量—召回—特异曲线。

### T4（低）按答题步分层校准

- 做：当前校准器全局拟合；改为按已答题数分层拟合，看是否能降低题量。
- 验收：与 `p3_calibration.csv` 同协议对比，给出是否值得的结论（允许否定）。

### 不要再做

- 概率校准的进一步调参（已证无效）。
- 动态选题的超参搜索（四策略 × 三目标 × 两预算均已覆盖，配对 CI 全部不支持）。
- 98% 召回目标（所有方法 0 可行）。
- 修改 `phase2_cost_sensitive/` 里的旧代码来"修 bug"——缺陷已在新实现规避，改旧代码只会破坏可复现性。

---

## 11. 未解决问题

1. 轨迹只到 20/40 步，60/75/90 题下的 95% 可行性未测。
2. 固定短表题序只复用 `order_auc`，未尝试重造题序。
3. 达标种子计数（4/10、5/10）在 n=10 下只作方向性证据。
4. 单数据集，无外部验证——所有"95% 不可行"结论都限定在这 14,371 份答卷上。

---

## 12. 文档分工

| 文件 | 给谁 | 内容 |
|---|---|---|
| `AI_HANDOFF.md`（本文件） | 接续的 AI | 状态、路径、约束、下一步 |
| `PHASE2_1_RESEARCH_REPORT.md` | 人 | 完整论证、七问回答、局限 |
| `DEVELOPMENT_VERIFICATION.md` | 人 / AI | 测试清单、各阶段验收条件、修复记录 |
