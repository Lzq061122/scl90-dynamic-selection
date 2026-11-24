# OUTPUT_CONVENTIONS —— 出表规范（一页，强制）

> 维护：env｜版本 v1（2026-11-24）｜依据：`evaluate.py` v1.1 + r-seq 42 项校验（5 FAIL 全修）
> 目的：三个人各自拼表时，**口径不会在表的层面上走样**。违反下面任何一条，那张表不得进 SUMMARY。
> 规范冲突时以 `RESEARCH_SPEC_ROUND2.md` 为准，本条登记进本目录 `deviations.md`。

---

## 1. 五条硬规则（一句话版）

| # | 规则 | 为什么 | 落到代码 |
|---|---|---|---|
| 1 | **任何含召回/特异度/AUC/PR-AUC 的表必须有 `info_scope` 列**（`answered_k` / `full90`）；`full90` 的行**单独出表**，不得与 `answered_k` 同列或同一条前沿/曲线 | 同一批 y 下"仅已答 K 题"AUC=0.6321 vs "完整 90 题"AUC=0.8580，字段完全相同无法分辨（C10a，与 EXP-01-R2 同类错误） | 指标函数传 `info_scope=`；出表后 `V.require_scope_column(df)`，分表用 `V.split_by_scope(df)` |
| 2 | **亚组汇总表必须有 `positives` 列**（阳性数），也必须有 `N`、`recall`、`group` | `worst_group_recall` 靠它设门槛，缺列会 `KeyError`；没有它"最差亚组"会被小样本组污染（C3c） | 直接用 `V.group_metrics(...)` 的输出，不要自己拼 |
| 3 | **报 p 值用 `p_value_recommended`（= McNemar 精确检验 p）+ 效应量 CI**；`p_boot_descriptive` 只能当描述，**不得单独下结论** | `p_boot_descriptive` 是"重抽样分布跨零比例×2"，分布不跨零时恒为 0，会被误读成极显著（C9e） | `cbp = V.cluster_bootstrap_paired(...)`；表列 `p_value_recommended` + `lo`/`hi` + `mcnemar_b/c` |
| 4 | **判"不可行"用 `degenerate`，不用 `feasible`** | `feasible` 现在恒与真实特异度一致；只有全判阴才达标的点会 `feasible=True, degenerate=True, recall=0`（C4d） | `thr = V.threshold_for_specificity(...)`；`thr["degenerate"]` 为真 → 标"不可行/退化点"，不得进前沿 |
| 5 | **不要用 `gate` 字段**，改用 `gate_recall`（按阳性数，召回/亚组用）或 `gate_records`（按记录数，AUC/特异度用） | 旧 `gate` 在 `binary_metrics` 按记录数、在 `group_metrics` 按阳性数，同名不同义（C9d） | 表头写 `gate_recall` / `gate_records`，不要出现裸 `gate` |

## 2. 其余必须项（不达标会被 Lead 打回）

- **报哈希必须连口径一起写**：同一文件在 Windows + pandas(`utf-8-sig`) + `Path.write_text` 下会同时有
  **三个都"正确"却不相等**的 sha256 —— `raw`（`sha256sum`，含 BOM/CRLF）、`no_bom`、`no_bom_lf`。
  报告里引用哈希时必须写明是哪一种（例：`sha256(raw)=4184a9e0…`），否则核验方会得出"文件被改"的错误结论
  （本轮真实发生过一次，见 `deviations.md` D21；`outputs/e/_hash_manifest.txt` 是现成范例）。

- **阈值来源必须可追溯**：正式表里的判定阈值/停止参数**只能在 `calib` 上定**，在 `val` 上报。
  任何 `metrics_at_specificity(threshold=None)` 出来的行带 `threshold_selected_in_sample=True`
  → **不得进主表**（只能进"开发期自检"附录）。
- **CI 的聚类单位**：一律 `clusters = post["pattern_hash"]`。记录级 i.i.d. bootstrap 的 CI 会窄约 40 倍，禁止使用。
- **样本量门槛**：`n≥300` 才下推断结论；`80≤n<300` 标"探索"；`n<80` 只报计数。
  亚组表请带 `gate_recall`（或 `gate_records`）+ `positives`，让读者一眼看出是哪一档。
- **等效性/无收益**：用 `V.delta_equivalence(point, lo, hi, 0.02)`，四态原样写
  （`superior` / `inferior` / `equivalent` / `inconclusive`）。**不得**把 `inconclusive` 写成"无收益"。
- **零分母**：`V.safe_ratio` 给 NaN。零挽回策略不得设分母造"每挽回一人的题量"。
- **隐私**：表里不得出现 `record_id` / `pattern_hash` / 90 题原始作答 / 逐人数组（含 JSON 里的 list 字段）。
  逐人轨迹只进 `outputs/_traces/`。
- **每个子实验目录必须有** `SUMMARY.md` + `deviations.md`；偏离本文任一条都要写进 `deviations.md`。

## 3. 表骨架（照抄列名，按需加列，不要改名）

```text
# 任何指标表（必须有前 4 列）
info_scope, method, K(或 L), subset, N, positives, recall, specificity, auc, pr_auc,
gate_recall, gate_records, recall_ci_low, recall_ci_high, ...
# full90 表单独成文件：*_full90.csv，且每行 info_scope=full90，usable_for_deployment=False

# 亚组表（必须有 group / N / positives / recall）
group, N, positives, recall, recall_ci_low, recall_ci_high, fnr, share_of_all_fn,
n_fn, gate_recall, gate_records, tests_reliable, info_scope

# 配对比较表（必须有 CI + McNemar p + info_scope）
method_a, method_b, metric, point, lo, hi, p_value_recommended, mcnemar_b, mcnemar_c,
n_boot, n_clusters, info_scope

# 工作点/前沿表
method, spec_target, threshold_from_calib, spec_eval, recall_eval, mean_items,
feasible, degenerate, info_scope
```

## 4. 出表前自检（10 行，粘到脚本末尾即可）

**已封装成脚本**：`python exp02_hidden_stratification/scripts/x_table_lint.py --strict`
（只读检查 `outputs/**/*.csv` 的 5 条规则 + `degenerate` 列；有违规即非零退出）。
下面这段是同一套规则的内联版，适合在写表当下拦。

```python
import pandas as pd
from exp02 import evaluate as V

def check_table(df: pd.DataFrame, kind: str, path: str) -> None:
    """kind: 'metric' | 'subgroup' | 'paired' | 'workpoint'"""
    need = {"metric": ["info_scope", "recall"],
            "subgroup": ["group", "N", "positives", "recall"],
            "paired": ["point", "lo", "hi", "p_value_recommended", "info_scope"],
            "workpoint": ["threshold_from_calib", "degenerate", "info_scope"]}[kind]
    miss = [c for c in need if c not in df.columns]
    assert not miss, f"{path}: 缺列 {miss}"
    assert "p_two_sided" not in df.columns, f"{path}: 用了已删除的 p_two_sided"
    assert not {"record_id", "pattern_hash"} & set(df.columns), f"{path}: 含逐人字段"
    if "gate" in df.columns:
        raise AssertionError(f"{path}: 不要用裸 gate，请改 gate_recall / gate_records")
    if kind != "full90" and "info_scope" in df.columns and (df["info_scope"] == "full90").any():
        raise AssertionError(f"{path}: full90 行必须单独出表")
    V.require_scope_column(df)        # 混 scope 直接报错
    print(f"[ok] {path}: {len(df)} 行")
```

## 5. 门槛常量（不要在自己脚本里另写数值）

```python
from exp02 import config as C
C.MIN_N_INFER        # 300  推断
C.MIN_N_EXPLORE      # 80   探索
C.BUDGETS_K          # (5,10,15,20,30,40)  固定题量
C.BUDGETS_L          # (1,3,5,10)          追加复核
C.SPEC_CONSTRAINTS   # (0.90, 0.95)
C.RECALL_TARGETS     # (0.95,0.97,0.98,0.99)
C.DELTA_MIN_RECALL   # 0.02 等效性 δ
```

## 6. 图也要能追溯（入库条件）

每张 `outputs/figures/<sub>/*.png|pdf` 必须登记**源聚合表**，否则隐私终审标 `UNVERIFIED`、不得入库。
manifest 两个位置都认（优先前一个）：

- `outputs/x/fig_manifests/<sub>.json`（env 维护，不写他人目录）
- `outputs/figures/<sub>/_manifest.json`（图主人自己维护，可用 `--inplace` 生成）

```json
{"c_fig7_cost_per_recovery.png": {"source": "../../c/c_cost_efficiency.csv",
                                  "info_scope": "answered_k"}}
```

生成骨架 + 看还缺什么：

```powershell
python exp02_hidden_stratification\scripts\x_fig_manifest.py            # 自动补能唯一匹配的，其余留 TODO
python exp02_hidden_stratification\scripts\x_fig_manifest.py --check    # 只报告，有 TODO 即非零退出
```

源表必须通过第 1 节第 1 条的 header 检查（不得含 `record_id` / `pattern_hash` / `S1..S90`）；
源表本身是 `full90` 的图，**图也要单独出**并在 manifest 里标 `"info_scope": "full90"`。
图的标题/图例里请写明 `info_scope`，否则读者无法判断这是可部署结果还是后验上限。

## 7. 我改了 API 时怎么知道

`evaluate.py` 已**冻结在 v1.1.1**（`sha256=12ac43cd…`，30172 B，见 `outputs/x/evaluate_version.json`），
版本变更与所有偏离登记在本目录 `deviations.md`（当前 D1–D18）。
**判断一张表是否合规只需两份东西**：本文第 1 节 5 条 + `x_table_lint.py --strict`。
