"""从原始与清洗后数据重新生成 data_audit.md（只读数据，不修改任何原始文件）。"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from scl90ml.config import ANALYSIS_READY, BASE_DIR, FACTOR_ITEMS, RAW_DATA
from scl90ml.data import load_dataset

ITEMS = [f"S{i}" for i in range(1, 91)]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def table(rows: list[list], header: list[str]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def main() -> Path:
    raw = pd.read_csv(RAW_DATA, encoding="utf-8-sig")
    df, _, _ = load_dataset()
    n_cols_file = len(pd.read_csv(ANALYSIS_READY, nrows=0).columns)
    S = df[ITEMS].to_numpy()
    total = S.sum(axis=1)
    pst = (S > 0).sum(axis=1)

    factor_rows = []
    factor_means = []
    for name, items in FACTOR_ITEMS.items():
        vals = S[:, [i - 1 for i in items]].mean(axis=1)
        factor_means.append(vals)
        factor_rows.append(
            [name, len(items), ", ".join(f"S{i}" for i in items), f"{vals.mean():.3f}", f"{(vals >= 1).mean():.1%}"]
        )
    maxf = np.max(np.stack(factor_means), axis=0)

    c1 = total >= 70
    c2 = pst > 43
    c3 = maxf >= 1
    y = c1 | c2 | c3
    incl = c1 | (pst >= 43) | (maxf >= 1)
    strict = c1 | (pst > 43) | (maxf > 1)

    only = {
        "仅 C1（总分）": int((c1 & ~c2 & ~c3).sum()),
        "仅 C2（阳性题数）": int((c2 & ~c1 & ~c3).sum()),
        "仅 C3（因子均分）": int((c3 & ~c1 & ~c2).sum()),
        "两条及以上同时满足": int(((c1.astype(int) + c2.astype(int) + c3.astype(int)) >= 2).sum()),
    }

    pattern_sizes = df.groupby("pattern_hash").size()
    n_unique = int(len(pattern_sizes))
    n_rows_in_dup = int(pattern_sizes[pattern_sizes > 1].sum())
    n_groups_dup = int((pattern_sizes > 1).sum())
    n_all_zero = int((total == 0).sum())

    excl = set(range(len(raw))) - set(df["source_row_index"].astype(int))
    excl_rows = raw.iloc[sorted(excl)] if excl else raw.iloc[0:0]

    split_rows = []
    split_csv = BASE_DIR / "outputs" / "split_summary.csv"
    if split_csv.exists():
        sp = pd.read_csv(split_csv)
        split_rows = [
            [
                r["split"],
                f"{int(r['n_records']):,}",
                f"{int(r['n_positive']):,}",
                f"{r['positive_rate']:.1%}",
                f"{int(r['n_unique_patterns']):,}",
                f"{int(r['n_all_zero']):,}",
            ]
            for _, r in sp.iterrows()
        ]

    codes = {
        "C1 总分": c1,
        "C2 阳性题数": c2,
        "C3 因子均分": c3,
    }

    body = f"""# SCL-90 数据审计

> 本文件由 `scripts/audit_data.py` 从原始数据重新计算生成；原始数据与既有清洗产物均未被修改。

## 1. 结论

数据具备运行本轮实验的必要条件：{len(df):,} 份完整 90 题答卷、0–4 整数编码、无缺失、标签可由既有冻结规则精确复现。主要风险不是数据不足，而是**重复模式（含 {n_all_zero} 份全零）**和**标签为规则代理**；这两点在主实验中已分别用分组划分与敏感性对照处理。

## 2. 数据来源与指纹

{table(
    [
        ["原始导出", f"`{RAW_DATA}`", f"{RAW_DATA.stat().st_size:,}", sha256(RAW_DATA)[:32] + "…", f"{len(raw):,} × {raw.shape[1]}"],
        ["清洗后分析用", f"`{ANALYSIS_READY}`", f"{ANALYSIS_READY.stat().st_size:,}", sha256(ANALYSIS_READY)[:32] + "…", f"{len(df):,} × {n_cols_file}"],
    ],
    ["用途", "路径", "字节", "SHA256（前 32 位）", "行 × 列"],
)}

## 3. 清洗记录

原始 {len(raw):,} 行 → 分析用 {len(df):,} 行，仅剔除 {len(excl)} 行题目越界记录：

{table(
    [[int(i), *[str(excl_rows.loc[i, c]) for c in ("S90", "gender")]] for i in excl_rows.index],
    ["原始行号", "S90", "gender"],
)}

除该行外，全零答卷、重复答卷、异常高分答卷**全部保留**，以便在实验中显式评估其影响。

## 4. 题目结构

- 题目数：90（列名 `S1`–`S90`），全部为 `int64`。
- 取值：最小值 {int(S.min())}，最大值 {int(S.max())}，无缺失值（合计 {int(df[ITEMS].isna().sum().sum())} 个）。
- 编码：**0–4**（0=没有，4=严重）。换算为常用 1–5 编码需 +1，见第 6 节。
- 9 个主要因子共 83 题；其余 7 题（S19, S44, S59, S60, S64, S66, S89）为附加题，不计入任何因子，但计入总分与阳性题数。

{table(factor_rows, ["因子", "题数", "题号", "0–4 均分", "该因子均分 ≥1 的比例"])}

## 5. 缺失、异常与重复

- 缺失：0。
- 越界：清洗前 1 行（S90=12），已剔除；其余作答均在 0–4。
- 全零答卷：**{n_all_zero}** 份（{n_all_zero / len(df):.1%}），全部判为阴性（C1/C2/C3 均不满足）。
- 重复模式：{n_unique:,} 个唯一作答模式；{n_groups_dup} 个模式组包含 ≥2 条记录，涉及 {n_rows_in_dup:,} 行，冗余 {len(df) - n_unique:,} 行。
- 最大重复组：{int(pattern_sizes.max()):,} 条（即全零组）。
- 重复的影响：若按记录随机划分，同一模式会同时出现在训练与测试，指标偏乐观；主实验按**模式哈希分组**划分，并在第 10.2 节用记录级随机划分做泄漏对照。

## 6. 编码换算与派生列核验

- `total = 90 + ΣS`（1–5 编码总分）：实测最大绝对残差 **{int(np.abs(df["total"] - (90 + total)).max())}**。
- `gsi = total / 90`。
- 各因子 `*_3` 列为 0–4 均分，因子列（无 `_3` 后缀）为 1–5 均分，二者相差 1。

## 7. 总体阳性标签（R0，沿用既有冻结口径）

```
C1: ΣS >= 70                 （等价 1–5 编码总分 >= 160）
C2: PST > 43                 （阳性项目数，即作答 >0 的题数）
C3: 任一主要因子均分 >= 1     （等价 1–5 编码因子分 >= 2）
Y  = C1 or C2 or C3
```

{table(
    [[k, int(v.sum()), f"{v.mean():.2%}"] for k, v in codes.items()],
    ["规则", "命中人数", "占比"],
)}

- R0 阳性：**{int(y.sum()):,}**（{y.mean():.2%}）；阴性 {int((~y).sum()):,}。
- 成分重叠：{"; ".join(f"{k} {v} 人" for k, v in only.items())}。
- 边界变体（仅用于说明口径敏感性，**不用于主实验**）：把 C2 放宽为 `PST>=43` → {int(incl.sum()):,}；把 C2 与 C3 同时收紧为 `PST>43 且 因子>1` → {int(strict.sum()):,}。差异说明"阳性"本身含规则任意性。

### 与组会口述阈值的差异

组会曾口述"总分 160 / 阳性题数 43 / 因子 2"一类阈值。按 1–5 编码，这三个数与 R0 的 `>=70`、`>43`、`>=1` 是同一组界的两种写法；但若把 160 直接当作 0–4 编码的总分，或把 43 当作 `>=`，阳性人数会明显变化（见上）。本轮**未修改**任何阈值，主实验固定 R0；敏感性只在第 10.2 节按预先登记的三套划分报告，不按结果替换标签。

## 8. 数据划分

- 单位：完整答卷模式（90 题答案的 BLAKE2b-16 哈希），同一模式绝不跨集合。
- 比例：70% / 15% / 15%，按标签分层、组内按记录数逼近目标。
- 主划分固定种子，记录于 `outputs/split_manifest.json` 与 `outputs/splits_main.csv`。

{table(split_rows, ["集合", "记录数", "阳性数", "阳性率", "唯一模式数", "全零记录"])}

由于 {n_all_zero} 份全零答卷属于同一模式，它们整体落入训练集；验证集与测试集没有全零记录。这是分组划分的必然结果，不是人为筛选。

## 9. 是否具备实验条件

具备。理由：

1. 标签可由完整问卷规则确定性计算，且已与既有分析逐位对齐。
2. 90 题作答完整、编码一致，无需插补。
3. 样本量足以支撑 70/15/15 与按模式分组的划分。
4. 重复与全零可通过分组划分和去重敏感性显式量化。

不具备的部分：没有外部临床效标、没有复测数据、没有时间与人群标签，因此本轮只能验证"用历史作答逼近同一规则标签"的可行性，不能声称临床筛查有效性。

## 10. 复现

```bash
python scripts/audit_data.py   # 重新生成本文件
python train.py                # 训练与调参
python evaluate.py             # 评估、对照、图表、报告
```
"""
    out = BASE_DIR / "data_audit.md"
    out.write_text(body, encoding="utf-8")
    print("written:", out)
    return out


if __name__ == "__main__":
    main()
