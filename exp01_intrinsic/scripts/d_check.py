"""EXP-01D 交付自检：核对规范第 4 节要求的每个产物是否存在、形状/列/取值是否合规。

只读 outputs/d 与 outputs/figures/d，不修改任何结果。
运行：`$env:PYTHONPATH="src"; python scripts/d_check.py`
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import d_common as C  # noqa: E402

REQUIRED_CSV = {
    "d_pair_mi.csv": ["item"],
    "d_pair_mi_by_group.csv": ["group", "n_group", "item_j", "item_k", "mi_group"],
    "d_mi_diff.csv": ["group", "item_j", "item_k", "mi_global", "mi_group", "diff",
                      "diff_lo", "diff_hi", "booted"],
    "d_pair_synergy.csv": ["item_j", "item_k", "delta_auc", "delta_lo", "delta_hi",
                           "synergy", "delta_seeds_positive"],
    "d_sequential_gain.csv": ["seed", "j1", "k_fixed", "net_gain", "gain_lo", "gain_hi",
                              "oracle_gain"],
    "d_redundancy.csv": ["item_j", "item_k", "mi_global", "rho_resp",
                         "redundant_literal", "redundant_operational"],
    "d_representative_cases.csv": ["case_id", "case_type", "item_j", "item_k", "stability"],
}
EXTRA_CSV = ["d_pair_mi_train.csv", "d_pair_mi_top_edges.csv", "d_pair_partner_scan.csv",
             "d_item_value.csv", "d_conditional_rank_shift.csv", "d_value_changers.csv",
             "d_redundancy_clusters.csv"]
FIGURES = ["d_mi_heatmap.png", "d_conditional_value_shift.png", "d_synergy_top.png"]
JSONS = ["d_mi_summary.json", "d_synergy_summary.json", "d_sequential_summary.json",
         "d_redundancy_summary.json", "d_run_summary.json", "d_pool_spec.json"]


def main() -> int:
    ok = True
    print("=" * 72)
    for name, cols in REQUIRED_CSV.items():
        p = C.OUT_D / name
        if not p.exists():
            print(f"[缺失] {name}")
            ok = False
            continue
        df = pd.read_csv(p)
        if name == "d_pair_mi.csv":
            df = pd.read_csv(p, index_col=0)
            diag = float(np.diag(df.to_numpy()).max())
            sym = float(np.abs(df.to_numpy() - df.to_numpy().T).max())
            shape_ok = df.shape == (90, 90)
            print(f"[OK] {name:28s} shape={df.shape} 对角最大={diag:.1e} 对称误差={sym:.1e}")
            ok &= shape_ok and diag == 0.0 and sym < 1e-12
            continue
        miss = [c for c in cols if c not in df.columns]
        print(f"[{'OK' if not miss else '缺列'}] {name:28s} rows={len(df):6d} "
              f"cols={len(df.columns):3d}" + (f" 缺 {miss}" if miss else ""))
        ok &= not miss
        if name == "d_representative_cases.csv":
            n = len(df)
            print(f"        代表案例数 = {n}（规范要求 3–5）")
            ok &= 3 <= n <= 5
        if name == "d_pair_mi_by_group.csv":
            gs = sorted(df["group"].unique())
            print(f"        群体 = {gs}（应仅含 n>=300 的 G0/G3/G5/G6/G7）")
            ok &= gs == ["G0", "G3", "G5", "G6", "G7"]
            ok &= bool((df["n_group"] >= 300).all())
        if name == "d_mi_diff.csv":
            nb = int(df["booted"].sum())
            print(f"        含 CI 行 = {nb} / {len(df)}（点估计全量，CI 只覆盖预声明关注边集）")
            ok &= nb > 0
        if name == "d_sequential_gain.csv":
            print(f"        净增益 = {df['net_gain'].round(4).tolist()}")
            ok &= len(df) == 4
    print("-" * 72)
    for name in EXTRA_CSV:
        p = C.OUT_D / name
        print(f"[{'OK' if p.exists() else '缺失'}] {name:28s}"
              + (f" rows={len(pd.read_csv(p))}" if p.exists() else ""))
        ok &= p.exists()
    print("-" * 72)
    for name in FIGURES:
        p = C.FIG_D / name
        size = p.stat().st_size if p.exists() else 0
        print(f"[{'OK' if size > 1000 else '缺失/过小'}] figures/d/{name:26s} {size} bytes")
        ok &= size > 1000
    for name in JSONS:
        p = C.OUT_D / name
        print(f"[{'OK' if p.exists() else '缺失'}] {name:28s}")
        ok &= p.exists()
    s = C.OUT_D / "SUMMARY.md"
    lines = len(s.read_text(encoding="utf-8").splitlines())
    print(f"[{'OK' if lines <= 120 else '超行'}] SUMMARY.md 行数 = {lines}（规范 ≤120）")
    ok &= lines <= 120
    print("=" * 72)
    print("自检通过" if ok else "自检未通过")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
