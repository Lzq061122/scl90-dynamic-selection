r"""EXP-02C 步骤 6：交付前自检（合规 + 隐私 + 一致性 + 必备文件）。

检查项（任何一条不过即非零退出）
--------------------------------
1. `outputs/c/` 下必备文件齐全（规范 2.9 的 6 张表 + SUMMARY + deviations + 3 张图）。
2. 表合规：`info_scope` 在、`positives` 在、无裸 `gate`、无 `p_two_sided`、
   工作点表有 `degenerate`、配对表有 `p_value_recommended`。
3. 隐私：`outputs/c/` 的任何文件都不含 `record_id` / `pattern_hash` / 90 题原始作答字段。
4. `outputs/**` 下不得有 `.py`（代码只放 `scripts/`）。
5. 一致性：复核池全部起点判阴；各臂起点概率与池快照逐位相等（读 `_traces/c_arms`）。
6. 零挽回策略的 `items_per_recovered` 必须是 NaN（不是 0、不是 inf）。

运行
----
    $env:PYTHONPATH = "exp01_intrinsic\src;exp02_hidden_stratification\src"
    python exp02_hidden_stratification\scripts\c_06_selfcheck.py
"""

from __future__ import annotations

import glob
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import c_lib as L  # noqa: E402

from exp02 import config as C  # noqa: E402

REQUIRED = [
    "c_review_pool.csv", "c_strategy_comparison.csv", "c_recovery_by_group.csv",
    "c_cost_efficiency.csv", "c_confound_controls.csv", "c_replay_validation.csv",
    "SUMMARY.md", "deviations.md",
]
REQUIRED_FIGS = [
    "c_fig5_risk_curve.png", "c_fig6_recovery_efficiency.png", "c_fig7_cost_per_recovery.png",
]
FORBIDDEN_TOKENS = ("record_id", "pattern_hash", "S1,", "S90")


def main() -> int:
    fails: list[str] = []
    out_dir = C.sub_dir("c")
    fig_dir = C.SUB_FIG_DIRS["c"]

    def expect(cond: bool, name: str, detail: str = "") -> None:
        print(f"[{'OK  ' if cond else 'FAIL'}] {name}" + (f"  | {detail}" if detail else ""))
        if not cond:
            fails.append(name)

    # 1. 必备文件
    for f in REQUIRED:
        expect((out_dir / f).exists(), f"必备文件 {f}")
    for f in REQUIRED_FIGS:
        p = fig_dir / f
        expect(p.exists() and p.stat().st_size > 10_000, f"图 {f}",
               f"{p.stat().st_size if p.exists() else 0} B")

    # 2. 表合规
    comp = pd.read_csv(out_dir / "c_strategy_comparison.csv")
    grp = pd.read_csv(out_dir / "c_recovery_by_group.csv")
    cost = pd.read_csv(out_dir / "c_cost_efficiency.csv")
    cc = pd.read_csv(out_dir / "c_confound_controls.csv")
    rep = pd.read_csv(out_dir / "c_replay_validation.csv")
    mt = pd.read_csv(out_dir / "c_matched_operating_points.csv")
    L.check_table(comp, "paired", "c_strategy_comparison.csv")
    L.check_table(grp, "subgroup", "c_recovery_by_group.csv")
    L.check_table(cost, "metric", "c_cost_efficiency.csv")
    expect("info_scope" in cc.columns and "info_scope" in rep.columns
           and "info_scope" in mt.columns, "confound/replay/matched 表含 info_scope")
    expect("degenerate" in comp.columns and "threshold_from_calib" in comp.columns,
           "主表含 degenerate / threshold_from_calib")
    expect("fp_cap_reachable" in mt.columns and "threshold_selected_in_sample" in mt.columns,
           "matched 表标出阈值是否在评价数据上选")

    # 3. 隐私：数据文件（csv/json）不得含逐人字段；Markdown 允许提到字段名（是文档，不是数据），
    #    但不得出现 90 个逗号分隔数字这种"原始作答数组"。
    data_files = [f for f in sorted(glob.glob(str(out_dir / "*")))
                  if Path(f).suffix.lower() in (".csv", ".json")]
    for f in data_files:
        txt = io.open(f, encoding="utf-8-sig", errors="ignore").read()
        hit = [t for t in FORBIDDEN_TOKENS if t in txt]
        expect(not hit, f"隐私扫描 {Path(f).name}", f"命中 {hit}" if hit else "无逐人字段")
    import re

    for f in sorted(glob.glob(str(out_dir / "*.md"))):
        txt = io.open(f, encoding="utf-8-sig", errors="ignore").read()
        arrays = re.findall(r"(?:\b\d{1,2},){90,}\d{1,2}\b", txt)
        expect(not arrays, f"Markdown 无 90 题原始作答数组 {Path(f).name}",
               f"命中 {len(arrays)} 处" if arrays else "无")

    # 4. outputs 下不得有 .py
    stray = [str(p) for p in Path(C.OUTPUT_DIR).rglob("*.py")]
    expect(not stray, "outputs/** 无 .py", f"{stray[:3]}" if stray else "无")

    # 5. 一致性
    proto = json.loads((out_dir / "c_protocol.json").read_text(encoding="utf-8"))
    for baseline, info in proto["pools"].items():
        expect(info["pool_pos"] + info["pool_neg"] == info["pool_n"],
               f"{baseline} 池内阳性+阴性=池规模")
        expect(proto["baseline_diagnostics"][baseline]["start_positive_pred"] == 0,
               f"{baseline} 池内起点判阳人数为 0（=全部判阴者进池）")
    cons_path = C.TRACE_DIR / "c_arms" / "start_state_consistency.csv"
    expect(cons_path.exists(), "存在 start_state_consistency.csv（同起始状态证据）")
    if cons_path.exists():
        cons = pd.read_csv(cons_path)
        n_expected = len(L.ARMS_MAIN) * len(L.BASELINES)
        expect(len(cons) == n_expected, "每个基线 × 每个主策略都有一致性记录",
               f"{len(cons)}/{n_expected}")
        expect(float(cons["max_abs_diff_p0_vs_pool_start"].max()) <= 1e-12,
               "各臂起点概率与池快照逐位相等",
               f"max={cons['max_abs_diff_p0_vs_pool_start'].max():.3e}")

    # 6. 零挽回的 NaN
    zero = cost[cost["recovered"] == 0]
    expect(bool(zero["items_per_recovered"].isna().all()),
           "零挽回策略的 items_per_recovered 全为 NaN",
           f"n={len(zero)}")

    print(f"\n通过 {len(fails) == 0}；失败项：{fails if fails else '无'}")
    return 0 if not fails else 1


if __name__ == "__main__":
    raise SystemExit(main())
