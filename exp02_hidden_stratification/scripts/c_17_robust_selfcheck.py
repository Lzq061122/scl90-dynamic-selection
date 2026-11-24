r"""EXP-02C 稳健性：交付前自检（A/B/C 三组表合规 + 隐私 + 不污染 outputs/c/）。

检查项
------
1. `outputs/c_robust/` 必备文件齐全（3 张表 + 2 份 md + pools 表）。
2. 表合规：`info_scope` 在、无裸 `gate`、无 `p_two_sided`、配对表有 `point/lo/hi/p_value_recommended`、
   亚组表有 `group/N/positives/recall`、工作点字段 `threshold_from_calib/degenerate` 在。
3. 隐私：数据文件（csv/json）不含 `record_id` / `pattern_hash`；md 不含 90 题原始作答数组。
4. **不污染**：`outputs/c/` 下文件的修改时间必须早于本次稳健性运行（即我没有改 t6 产物）。
   用 `c_robust` 目录里 `c_robust_pools.csv` 的 mtime 作为本次运行时间基准。
5. 关键数值自洽：`tau0.5_k5` 与 t6 的池规模/阳性数一致（1416/232）；
   `selective − severity` 五组设定下的最大差额 ≤ 5 例（"实质打平"而不是"逐位相等"）。

运行
----
    $env:PYTHONPATH = "exp01_intrinsic\src;exp02_hidden_stratification\src"
    python exp02_hidden_stratification/scripts/c_17_robust_selfcheck.py
"""

from __future__ import annotations

import glob
import io
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import c_lib as L  # noqa: E402
import c_robust_lib as R  # noqa: E402

from exp02 import config as C  # noqa: E402

REQUIRED = ["c_robust_threshold.csv", "c_robust_stoprule.csv",
            "c_robust_recovery_composition.csv", "c_robust_pools.csv",
            "RECOVERY_QUALITY.md", "SUMMARY.md"]


def main() -> int:
    fails: list[str] = []

    def expect(cond: bool, name: str, detail: str = "") -> None:
        print(f"[{'OK  ' if cond else 'FAIL'}] {name}" + (f"  | {detail}" if detail else ""))
        if not cond:
            fails.append(name)

    d = R.ROBUST_DIR
    for f in REQUIRED:
        expect((d / f).exists(), f"必备文件 {f}")

    thr = pd.read_csv(d / "c_robust_threshold.csv")
    stop = pd.read_csv(d / "c_robust_stoprule.csv")
    comp = pd.read_csv(d / "c_robust_recovery_composition.csv")
    pools = pd.read_csv(d / "c_robust_pools.csv")

    L.check_table(thr, "paired", "c_robust_threshold.csv")
    L.check_table(stop, "paired", "c_robust_stoprule.csv")
    L.check_table(comp, "subgroup", "c_robust_recovery_composition.csv")
    expect(all(c in thr.columns for c in ("degenerate", "threshold_from_calib")),
           "threshold 表含 degenerate / threshold_from_calib")
    expect("info_scope" in pools.columns, "pools 表含 info_scope")

    for f in sorted(glob.glob(str(d / "*"))):
        p = Path(f)
        txt = io.open(f, encoding="utf-8-sig", errors="ignore").read()
        if p.suffix.lower() in (".csv", ".json"):
            hit = [t for t in ("record_id", "pattern_hash") if t in txt]
            expect(not hit, f"隐私扫描 {p.name}", f"命中 {hit}" if hit else "无逐人字段")
        else:
            arrays = re.findall(r"(?:\b\d{1,2},){90,}\d{1,2}\b", txt)
            expect(not arrays, f"Markdown 无 90 题原始作答数组 {p.name}")

    stray = [str(x) for x in Path(C.OUTPUT_DIR).rglob("*.py")]
    expect(not stray, "outputs/** 无 .py", f"{stray[:3]}" if stray else "无")

    # 不篡改 t6 的**数值**：稳健性运行期间不得改动 outputs/c/ 的结果。
    # （mtime 已不可用：之后 captain 授权的 D-RC 更正合法地改过 c/ 的表述并新增了公平版表，
    #   所以这里改查"数值不变式"而不是文件时间戳。）
    ref = pools[(pools["tau"] == 0.5) & (pools["kmin"] == 5)].iloc[0]
    expect(int(ref["pool_n"]) == 1416 and int(ref["pool_pos"]) == 232,
           "tau0.5_k5 与 t6 的池一致（1416/232）",
           f"{int(ref['pool_n'])}/{int(ref['pool_pos'])}")

    t6 = pd.read_csv(C.sub_dir("c") / "c_strategy_comparison.csv")
    cont = t6[(t6["baseline"] == "fixed_high_value")
              & (t6["arm"] == L.ARM_CONTINUE)].set_index("L")["recovered"]
    vals = [int(cont[l]) for l in (1, 3, 5, 10)]
    expect(vals == [57, 69, 90, 140],
           "outputs/c/ 主表数值仍为 57/69/90/140（稳健性未篡改 t6 结果）", str(vals))

    gaps = thr[thr["arm"].isin([L.ARM_SELECTIVE, L.ARM_SEVERITY])]
    gaps = gaps.groupby(["config", "L"])["pair_delta_recovered"].apply(
        lambda s: float(s.abs().max())).reset_index()
    gap_stop = stop[stop["arm"].isin([L.ARM_SELECTIVE, L.ARM_SEVERITY])].groupby(
        ["config", "L"])["pair_delta_recovered"].apply(lambda s: float(s.abs().max())).reset_index()
    allg = pd.concat([gaps, gap_stop], ignore_index=True)
    expect(float(allg["pair_delta_recovered"].max()) <= 5,
           "selective−severity 最大差额 ≤5 例（实质打平，不是逐位相等）",
           f"max={allg['pair_delta_recovered'].max():.0f} 例")

    print(f"\n通过 {len(fails) == 0}；失败项：{fails if fails else '无'}")
    return 0 if not fails else 1


if __name__ == "__main__":
    raise SystemExit(main())
