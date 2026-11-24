"""EXP-01 基础自检：数据规模、SHA、冻结划分、分组、边界裕度。

运行：
    set PYTHONPATH=src
    python scripts/run_00_sanity.py

任何一项不通过都会以非零状态退出，后续分析不得在失败的基础上继续。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from exp01 import config, data, viz  # noqa: E402


def main() -> int:
    config.ensure_dirs()
    rep = data.sanity_report()
    ds = data.get_dataset()

    checks = {
        "n == 14371": rep["n"] == config.EXPECTED_ROWS,
        "90 items": rep["n_items"] == 90,
        "sha256 与冻结记录一致": rep["sha256_ok"],
        "取值域 0..4": rep["item_range"] == [0, 4],
        "分组计数合计 == n": sum(rep["group_counts"].values()) == rep["n"],
        "G1/G4 观测为 0（经验稀有，非规则禁止）": (
            rep["group_counts"]["G1"] == 0 and rep["group_counts"]["G4"] == 0
        ),
        "group>0 <=> R0 阳性": rep["group_positive_consistent"],
        "划分计数合计 == n": sum(rep["split_counts"].values()) == rep["n"],
        "阳性样本满足条件的裕度有限": rep["margins_finite_positive"],
        "C3 => 至少一个因子均分 >= 1": bool(
            np.all(ds.max_factor_mean[ds.c3 == 1] >= 1.0 - 1e-12)
        ),
        "C1 => 总分 >= 70": bool(np.all(ds.total[ds.c1 == 1] >= 70)),
    }
    font = viz.setup_style()
    rep["font"] = font
    print(json.dumps(rep, ensure_ascii=False, indent=2))

    print("\n--- 自检 ---")
    for k, v in checks.items():
        print(f"[{'OK' if v else 'FAIL'}] {k}")

    out = config.SUB_DIRS["x"] / "sanity_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"report": rep, "checks": checks}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n写入 {out}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
