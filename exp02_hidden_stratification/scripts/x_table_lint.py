r"""出表规范 lint：只读检查 `outputs/**/*.csv` 是否违反 `OUTPUT_CONVENTIONS.md`。

运行
----
    python exp02_hidden_stratification/scripts/x_table_lint.py           # 报告
    python exp02_hidden_stratification/scripts/x_table_lint.py --strict  # 有违规即非零退出

规则（与 OUTPUT_CONVENTIONS.md 第 1 节一一对应）
------------------------------------------------
- `BARE_GATE`      ：出现裸 `gate` 列 → 应删，改 `gate_recall` / `gate_records`
- `NO_INFO_SCOPE`  ：指标表（含 recall / auc / pr_auc / specificity）缺 `info_scope`
- `NO_POSITIVES`   ：亚组召回表（含 `group` + `recall`）缺 `positives`（`worst_group_recall` 会 KeyError）
- `ONLY_BOOT_P`    ：只有 `p_boot_descriptive`，缺 `p_value_recommended*`（不得单独下结论）
- `DEAD_P`         ：出现已删除的 `p_two_sided`
- `NO_DEGENERATE`  ：工作点表（含 `threshold_from_calib`）缺 `degenerate`（判"不可行"要用它）

跳过 `outputs/_traces/`、`outputs/cache/`、`outputs/x_stat/`（非本规范管辖）。
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
EXP02 = HERE.parents[1]
sys.path.insert(0, str(EXP02 / "src"))

from exp02 import config as C  # noqa: E402

SKIP_PARTS = {"_traces", "cache", "x_stat"}


def lint(root: Path) -> list[tuple[str, str, str]]:
    issues: list[tuple[str, str, str]] = []
    for p in sorted(root.rglob("*.csv")):
        if any(part in SKIP_PARTS for part in p.parts):
            continue
        rel = str(p.relative_to(root))
        try:
            with p.open(encoding="utf-8-sig", errors="replace") as fh:
                cols = [c.strip() for c in next(csv.reader(fh))]
        except Exception as exc:                     # noqa: BLE001
            issues.append((rel, "READ_FAIL", str(exc)[:60]))
            continue
        low = {c.lower() for c in cols}
        metric = bool({"recall", "auc", "pr_auc", "specificity"} & low)

        if "gate" in low:
            issues.append((rel, "BARE_GATE", "裸 `gate` 列（改 gate_recall / gate_records）"))
        if metric and "info_scope" not in low:
            issues.append((rel, "NO_INFO_SCOPE", "指标表缺 info_scope 列"))
        if {"group", "recall"} <= low and "positives" not in low:
            issues.append((rel, "NO_POSITIVES", "亚组召回表缺 positives 列"))
        if "p_boot_descriptive" in low and not any(c.startswith("p_value_recommended") for c in low):
            issues.append((rel, "ONLY_BOOT_P", "只有 p_boot_descriptive，缺 p_value_recommended*"))
        if "p_two_sided" in low:
            issues.append((rel, "DEAD_P", "出现已删除的 p_two_sided"))
        if "threshold_from_calib" in low and "degenerate" not in low:
            issues.append((rel, "NO_DEGENERATE", "工作点表缺 degenerate 列"))
    return issues


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", action="store_true", help="有违规即返回非零")
    ap.add_argument("--root", default=None, help="默认 outputs/")
    args = ap.parse_args()
    root = Path(args.root) if args.root else C.OUTPUT_DIR
    issues = lint(root)
    if not issues:
        print("全部合规（按 OUTPUT_CONVENTIONS.md 第 1 节 5 条 + degenerate 列）")
        return 0
    for rel, kind, msg in issues:
        print(f"[{kind}] {rel}: {msg}")
    print(f"\n共 {len(issues)} 条违规；见 OUTPUT_CONVENTIONS.md 第 1 节")
    return 1 if args.strict else 0


if __name__ == "__main__":
    raise SystemExit(main())
