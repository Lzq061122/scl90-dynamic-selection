"""Lead 汇总工具：把各子实验 CSV 转成可读摘要，便于核对与写报告。

运行：
    $env:PYTHONPATH="src"; python scripts/lead_collect.py [--sub a,b,c,d,e,x]

输出：
    outputs/lead/digest.md     每个 CSV 的形状、列名、前几行
    outputs/lead/index.json    文件清单与行数（供报告附录使用）
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from exp01 import config  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", default="a,b,c,d,e,x")
    args = ap.parse_args()
    subs = [s.strip() for s in args.sub.split(",") if s.strip()]

    out_dir = config.OUTPUT_DIR / "lead"
    out_dir.mkdir(parents=True, exist_ok=True)
    lines: list[str] = ["# 子实验产物摘要", ""]
    index: list[dict] = []

    for sub in subs:
        d = config.SUB_DIRS.get(sub, config.OUTPUT_DIR / sub)
        if not d.exists():
            lines += [f"## {sub}: （目录不存在）", ""]
            continue
        lines += [f"## {sub}", ""]
        for f in sorted(d.glob("*.csv")):
            try:
                df = pd.read_csv(f)
            except Exception as exc:  # noqa: BLE001
                lines += [f"- `{f.name}` 读取失败：{exc}", ""]
                continue
            index.append({"sub": sub, "file": f.name, "rows": int(len(df)),
                          "cols": list(map(str, df.columns)), "bytes": f.stat().st_size})
            lines += [f"### `{sub}/{f.name}`  ({len(df)} 行 × {df.shape[1]} 列)", "",
                      "列：" + ", ".join(map(str, df.columns)), ""]
            show = df.head(6)
            lines += ["```", show.to_string(index=False, max_colwidth=28), "```", ""]
        for f in sorted(d.glob("*.json")):
            index.append({"sub": sub, "file": f.name, "rows": None,
                          "cols": None, "bytes": f.stat().st_size})
        for f in sorted(d.glob("*.md")):
            index.append({"sub": sub, "file": f.name, "rows": None,
                          "cols": None, "bytes": f.stat().st_size})

    fig_dir = config.FIG_DIR
    figs = sorted(p.relative_to(fig_dir).as_posix() for p in fig_dir.rglob("*.png"))
    lines += ["## 图表", ""] + [f"- `figures/{p}`" for p in figs]

    (out_dir / "digest.md").write_text("\n".join(lines), encoding="utf-8")
    (out_dir / "index.json").write_text(
        json.dumps({"files": index, "figures": figs}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"files={len(index)} figures={len(figs)} -> {out_dir/'digest.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
