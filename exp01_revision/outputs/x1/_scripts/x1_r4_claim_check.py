"""X1 独立复核（第一批）· R4 部分：替换文本是否真的落地。

两类检查（对 83 行做**全量**，超过任务要求的 20% 抽查）：
1. `replacement_text` 非空的行：替换文本是否真的出现在目标文件里（按空白归一化后匹配）；
2. `replacement_text` 为空（handed_to_lead / reviewed_no_change）的行：
   原文是否**仍在**文件里 —— 用来确认"未改"是真未改、没有虚报完成。

运行：python exp01_revision/outputs/x1/_scripts/x1_r4_claim_check.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve()
X1 = HERE.parents[1]
REV = HERE.parents[3]
REPO = REV.parent
DETAIL = X1 / "_detail"
DETAIL.mkdir(parents=True, exist_ok=True)

AUD = pd.read_csv(REV / "outputs" / "r4" / "r4_claim_audit.csv")


def norm(s: str) -> str:
    s = str(s).replace("\\n", " ")
    s = s.replace("**", "").replace("`", "")
    s = re.sub(r"\s+", "", s)
    return s.lower()


def read_text_any(f: Path) -> str:
    """按 BOM / 常见编码顺序读取（产物里有 UTF-16 的 log）。"""
    raw = f.read_bytes()
    for enc in ("utf-8-sig", "utf-16", "utf-8", "gbk"):
        try:
            return raw.decode(enc)
        except Exception:
            continue
    return raw.decode("utf-8", errors="replace")


def main():
    rows = []
    for _, r in AUD.iterrows():
        f = REPO / str(r["file"]).replace("\\", "/")
        exists = f.exists()
        text = read_text_any(f) if exists else ""
        nt = norm(text)
        orig = "" if pd.isna(r["original_text"]) else str(r["original_text"])
        repl = "" if pd.isna(r["replacement_text"]) else str(r["replacement_text"])
        orig_present = bool(orig) and (norm(orig)[:80] in nt if orig else False)
        repl_present = bool(repl) and (norm(repl)[:80] in nt if repl else False)
        rows.append(dict(file=str(r["file"]), line=int(r["line"]),
                         category=str(r["category"]), file_exists=exists,
                         has_replacement=bool(repl),
                         original_still_present=orig_present,
                         replacement_present=repl_present))
    df = pd.DataFrame(rows)
    df.to_csv(DETAIL / "x1_r4_claim_check.csv", index=False, encoding="utf-8")

    applied = df[df["has_replacement"]]
    notapplied = df[~df["has_replacement"]]
    summary = dict(
        n_rows=int(len(df)), n_files=int(df["file"].nunique()),
        n_with_replacement=int(len(applied)),
        replacement_present=int(applied["replacement_present"].sum()),
        replacement_missing=int((~applied["replacement_present"]).sum()),
        n_handed_or_nochange=int(len(notapplied)),
        handed_original_still_present=int(notapplied["original_still_present"].sum()),
        handed_original_already_gone=int((~notapplied["original_still_present"]).sum()),
        category_counts=df["category"].value_counts().to_dict(),
        missing_rows=applied[~applied["replacement_present"]][
            ["file", "line", "category"]].to_dict("records"),
        handed_rows=notapplied[["file", "line", "category", "original_still_present"]]
        .to_dict("records"),
    )
    (DETAIL / "x1_r4_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                               encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items()
                      if k not in ("handed_rows",)}, ensure_ascii=False, indent=2))
    if summary["missing_rows"]:
        print("\n== 替换文本未落地 ==")
        print(pd.DataFrame(summary["missing_rows"]).to_string(index=False))
    print("\n== handed_to_lead / no_change 明细 ==")
    print(pd.DataFrame(summary["handed_rows"]).to_string(index=False))


if __name__ == "__main__":
    main()
