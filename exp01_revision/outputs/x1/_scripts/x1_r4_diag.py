"""X1：诊断 r4_claim_audit.csv 里 handed_to_lead / reviewed_no_change 行的原文是否仍在。"""
from pathlib import Path
import re
import pandas as pd

REV = Path(__file__).resolve().parents[3]
REPO = REV.parent
AUD = pd.read_csv(REV / "outputs" / "r4" / "r4_claim_audit.csv")


def norm(s):
    s = str(s).replace("\\n", " ")
    s = s.replace("**", "")
    s = s.replace("`", "")
    return re.sub(r"\s+", "", s).lower()


def read_any(f):
    raw = f.read_bytes()
    for enc in ("utf-8-sig", "utf-16", "utf-8", "gbk"):
        try:
            return raw.decode(enc)
        except Exception:
            continue
    return raw.decode("utf-8", errors="replace")


targets = [("exp01_intrinsic/EXP-01_汇报.md", 22),
           ("exp01_intrinsic/EXP-01_汇报.md", 135),
           ("exp01_intrinsic/EXP-01_汇报.md", 457),
           ("exp01_intrinsic/EXP-01_数据内在规律研究报告.md", 18),
           ("exp01_intrinsic/EXP-01_数据内在规律研究报告.md", 650),
           ("exp01_intrinsic/EXP-01_数据内在规律研究报告.md", 651)]
cache = {}
for f, l in targets:
    sub = AUD[(AUD["file"] == f) & (AUD["line"] == l)]
    if not len(sub):
        print("no row", f, l)
        continue
    r = sub.iloc[0]
    if f not in cache:
        cache[f] = norm(read_any(REPO / f))
    nt = cache[f]
    no = norm(r["original_text"])
    print("=" * 100)
    print(f, "line", l, "| cat", r["category"])
    print("ORIG:", str(r["original_text"])[:240])
    print("normalized orig len:", len(no), "| first40 in file:", no[:40] in nt)
    k = 0
    for i in range(min(len(no), 200)):
        if no[: i + 1] in nt:
            k = i + 1
        else:
            break
    print("longest matched prefix:", k)
