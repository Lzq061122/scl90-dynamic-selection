"""X1 独立复核 · 泄漏与隐私审计（两个子项目一起扫）。

不是重述 env 的结论，而是**自己重做一遍**：
1. 所有 **被追踪**（会随仓库提交）的 CSV：读表头，检查是否含 record_id / pattern_hash /
   90 题原始作答（S1..S90）等列；
2. 所有被追踪的文本产物（csv/md/json/txt）：正则搜 32 位十六进制 token（= pattern_hash 形态），
   并与真实 pattern_hash 集合比对（确认真命中，而不是误报）；
3. 未被追踪但存在于工作区的文件：用 `git check-ignore` 判定是否被忽略；未被忽略的列为风险；
4. `outputs/_traces/`、`outputs/cache/`、`outputs/**/_detail/` 的 ignore 生效性；
5. 脚本侧：grep 写盘目标，找出"写逐人数据到会提交路径"的代码点（人工判断后的清单）。

运行：python exp01_revision/outputs/x1/_scripts/x1_leakage.py
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve()
X1 = HERE.parents[1]
REV = HERE.parents[3]
REPO = REV.parent
DETAIL = X1 / "_detail"
DETAIL.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(REPO / "exp01_intrinsic" / "src"))
from exp01 import config, data                              # noqa: E402

TREES = ("exp01_revision", "exp02_hidden_stratification")
FORBIDDEN_COLS = {"record_id", "pattern_hash", "pattern_size", "row_id", "uid"}
HEX32 = re.compile(r"\b[0-9a-f]{32}\b")


def git(*args) -> str:
    p = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    return p.stdout


def main():
    ds = data.get_dataset(config.SPLIT_SEED)
    real_hashes = set(str(x) for x in ds.pattern_hash)
    real_ids = set(int(x) for x in ds.record_id)

    tracked = [f for f in git("ls-files").splitlines() if f.strip()]
    tracked = [f for f in tracked if any(f.startswith(t + "/") for t in TREES)]
    # git ls-files 输出中文路径可能是转义形式 → 用 -z 再取一次更稳
    tracked = [f for f in git("ls-files", "-z").split("\0") if f.strip()
               and any(f.startswith(t + "/") for t in TREES)]

    rows = []
    for rel in tracked:
        f = REPO / rel
        if not f.exists() or f.is_dir():
            continue
        suffix = f.suffix.lower()
        cols, has_forbidden, hash_hits, id_col_like = [], [], [], []
        if suffix == ".csv":
            try:
                head = f.open("r", encoding="utf-8", errors="replace").readline()
                cols = [c.strip().strip('"') for c in head.rstrip("\n").split(",")]
                low = [c.lower() for c in cols]
                has_forbidden = [c for c in low if c in FORBIDDEN_COLS]
                id_col_like = [c for c in low if re.fullmatch(r"s\d{1,2}", c)]
            except Exception as e:
                cols = [f"<read_error:{e}>"]
        if suffix in (".csv", ".md", ".json", ".txt"):
            try:
                txt = f.read_text(encoding="utf-8", errors="replace")
            except Exception:
                txt = ""
            toks = set(HEX32.findall(txt))
            hash_hits = sorted(toks & real_hashes)
        rows.append(dict(path=rel, kind=suffix.lstrip("."), n_cols=len(cols),
                         has_forbidden_cols=";".join(has_forbidden),
                         n_item_cols_like_S=";".join(id_col_like[:5]),
                         n_hash32_tokens=len(HEX32.findall("")) if False else None,
                         n_real_pattern_hash_hits=len(hash_hits),
                         sample_hit=hash_hits[0] if hash_hits else "",
                         size=f.stat().st_size))
    df = pd.DataFrame(rows)
    df.to_csv(DETAIL / "x1_leakage_tracked.csv", index=False, encoding="utf-8")

    # 未追踪文件：ignored vs 风险
    untracked = [l[3:] for l in git("status", "--porcelain", "--untracked-files=all",
                                    "--ignored").splitlines()
                 if l.startswith("?? ")]
    ignored = [l[3:] for l in git("status", "--porcelain", "--untracked-files=all",
                                  "--ignored").splitlines() if l.startswith("!! ")]
    risky = [u for u in untracked if any(u.startswith(t + "/") for t in TREES)]
    ign_trees = [u for u in ignored if any(u.startswith(t + "/") for t in TREES)]
    pd.DataFrame({"untracked_not_ignored": risky}).to_csv(
        DETAIL / "x1_leakage_untracked.csv", index=False, encoding="utf-8")
    pd.DataFrame({"ignored": ign_trees}).to_csv(
        DETAIL / "x1_leakage_ignored.csv", index=False, encoding="utf-8")

    # check-ignore 的针对性测试
    probes = ["exp01_revision/outputs/_traces/x.csv",
              "exp01_revision/outputs/r6/_detail/flip_distance.csv",
              "exp01_revision/outputs/x1/_detail/a.json",
              "exp01_revision/outputs/cache/a.npz",
              "exp02_hidden_stratification/outputs/_traces/a.csv",
              "exp02_hidden_stratification/outputs/b/_traces/a.csv",
              "exp02_hidden_stratification/outputs/cache/a.npz"]
    ci = {}
    for p in probes:
        r = subprocess.run(["git", "-C", str(REPO), "check-ignore", "-v", "--no-index", p],
                           capture_output=True, text=True, encoding="utf-8")
        ci[p] = bool(r.returncode == 0)

    # 逐人明细目录里实际有什么
    detail_files = []
    for t in TREES:
        for p in (REPO / t).rglob("*"):
            if p.is_file() and any(k in p.as_posix() for k in ("/_detail/", "/_traces/", "/cache/")):
                detail_files.append(dict(path=str(p.relative_to(REPO)).replace("\\", "/"),
                                         mb=round(p.stat().st_size / 1e6, 3),
                                         ignored=bool(subprocess.run(
                                             ["git", "-C", str(REPO), "check-ignore", "--no-index",
                                              str(p.relative_to(REPO)).replace("\\", "/")],
                                             capture_output=True).returncode == 0)))

    summary = dict(
        n_tracked_files=len(df),
        n_tracked_with_forbidden_cols=int((df["has_forbidden_cols"].fillna("") != "").sum()),
        tracked_forbidden_detail=df[df["has_forbidden_cols"].fillna("") != ""][
            ["path", "has_forbidden_cols"]].to_dict("records"),
        n_tracked_with_S_item_cols=int((df["n_item_cols_like_S"].fillna("") != "").sum()),
        tracked_S_detail=df[df["n_item_cols_like_S"].fillna("") != ""][
            ["path", "n_item_cols_like_S"]].to_dict("records"),
        n_tracked_with_real_pattern_hash=int((df["n_real_pattern_hash_hits"] > 0).sum()),
        hash_hit_detail=df[df["n_real_pattern_hash_hits"] > 0][
            ["path", "n_real_pattern_hash_hits"]].to_dict("records"),
        n_untracked_risky=len(risky), risky_sample=risky[:20],
        n_ignored_files=len(ign_trees),
        check_ignore=ci,
        n_detail_files=len(detail_files),
        detail_not_ignored=[d for d in detail_files if not d["ignored"]],
        detail_total_mb=round(sum(d["mb"] for d in detail_files), 2),
    )
    (DETAIL / "x1_leakage_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "detail_not_ignored"},
                     ensure_ascii=False, indent=2))
    if summary["detail_not_ignored"]:
        print("\n== 明细文件未被忽略 ==")
        print(pd.DataFrame(summary["detail_not_ignored"]).to_string(index=False))


if __name__ == "__main__":
    main()
