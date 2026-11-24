r"""图 → 聚合表 manifest 生成/补全（供 `x_privacy_scan.py` 做图表可识别性校验）。

为什么需要
----------
隐私终审要回答"这张图会不会泄露可识别信息"。图本身没法自动判定，但**它能被追溯到哪张
聚表**可以判定：只要源表通过 header 检查（无 record_id / pattern_hash / S1..S90），
且源表是聚合表，图就可入库。manifest 就是这条证据链，随图一起入库。

用法
----
    # 1) 生成骨架（只补缺失条目，不覆盖已有条目）
    python exp02_hidden_stratification/scripts/x_fig_manifest.py --sub c
    # 2) 看哪些还需人工填（source 为 null 或 __TODO__）
    python exp02_hidden_stratification/scripts/x_fig_manifest.py --check
    # 3) 也可以一次全扫
    python exp02_hidden_stratification/scripts/x_fig_manifest.py --sub all

输出（默认写在 env 自己的目录，避免越界写他人产物）
----------------------------------------------------
`outputs/x/fig_manifests/<sub>.json`
    {"c_fig7_cost_per_recovery.png": {"source": "../../c/c_cost_efficiency.csv",
                                      "info_scope": "answered_k"}}

若图的主人愿意把 manifest 放在图旁边，加 `--inplace` 写到 `outputs/figures/<sub>/_manifest.json`；
`x_privacy_scan.py` 两处都会读（优先 x/fig_manifests，其次图目录）。

注意：本脚本**只写 manifest，不改图、不改 CSV**；`per_person` 由 `x_privacy_scan.py`
独立核验源表 header，不采信自述。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
EXP02 = HERE.parents[1]
sys.path.insert(0, str(EXP02 / "src"))

from exp02 import config as C  # noqa: E402

FORBIDDEN = {"record_id", "pattern_hash"} | {f"s{i}".lower() for i in range(1, 91)}


def tokens(name: str) -> set[str]:
    stem = Path(name).stem.lower()
    stem = re.sub(r"^(fig|figure)[_-]?", "", stem)
    stem = re.sub(r"^[a-e]_", "", stem)
    return {t for t in re.split(r"[_\-\d]+", stem) if t and len(t) > 2}


def csv_header_ok(p: Path) -> tuple[bool, str]:
    try:
        header = p.read_text(encoding="utf-8-sig", errors="replace").splitlines()[0]
    except Exception as exc:                       # noqa: BLE001
        return False, f"读取失败: {exc}"
    cols = {c.strip().strip('"').lower() for c in header.split(",")}
    hit = sorted(cols & FORBIDDEN)
    return (not hit), ("ok" if not hit else f"含逐人字段 {hit}")


def propose(fig: Path, sub_dir: Path) -> dict | None:
    """在 outputs/<sub>/ 里找 token 重合度最高的 CSV；并列或无重合 → None。"""
    pool = [p for p in sub_dir.rglob("*.csv")] if sub_dir.exists() else []
    if not pool:
        return None
    ft = tokens(fig.name)
    scored = []
    for p in pool:
        st = tokens(p.name)
        inter = len(ft & st)
        if inter:
            scored.append((inter, -abs(len(st) - len(ft)), p))
    if not scored:
        return None
    scored.sort(reverse=True)
    if len(scored) > 1 and scored[0][0] == scored[1][0] and scored[0][1] == scored[1][1]:
        return None                                  # 并列，交给人工
    best = scored[0][2]
    ok, why = csv_header_ok(best)
    if not ok:
        return None
    rel = Path(os.path.relpath(best, fig.parent))
    entry = {"source": rel.as_posix()}
    try:
        cols = {c.strip().strip('"').lower() for c in
                best.read_text(encoding="utf-8-sig", errors="replace").splitlines()[0].split(",")}
        if "info_scope" in cols:
            entry["info_scope"] = "answered_k"       # 若该表混 scope，终审会报错，需人工改
    except Exception:                                # noqa: BLE001
        pass
    return entry


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", default="all", help="a|b|c|d|e|all")
    ap.add_argument("--check", action="store_true", help="只检查，不写文件")
    ap.add_argument("--inplace", action="store_true",
                    help="写到 outputs/figures/<sub>/_manifest.json（默认写 outputs/x/fig_manifests/）")
    args = ap.parse_args()

    subs = sorted(p.name for p in C.FIG_DIR.iterdir() if p.is_dir()) if C.FIG_DIR.exists() else []
    if args.sub != "all":
        subs = [args.sub]
    rc = 0
    for sub in subs:
        fig_dir = C.FIG_DIR / sub
        if not fig_dir.exists():
            continue
        figs = sorted(fig_dir.glob("*.png")) + sorted(fig_dir.glob("*.pdf"))
        if not figs:
            continue
        if args.inplace:
            man_path = fig_dir / "_manifest.json"
        else:
            man_path = C.SUB_DIRS["x"] / "fig_manifests" / f"{sub}.json"
        man = {}
        if man_path.exists():
            try:
                man = json.loads(man_path.read_text(encoding="utf-8"))
            except Exception:                        # noqa: BLE001
                print(f"[warn] {man_path} 解析失败，将重建（原文件备份为 .bak）")
                man_path.replace(man_path.with_suffix(".json.bak"))
                man = {}
        added, todo = 0, []
        for f in figs:
            if f.name in man and man[f.name].get("source"):
                continue
            entry = propose(f, C.SUB_DIRS.get(sub, C.OUTPUT_DIR / sub))
            man[f.name] = entry or {"source": None, "__TODO__": "手工填源聚合表相对路径"}
            if entry:
                added += 1
            else:
                todo.append(f.name)
        if not args.check and (added or todo):
            man_path.parent.mkdir(parents=True, exist_ok=True)
            man_path.write_text(json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[{sub}] 图 {len(figs)} 张 | 自动补 {added} | 待人工 {len(todo)}"
              + (f" → {man_path}" if not args.check else ""))
        for t in todo:
            print(f"    TODO 无源表（或并列）：{t}")
            rc = 1
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
