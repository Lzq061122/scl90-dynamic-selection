r"""隐私与入库终审扫描：一条命令出 `outputs/x/privacy_final.md`。

运行
----
    $env:PYTHONPATH = "exp01_intrinsic\src;exp02_hidden_stratification\src"
    python exp02_hidden_stratification\scripts\x_privacy_scan.py
    # 终审前加 --strict：发现任何 BLOCK 就以非零码退出

检查项（对应规范 0.2 与 captain 的终审清单）
--------------------------------------------
1. `git add -An` 清单里**每一个 CSV 的 header** 是否含 `record_id` / `pattern_hash` /
   `S1..S90` 原始作答列；
2. 会入库的 `*.json` 里是否有**逐人数组**（长度 ≥50 的数值数组、`answers`/`items`/
   `p_trace`/`scores` 之类键、或 90 长度数组）；
3. `outputs/_traces/`、`outputs/cache/`、`private/` 是否仍被 `git check-ignore` 命中；
4. `outputs/**` 下**不得出现 `.py`**（outputs 只放结果；区分"会入库"与"已 ignore"两档）；
5. 图表可识别性：`outputs/figures/**` 逐图列出，并要求存在"图 → 聚合表"的 manifest
   （`outputs/figures/<sub>/_manifest.json`，格式见下），
   manifest 指向的源表必须通过第 1 项检查；缺 manifest 的图标 UNVERIFIED。

`_manifest.json` 约定（各子实验自建，env 只读校验）：
    {"fig_a_recall_by_budget.png": {"source": "../a/a_group_curve.csv",
                                    "info_scope": "answered_k",
                                    "per_person": false}}

退出码：0 = 无 BLOCK；1 = 有 BLOCK（`--strict` 时）。
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
EXP02 = HERE.parents[1]
REPO = EXP02.parent
sys.path.insert(0, str(EXP02 / "src"))
sys.path.insert(0, str(REPO / "exp01_intrinsic" / "src"))

from exp02 import config as C  # noqa: E402

ITEM_COLS = {f"S{i}" for i in range(1, 91)}
FORBIDDEN_HEADER = {"record_id", "pattern_hash"} | ITEM_COLS
PER_PERSON_KEYS = {
    "answers", "answer", "items", "p_trace", "scores", "risk_trace", "z",
    "raw", "response", "responses", "subject", "row", "uid", "record_id", "pattern_hash",
}
AGGREGATE_OK_KEYS = {"items_k", "item_order", "order", "items_asked"}


# ---------------------------------------------------------------- 基础
def git_added() -> list[str]:
    cp = subprocess.run(["git", "add", "-An", str(EXP02)], cwd=str(REPO),
                        capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = []
    for line in cp.stdout.splitlines():
        m = re.match(r"add '(.+)'$", line.strip())
        if m:
            out.append(m.group(1).replace("/", "\\"))
    return sorted(set(out))


def git_ignored(path: Path) -> bool:
    cp = subprocess.run(["git", "check-ignore", "-q", str(path)], cwd=str(REPO),
                        capture_output=True)
    return cp.returncode == 0


def walk_json(obj, path="", depth=0):
    """产出 (path, kind, detail)：找逐人数组/可疑键。"""
    if depth > 8:
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).lower()
            p = f"{path}.{k}" if path else str(k)
            if kl in PER_PERSON_KEYS and kl not in AGGREGATE_OK_KEYS:
                if isinstance(v, (list, dict)):
                    yield p, "per_person_key", f"{kl} (len={len(v)})"
            yield from walk_json(v, p, depth + 1)
    elif isinstance(obj, list):
        if len(obj) >= 50 and all(isinstance(x, (int, float, bool)) for x in obj[:50]):
            yield path, "long_numeric_array", f"len={len(obj)}"
        elif len(obj) == 90 and all(isinstance(x, (int, float)) for x in obj):
            yield path, "len90_array", "疑似 90 题作答向量"
        for i, v in enumerate(obj[:20]):
            yield from walk_json(v, f"{path}[{i}]", depth + 1)


# ---------------------------------------------------------------- 主流程
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", action="store_true", help="有 BLOCK 时非零退出")
    ap.add_argument("--stage", choices=("pre", "final"), default="pre",
                    help="pre=产物未齐时的预审；final=Lead 汇总前的终审")
    args = ap.parse_args()

    C.ensure_dirs()
    added = git_added()
    blocks: list[str] = []
    warns: list[str] = []
    stamp = __import__("datetime").datetime.now().isoformat(timespec="seconds")
    stage_zh = {"pre": "预审（产物未齐，需在 02A–02E 出齐后重跑 `--stage final`）",
                "final": "终审（Lead 汇总前）"}[args.stage]
    lines: list[str] = [
        "# 隐私与入库审查（privacy_final）", "",
        f"- 阶段：**{stage_zh}**",
        f"- 生成时间：{stamp}",
        f"- 扫描范围：`exp02_hidden_stratification/**`（含 `git add -An` 会入库的全部文件）",
        "",
    ]

    # 1) 会入库的 CSV header
    csv_rows = []
    for rel in added:
        p = REPO / rel
        if p.suffix.lower() != ".csv" or not p.exists():
            continue
        try:
            header = p.read_text(encoding="utf-8", errors="replace").splitlines()[0]
        except Exception as exc:                      # noqa: BLE001
            csv_rows.append((rel, f"<读取失败: {exc}>", "?"))
            continue
        cols = {c.strip().strip('"').lower() for c in header.split(",")}
        hit = sorted(cols & {c.lower() for c in FORBIDDEN_HEADER})
        verdict = "BLOCK" if hit else "ok"
        if hit:
            blocks.append(f"{rel}: header 含 {hit}")
        csv_rows.append((rel, header[:110], verdict))
    lines += ["## 1. 会入库的 CSV（header 扫描）", ""]
    lines += ["| 文件 | header（截断） | 结论 |", "|---|---|---|"]
    lines += [f"| `{r}` | `{h}` | {v} |" for r, h, v in csv_rows] or ["| （无 CSV） | | |"]
    lines.append("")

    # 2) 会入库的 JSON
    json_rows = []
    for rel in added:
        p = REPO / rel
        if p.suffix.lower() != ".json" or not p.exists():
            continue
        try:
            obj = json.loads(p.read_text(encoding="utf-8", errors="replace"))
        except Exception as exc:                      # noqa: BLE001
            json_rows.append((rel, f"<解析失败: {exc}>", "?"))
            continue
        found = list(walk_json(obj))
        real = [f for f in found if f[1] in ("per_person_key", "long_numeric_array", "len90_array")]
        if real:
            blocks.append(f"{rel}: 疑似逐人数组 {real[:3]}")
        json_rows.append((rel, "; ".join(f"{f[1]}@{f[0]}({f[2]})" for f in real[:3]) or "无",
                          "BLOCK" if real else "ok"))
    lines += ["## 2. 会入库的 JSON（逐人数组扫描）", ""]
    lines += ["| 文件 | 命中 | 结论 |", "|---|---|---|"]
    lines += [f"| `{r}` | {h} | {v} |" for r, h, v in json_rows] or ["| （无 JSON） | | |"]
    lines.append("")

    # 3) 不入库区域是否仍被忽略
    probes = [C.TRACE_DIR / "probe" / "x.jsonl", C.CACHE_DIR / "probe.json", C.PRIVATE_DIR / "x.csv"]
    ign = [(str(p).replace(str(REPO) + "\\", ""), git_ignored(p)) for p in probes]
    lines += ["## 3. 不入库区域（git check-ignore）", ""]
    lines += ["| 路径 | 是否被忽略 |", "|---|---|"]
    lines += [f"| `{p}` | {'✔ ignored' if ok else '✘ NOT ignored'} |" for p, ok in ign]
    for p, ok in ign:
        if not ok:
            blocks.append(f"{p}: 未被 gitignore 排除")
    lines.append("")

    # 4) outputs/** 下的 .py
    py_all = sorted(EXP02.joinpath("outputs").rglob("*.py"))
    py_committable = [p for p in py_all if not git_ignored(p)]
    lines += ["## 4. `outputs/**` 下不得出现 `.py`", ""]
    if not py_all:
        lines.append("- 无（✔）")
    else:
        lines += ["| 文件 | 会入库 |", "|---|---|"]
        for p in py_all:
            rel = str(p).replace(str(REPO) + "\\", "")
            ig = git_ignored(p)
            lines.append(f"| `{rel}` | {'否（已 ignore，仍建议清）' if ig else '**是 → BLOCK**'} |")
        for p in py_committable:
            blocks.append(f"{p}: outputs 下的 .py 会入库")
        if py_all and not py_committable:
            warns.append(f"outputs 下有 {len(py_all)} 个 .py（已被 ignore，但违反『outputs 只放结果』）")
    lines.append("")

    # 5) 图表可识别性
    fig_root = C.FIG_DIR
    figs = sorted(fig_root.rglob("*.png")) + sorted(fig_root.rglob("*.pdf"))
    lines += ["## 5. 图表（可识别信息）", ""]
    if not figs:
        lines.append("- 尚未产出图表（02A 图2/图3、02E 图8 待出）")
    else:
        lines += ["| 图 | 源表 manifest | 源表 header 检查 | 结论 |", "|---|---|---|---|"]
        for f in figs:
            rel = str(f).replace(str(REPO) + "\\", "")
            man = f.parent / "_manifest.json"
            if not man.exists():
                lines.append(f"| `{rel}` | 缺 | - | UNVERIFIED（需 `_manifest.json`） |")
                warns.append(f"{rel}: 缺 _manifest.json，无法核对源表是否聚合")
                continue
            try:
                m = json.loads(man.read_text(encoding="utf-8"))
                entry = m.get(f.name, {})
                src = entry.get("source")
            except Exception:                          # noqa: BLE001
                lines.append(f"| `{rel}` | 解析失败 | - | UNVERIFIED |")
                continue
            if not src:
                lines.append(f"| `{rel}` | 无此图条目 | - | UNVERIFIED |")
                warns.append(f"{rel}: manifest 未登记该图")
                continue
            srcp = (f.parent / src).resolve()
            ok_src = srcp.exists()
            hdr_ok = False
            if ok_src and srcp.suffix.lower() == ".csv":
                cols = {c.strip().lower() for c in
                        srcp.read_text(encoding="utf-8", errors="replace").splitlines()[0].split(",")}
                hdr_ok = not (cols & {c.lower() for c in FORBIDDEN_HEADER})
            verdict = "ok" if (ok_src and hdr_ok) else ("BLOCK" if ok_src and not hdr_ok else "UNVERIFIED")
            if verdict == "BLOCK":
                blocks.append(f"{rel}: 源表 {src} header 含逐人字段")
            lines.append(f"| `{rel}` | {src} | {'通过' if hdr_ok else ('缺列检查' if not ok_src else '**含逐人字段**')} | {verdict} |")
    lines.append("")

    # 6) 结论
    status = "BLOCK" if blocks else ("WARN" if warns else "PASS")
    lines += ["## 结论", "",
              f"- 会入库文件：**{len(added)}** 个（CSV {len(csv_rows)} / JSON {len(json_rows)}）",
              f"- BLOCK：**{len(blocks)}**；WARN：**{len(warns)}**",
              f"- 状态：**{status}**"]
    for b in blocks:
        lines.append(f"  - BLOCK: {b}")
    for w in warns:
        lines.append(f"  - WARN: {w}")
    lines += ["", f"> 生成：`scripts/x_privacy_scan.py --stage {args.stage}`｜`evaluate.py` sha256 见 "
                  f"`outputs/x/evaluate_version.json`｜本文件可入库（不含逐人字段）", ""]

    out = C.SUB_DIRS["x"] / "privacy_final.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[-14:]))
    print(f"\n写入 {out}")
    return 1 if (blocks and args.strict) else 0


if __name__ == "__main__":
    raise SystemExit(main())
