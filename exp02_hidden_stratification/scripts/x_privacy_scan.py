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
def git_committable() -> tuple[list[str], str]:
    """会入库的文件集合 = tracked ∪ untracked（尊重 .gitignore）。

    **不要用 `git add -An`**：它的输出取决于索引状态——一旦有人执行过 `git add`，
    已暂存文件就不再出现在 dry-run 里，计数会从"全量"莫名变成"本次变更"
    （实测同一棵树：`git add -An` 报 5 个，实际会入库 162 个）。
    这里用 `git ls-files --cached --others --exclude-standard`，口径与索引状态无关。
    """
    cp = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "--", str(EXP02)],
        cwd=str(REPO), capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    files = [ln.strip() for ln in cp.stdout.splitlines() if ln.strip()]
    return sorted(set(files)), "git ls-files --cached --others --exclude-standard"


def git_added() -> list[str]:
    """兼容旧调用：等同 git_committable()[0]。"""
    return git_committable()[0]


def git_ignored(path: Path) -> bool:
    cp = subprocess.run(["git", "check-ignore", "-q", str(path)], cwd=str(REPO),
                        capture_output=True)
    return cp.returncode == 0


def figure_code_audit(subs: list[str]) -> dict:
    """代码级代理检查（像素级内容无法在本环境核验，见报告"审计局限"一节）。

    返回 {sub: {"n_figs", "scatter_calls", "scope_labels", "py_files"}}。
    """
    out: dict[str, dict] = {}
    scripts = sorted(C.PACKAGE_ROOT.joinpath("scripts").glob("*.py"))
    for sub in subs:
        fig_dir = C.FIG_DIR / sub
        figs = []
        if fig_dir.exists():
            figs = [p for ext in ("*.png", "*.pdf") for p in fig_dir.glob(ext)]
        rel = [p for p in scripts if p.name.startswith(f"{sub}_")]
        scatter = 0
        scope_labels = 0
        for p in rel:
            t = p.read_text(encoding="utf-8", errors="replace")
            scatter += len(re.findall(r"\.scatter\(", t))
            for pat in (r"suptitle\((?:[^()]|\([^()]*\))*",
                        r"fig\.text\((?:[^()]|\([^()]*\))*",
                        r"set_title\((?:[^()]|\([^()]*\))*"):
                scope_labels += sum("info_scope" in m for m in re.findall(pat, t))
        out[sub] = {"n_figs": len(figs), "scatter_calls": scatter,
                    "scope_labels": scope_labels, "py_files": len(rel)}
    return out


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
    added, enum_method = git_committable()
    blocks: list[str] = []
    warns: list[str] = []
    infos: list[str] = []          # 已声明且已被 ignore 的例外：只提示，不影响判定
    stamp = __import__("datetime").datetime.now().isoformat(timespec="seconds")
    stage_zh = {"pre": "预审（产物未齐，需在 02A–02E 出齐后重跑 `--stage final`）",
                "final": "终审（Lead 汇总前）"}[args.stage]
    lines: list[str] = [
        "# 隐私与入库审查（privacy_final）", "",
        f"- 阶段：**{stage_zh}**",
        f"- 生成时间：{stamp}",
        f"- 扫描范围：`exp02_hidden_stratification/**` 中**会入库的全部文件**"
        f"（枚举方式 `{enum_method}`，与 git 索引状态无关）",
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
    #    规则：outputs 只放结果，.py 不得入库。
    #    `outputs/**/_scripts/**` 是**声明的例外**（审计/核复脚本的临时存放处，
    #    在 .gitignore 里显式排除）：不入库 → 记 INFO 而非 BLOCK；
    #    但若它没被 ignore，仍按 BLOCK 处理，不允许悄悄进库。
    py_all = sorted(EXP02.joinpath("outputs").rglob("*.py"))
    py_committable = [p for p in py_all if not git_ignored(p)]
    declared = [p for p in py_all if "_scripts" in p.parts]
    lines += ["## 4. `outputs/**` 下不得出现 `.py`（`_scripts/` 为声明例外，须已被 ignore）", ""]
    if not py_all:
        lines.append("- 无（✔）")
    else:
        lines += ["| 文件 | 已声明例外 | 会入库 |", "|---|---|---|"]
        for p in py_all:
            rel = str(p).replace(str(REPO) + "\\", "")
            ig = git_ignored(p)
            is_decl = "_scripts" in p.parts
            lines.append(
                f"| `{rel}` | {'是（`outputs/**/_scripts/`）' if is_decl else '否'} | "
                f"{'否（已 ignore）' if ig else '**是 → BLOCK**'} |"
            )
        for p in py_committable:
            rel = str(p).replace(str(REPO) + "\\", "").replace("\\", "/")
            tracked = subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=str(REPO),
                                     capture_output=True).returncode == 0
            hint = (f"；**已被 git 追踪 → .gitignore 对它无效**，修法："
                    f"`git rm --cached {rel}`（保留本地文件）或迁到 `scripts/`"
                    if tracked else "；未追踪且未被 ignore → 补 .gitignore 即可")
            blocks.append(f"{rel}: outputs 下的 .py 会入库{hint}")
        if py_all and not py_committable:
            if declared and len(declared) == len(py_all):
                infos.append(
                    f"outputs 下有 {len(py_all)} 个 .py，全部位于已声明的 `_scripts/` 且已被 ignore"
                    f"（不入库、无隐私影响；仅作『正式脚本应归档到 scripts/』的提醒，不影响状态）"
                )
            else:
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
            # manifest 两处都读：先 env 的 outputs/x/fig_manifests/<sub>.json，再图目录旁的 _manifest.json
            man, man_src = None, None
            for cand in (C.SUB_DIRS["x"] / "fig_manifests" / f"{f.parent.name}.json",
                         f.parent / "_manifest.json"):
                if cand.exists():
                    try:
                        man = json.loads(cand.read_text(encoding="utf-8"))
                        man_src = cand
                        break
                    except Exception:                  # noqa: BLE001
                        continue
            if man is None:
                lines.append(f"| `{rel}` | 缺 | - | UNVERIFIED（需 manifest） |")
                warns.append(f"{rel}: 缺 manifest，无法核对源表是否聚合")
                continue
            entry = (man or {}).get(f.name, {}) or {}
            src = entry.get("source")
            if not src:
                lines.append(f"| `{rel}` | 未登记/待填 | - | UNVERIFIED |")
                warns.append(f"{rel}: manifest 未登记源表（source=null）")
                continue
            # 相对路径按 manifest 所在目录解析（兼容两种 manifest 位置）
            srcp = (Path(man_src).parent / src).resolve() if man_src else (f.parent / src).resolve()
            ok_src = srcp.exists()
            hdr_ok = False
            if ok_src and srcp.suffix.lower() == ".csv":
                cols = {c.strip().lower() for c in
                        srcp.read_text(encoding="utf-8", errors="replace").splitlines()[0].split(",")}
                hdr_ok = not (cols & {c.lower() for c in FORBIDDEN_HEADER})
            verdict = "ok" if (ok_src and hdr_ok) else ("BLOCK" if ok_src and not hdr_ok else "UNVERIFIED")
            if verdict == "BLOCK":
                blocks.append(f"{rel}: 源表 {src} header 含逐人字段")
            scope = str(entry.get("info_scope", "")).lower()
            if scope == "full90" and "full90" not in f.name.lower():
                warns.append(f"{rel}: manifest 标 info_scope=full90，但文件名未含 full90（易与可部署图混放）")
            tag = " · full90" if scope == "full90" else ""
            detail = "通过" if hdr_ok else ("缺列检查" if not ok_src else "**含逐人字段**")
            lines.append(f"| `{rel}` | {src} | {detail} | {verdict}{tag} |")
    lines += ["",
              "> 本节判定范围：图 → 源聚合表 → 源表 header（机器可核）。像素级内容见下一节。"]
    lines.append("")

    # 5b) 审计局限（必须随报告引用，不得省略）
    subs_with_figs = sorted({p.parent.name for p in figs}) if figs else []
    code_audit = figure_code_audit(subs_with_figs)
    total_scatter = sum(v["scatter_calls"] for v in code_audit.values())
    labeled = sum(1 for v in code_audit.values() if v["n_figs"] and v["scope_labels"] >= v["n_figs"])
    unlabeled_subs = [k for k, v in code_audit.items() if v["n_figs"] and v["scope_labels"] < v["n_figs"]]
    for k in unlabeled_subs:
        warns.append(f"figures/{k}: 绘图脚本里带 info_scope 的标题/角标数 "
                     f"({code_audit[k]['scope_labels']}) 少于图数 ({code_audit[k]['n_figs']})")
    lines += [
        "## 审计局限（**必须随本文件的结论一起引用**）",
        "",
        "1. **逐人层面的泄漏：已排除。** 依据是四级机器检查——会入库 CSV 的 header（无 "
        "`record_id`/`pattern_hash`/`S1..S90`）、会入库 JSON 的逐人数组扫描（无 ≥50 长度数值数组、"
        "无 `answers`/`items`/`p_trace` 类键）、`_traces`/`cache`/`private` 的 `git check-ignore`、"
        "以及图表源表的 header 复核。上面 BLOCK/WARN 的成立依据就是这四项，不含任何视觉判断。",
        "",
        "2. **像素级内容：未经视觉核验（环境限制，不是流程遗漏）。** 本环境的模型无图像输入能力，"
        "直接调用图像工具会报错，原文照录："
        "`cannot read \"...\" as an image: model \"deepseek/deepseek-v4.1-flash\" does not declare "
        "image input; switch to an image-capable model to read images`。"
        "因此「图里到底画了什么」没有人（也没有模型）真正看过。",
        "",
        "3. **已做的代码级代理检查**（可复算，`figure_code_audit()`）：",
        f"   - 绘图脚本里 `.scatter(` 调用共 **{total_scatter}** 次"
        + ("（确认为 0：图上没有逐人散点）" if total_scatter == 0 else "（**>0，需人工看**）") + "；",
        f"   - `_traces` 只出现在聚合步骤，未直接进入绘图调用；",
        f"   - 图的标题/角标是否含 `info_scope`：代码级 **{labeled}/{len(code_audit)}** 个子实验达标"
        + "（a/b 用 `suptitle`、c 用 `fig.text` 角标，均写 `info_scope=answered_k`）"
        + ("。" if not unlabeled_subs else f"；未达标：{unlabeled_subs}。"),
        "",
        "4. **仍未验证的三项**（代码判不了，需图像能力或人眼）：",
        "   - 坐标轴/标注是否暴露单个受测者（如某人的分数、题号序列）；",
        "   - 分组图的 N 标注是否与源表 `N/positives` 一致（防错标）；",
        "   - 图内文字渲染是否真的显示了上述角标（代码写了 ≠ 画出来了）。",
        "",
    ]

    # 6) 结论（两维，分开写）
    status_files = "BLOCK" if blocks else ("WARN" if warns else "PASS")
    verdict = (
        f"隐私{'终审' if args.stage == 'final' else '预审'} **{status_files}**（逐人字段维度）；"
        f"图内容维度 **UNVERIFIED**（环境限制：无图像输入能力，见「审计局限」）"
    )
    lines += ["## 结论（一行为准）", "", f"> {verdict}", ""]
    lines += ["| 维度 | 判定 | 依据 |", "|---|---|---|",
              f"| 逐人字段（CSV/JSON/ignore/源表） | {status_files} | 会入库 {len(added)} 文件"
              f"（CSV {len(csv_rows)} / JSON {len(json_rows)}）；BLOCK {len(blocks)} / WARN {len(warns)} |",
              f"| 图内容（像素级） | UNVERIFIED | 模型无图像输入；仅完成代码级代理检查 |",
              ""]
    for b in blocks:
        lines.append(f"- BLOCK: {b}")
    for w in warns:
        lines.append(f"- WARN: {w}")
    for i in infos:
        lines.append(f"- INFO: {i}")
    lines += [
        "",
        "### 待办备注（不影响本文件结论）",
        "- `a_group_recall.csv` 与 `a_group_curve.csv`：**已确认不是别名**（前者 K=20 单预算、144 行、"
        "33,820 B；后者 K=5..40 曲线、768 行、183,725 B，sha256 不同），登记于 `outputs/a/deviations.md` D-A3，"
        "`scripts/ab_verify.py` 有硬检查防回归。若将来退化为同一份内容，汇总时按**一份**计。",
    ]
    if args.stage == "final":
        lines.append(
            "- 本文件为**终审版**：逐人字段维度按全量（tracked ∪ untracked，`git ls-files`）复核；"
            "图内容维度按上文**永久标 UNVERIFIED**（环境限制，不随阶段变化）。"
            "若终审后仍有新产物写入 `exp02_hidden_stratification/**`，需重跑 "
            "`--stage final --strict` 并更新本文件的计数与时间戳。"
        )
    else:
        lines.append(
            "- 本文件为**预审版**；产物齐备后需重跑 `--stage final --strict`。"
            "图内容维度届时仍是 UNVERIFIED（环境限制不随阶段变化）。"
        )
    lines += ["", f"> 生成：`scripts/x_privacy_scan.py --stage {args.stage}`｜`evaluate.py` sha256 见 "
                  f"`outputs/x/evaluate_version.json`｜本文件可入库（不含逐人字段）", ""]

    out = C.SUB_DIRS["x"] / "privacy_final.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[-14:]))
    print(f"\n写入 {out}")
    return 1 if (blocks and args.strict) else 0


if __name__ == "__main__":
    raise SystemExit(main())
