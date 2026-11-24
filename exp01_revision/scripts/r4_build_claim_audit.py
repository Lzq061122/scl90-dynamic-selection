"""EXP-01-R4：生成 `r4_claim_audit.csv`（逐处替换清单）。

做法：把 `git show HEAD:<file>`（原版）与工作区（改后）逐文件做行级对齐，
每一处被替换的行输出一行 `file,line,original_text,replacement_text,category`；
再补上两类非 diff 行：
- `handed_to_lead`：C1⇒C3 与 R2/R3 口径问题所在行（R4 未改，按约定留给 Lead）；
- `artifact_copy_label`：`renamed_artifacts/` 副本里的标签/文本替换。

运行：
    python exp01_revision/scripts/r4_build_claim_audit.py
"""

from __future__ import annotations

import csv
import difflib
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "exp01_revision" / "outputs" / "r4" / "r4_claim_audit.csv"

FILES = [
    "exp01_intrinsic/EXP-01_数据内在规律研究报告.md",
    "exp01_intrinsic/EXP-01_汇报.md",
    "exp01_intrinsic/README.md",
    "exp01_intrinsic/EXPERIMENT_SPEC_EXP01.md",
    "exp01_intrinsic/outputs/a/SUMMARY.md",
    "exp01_intrinsic/outputs/b/SUMMARY.md",
    "exp01_intrinsic/outputs/c/SUMMARY.md",
    "exp01_intrinsic/outputs/d/SUMMARY.md",
    "exp01_intrinsic/outputs/e/SUMMARY.md",
    "exp01_intrinsic/outputs/d/deviations.md",
    "exp01_intrinsic/scripts/e_probe.py",
    "exp01_intrinsic/scripts/d_l3_sequential.py",
    "exp01_intrinsic/scripts/d_l4_redundancy.py",
]

# 手工分类覆盖：key = (文件名主干, 原版行号) -> category
OVERRIDES = {}

# C1⇒C3「严格数学蕴含」缺陷的标记词：这些行属 R1（Lead 执行），R4 不碰。
# 工作区里它们的改动来自 Lead，本表只登记 handed_to_lead 并留空替换文本。
LEAD_MARKERS = (
    "数学上不可能存在",
    "严格逻辑蕴含",
    "严格蕴含",
    "必然导致某个因子",
    "规则定义决定了必然如此",
    "是规则定义决定的",
    "1 条逻辑蕴含 + 2 条软约束",
    "分布必然",
    "的必然结果",
    "两条软约束",
    "贴着数据上边界设的",
)

# Lead 已确认由 R1 处理的整段（file 后缀, 原版行号闭区间）——R4 一律不碰
LEAD_REGIONS = [
    ("EXP-01_汇报.md", (98, 108)),
    ("EXP-01_汇报.md", (22, 22)),
    ("EXP-01_汇报.md", (457, 457)),
    ("EXP-01_数据内在规律研究报告.md", (18, 18)),
    ("EXP-01_数据内在规律研究报告.md", (650, 651)),
    ("EXP-01_数据内在规律研究报告.md", (728, 728)),
]


def in_lead_region(rel: str, line_no: int) -> bool:
    for suffix, (lo, hi) in LEAD_REGIONS:
        if rel.endswith(suffix) and lo <= line_no <= hi:
            return True
    return False


def head_lines(path: str) -> list[str]:
    raw = subprocess.run(["git", "show", f"HEAD:{path}"], cwd=REPO,
                         capture_output=True, check=True).stdout
    return raw.decode("utf-8").splitlines()


SCOPE_KW = ("小预算", "2–10", "2-10", "空间", "无收益", "净收益", "饱和", "理论空间",
            "未检验", "不留空间", "证明无", "外推")


def classify(path: str, line: str) -> str:
    """一处改动可同时含两类问题（命名 + 范围），用 `+` 连接多个类别。"""
    low = line.lower()
    flags: list[str] = []
    if "greedy" in low:
        flags.append("greedy_naming")
    if any(k in line for k in SCOPE_KW):
        flags.append("seq_scope_limit")
    if "oracle 式" in line:
        flags.append("oracle_naming_adjacent")
    elif "oracle" in low:
        flags.append("oracle_naming")
    if not flags:
        flags.append("seq_scope_limit")
    return "+".join(flags)


def main() -> int:
    rows: list[dict[str, str]] = []

    for rel in FILES:
        cur_path = REPO / rel
        old = head_lines(rel)
        new = cur_path.read_text(encoding="utf-8").splitlines()
        sm = difflib.SequenceMatcher(a=old, b=new, autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                continue
            old_block, new_block = old[i1:i2], new[j1:j2]
            lead = [in_lead_region(rel, i1 + 1 + k) or any(m in t for m in LEAD_MARKERS)
                    for k, t in enumerate(old_block)]
            if old_block and all(lead):
                # 整块属 R1：只登记，不宣称替换
                for k, txt in enumerate(old_block):
                    rows.append({"file": rel, "line": str(i1 + 1 + k),
                                 "original_text": txt, "replacement_text": "",
                                 "category": "handed_to_lead"})
                continue
            if len(old_block) == len(new_block) and old_block:
                for k, txt in enumerate(old_block):
                    ln = i1 + 1 + k
                    if in_lead_region(rel, ln) or any(m in txt for m in LEAD_MARKERS):
                        rows.append({"file": rel, "line": str(ln),
                                     "original_text": txt, "replacement_text": "",
                                     "category": "handed_to_lead"})
                        continue
                    rows.append({"file": rel, "line": str(ln),
                                 "original_text": txt, "replacement_text": new_block[k],
                                 "category": classify(rel, txt)})
            elif old_block:
                # 块长度不同：整块作为一处替换（避免行错位配对）
                rows.append({"file": rel, "line": str(i1 + 1),
                             "original_text": "\n".join(old_block),
                             "replacement_text": "\n".join(new_block),
                             "category": classify(rel, " ".join(old_block))})
            else:
                # 纯插入（R4 新增的限定/映射说明）：原版无对应行，挂在 i1 位置
                rows.append({"file": rel, "line": str(max(1, i1)),
                             "original_text": "",
                             "replacement_text": "\n".join(new_block),
                             "category": classify(rel, " ".join(new_block))})

    # ---- 非 diff 行：约定留给 Lead / 已复核不改 ----
    manual = [
        ("exp01_intrinsic/EXP-01_数据内在规律研究报告.md",
         "5. **少量题目不足以识别模式**", "handed_to_lead"),
        ("exp01_intrinsic/EXP-01_数据内在规律研究报告.md",
         "8. **概率校准很差**", "handed_to_lead"),
        ("exp01_intrinsic/EXP-01_汇报.md",
         "这条路线被证伪", "reviewed_no_change"),
    ]
    for rel, needle, cat in manual:
        lines = head_lines(rel)
        idx = next((k for k, t in enumerate(lines) if needle in t), None)
        if idx is None:
            print(f"[WARN] needle not found in HEAD: {rel} :: {needle}")
            continue
        rows.append({"file": rel, "line": str(idx + 1),
                     "original_text": lines[idx],
                     "replacement_text": "", "category": cat})

    # ---- 副本产物的标签替换 ----
    art = [
        ("exp01_revision/outputs/r4/renamed_artifacts/e_overall_performance.csv", "greedy,", "static_greedy,"),
        ("exp01_revision/outputs/r4/renamed_artifacts/e_group_performance.csv", "greedy,", "static_greedy,"),
        ("exp01_revision/outputs/r4/renamed_artifacts/e_order_definition.json", '"greedy":', '"static_greedy":'),
        ("exp01_revision/outputs/r4/renamed_artifacts/e_leakage_checks.json", "greedy 序 40 题唯一",
         "static_greedy 序 40 题唯一"),
        ("exp01_revision/outputs/r4/renamed_artifacts/_run_log.txt", "greedy 固定题序完成",
         "static_greedy 固定题序完成"),
        ("exp01_revision/outputs/r4/renamed_artifacts/d_representative_cases.csv", "oracle 上界仅",
         "候选池内事后选择上界仅"),
    ]
    for rel, o, n in art:
        cur = REPO / rel
        try:
            txt = cur.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            txt = cur.read_bytes().decode("utf-16")
        lines = txt.splitlines()
        # 副本里已无旧标签：优先按“新文本”定位，退而按旧文本（映射说明处）定位
        line_no = next((k + 1 for k, t in enumerate(lines) if n in t), None)
        if line_no is None:
            line_no = next((k + 1 for k, t in enumerate(lines) if o in t), 1)
        rows.append({"file": rel, "line": str(line_no), "original_text": o,
                     "replacement_text": n, "category": "artifact_copy_label"})

    order = {"handed_to_lead": 5, "reviewed_no_change": 6, "artifact_copy_label": 7}
    rows.sort(key=lambda r: (r["file"], int(r["line"]), order.get(r["category"], 0)))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "line", "original_text",
                                          "replacement_text", "category"])
        w.writeheader()
        w.writerows(rows)

    print(f"{OUT.relative_to(REPO)}: {len(rows)} rows")
    from collections import Counter
    for k, v in Counter(r["category"] for r in rows).most_common():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
