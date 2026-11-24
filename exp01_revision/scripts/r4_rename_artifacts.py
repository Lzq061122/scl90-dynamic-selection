"""EXP-01-R4：把 exp01_intrinsic/outputs 中含旧标签 `greedy` 的产物**复制**并改名。

原则（见 RESEARCH_SPEC_ROUND2 R4 + 派单）：
- **不就地重写** exp01_intrinsic/outputs/ 原版文件；只写 exp01_revision/outputs/r4/renamed_artifacts/ 副本。
- 只改“标签/键名/展示文本”，不改任何数值。
- 旧→新映射：`greedy` → `static_greedy`（训练阶段一次性生成的**固定**题序，不是 per-subject 动态选题）；
  参照线展示名 `oracle 上界` → `候选池内事后选择上界`（字段名 `oracle_*` 保留，避免打断下游脚本）。

运行：
    python exp01_revision/scripts/r4_rename_artifacts.py
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "exp01_intrinsic" / "outputs"
DST = REPO / "exp01_revision" / "outputs" / "r4" / "renamed_artifacts"

RENAME_MAP_NOTE = (
    "旧标签 `greedy` 已重命名为 `static_greedy`（EXP-01-R4）。"
    "两者指同一题序：由 p3c.orders.greedy_order 在**训练阶段一次性生成**的固定题序，"
    "不是按受测者已答信息实时选题的动态策略。仅改标签，数值不变。"
)

# 1) 首列/某列为旧标签值的 CSV：只替换等于 greedy 的字段
CSV_LABEL_FILES = ("e_overall_performance.csv", "e_group_performance.csv")


def _replace_field(line: str, old: str, new: str) -> str:
    parts = line.rstrip("\r\n").split(",")
    if parts and parts[0] == old:
        parts[0] = new
    return ",".join(parts)


def rename_csv_label(path_in: Path, path_out: Path) -> int:
    raw = path_in.read_bytes().decode("utf-8")
    lines = raw.splitlines(keepends=True)
    n = 0
    out = []
    for ln in lines:
        body = ln.rstrip("\r\n")
        eol = ln[len(body):]
        if body.split(",")[0] == "greedy":
            body = _replace_field(body, "greedy", "static_greedy")
            n += 1
        out.append(body + eol)
    path_out.write_bytes("".join(out).encode("utf-8"))
    return n


def rename_order_definition(path_in: Path, path_out: Path) -> list[str]:
    data = json.loads(path_in.read_text(encoding="utf-8"))
    changed = []
    if "greedy" in data:
        block = data.pop("greedy")
        data["static_greedy"] = block
        changed.append("greedy -> static_greedy（键名）")
    data["_rename_map"] = {
        "greedy": "static_greedy",
        "note": RENAME_MAP_NOTE,
    }
    path_out.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return changed


def _read_text_any(path: Path) -> tuple[str, str]:
    """返回 (文本, 编码)。PowerShell 重定向的 log 是 UTF-16(带 BOM)，其余产物是 UTF-8。"""
    raw = path.read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16"), "utf-16"
    return raw.decode("utf-8"), "utf-8"


def text_replace(path_in: Path, path_out: Path, pairs) -> list[tuple[str, str, int]]:
    raw, enc = _read_text_any(path_in)
    hits = []
    for old, new in pairs:
        cnt = raw.count(old)
        if cnt:
            raw = raw.replace(old, new)
        hits.append((old, new, cnt))
    path_out.write_text(raw, encoding=enc, newline="")
    return hits


def main() -> int:
    DST.mkdir(parents=True, exist_ok=True)
    log: list[str] = []

    for name in CSV_LABEL_FILES:
        src = SRC / "e" / name
        dst = DST / name
        n = rename_csv_label(src, dst)
        log.append(f"{name}: 替换首列标签行 {n} 行 -> {dst.relative_to(REPO)}")

    # JSON：题序定义（键名 + 映射说明）
    src = SRC / "e" / "e_order_definition.json"
    dst = DST / "e_order_definition.json"
    changed = rename_order_definition(src, dst)
    log.append(f"e_order_definition.json: {', '.join(changed)} -> {dst.relative_to(REPO)}")

    # JSON：泄漏自检 detail 文本
    src = SRC / "e" / "e_leakage_checks.json"
    dst = DST / "e_leakage_checks.json"
    for old, new, cnt in text_replace(src, dst, [("greedy 序 40 题唯一",
                                                  "static_greedy 序 40 题唯一")]):
        log.append(f"e_leakage_checks.json: '{old}' x{cnt}")

    # 运行日志文本
    src = SRC / "e" / "_run_log.txt"
    dst = DST / "_run_log.txt"
    for old, new, cnt in text_replace(src, dst, [("greedy 固定题序完成",
                                                  "static_greedy 固定题序完成")]):
        log.append(f"_run_log.txt: '{old}' x{cnt}")

    # 代表案例：参照线展示名（oracle -> 候选池内事后选择上界）
    src = SRC / "d" / "d_representative_cases.csv"
    dst = DST / "d_representative_cases.csv"
    for old, new, cnt in text_replace(src, dst, [("oracle 上界仅",
                                                  "候选池内事后选择上界仅")]):
        log.append(f"d_representative_cases.csv: '{old}' x{cnt}")

    # e/SUMMARY.md 是文档，已在 exp01_intrinsic 就地改（任务要求文档可直接改）；
    # 这里再留一份副本，便于与原版逐行对照。
    shutil.copyfile(SRC / "e" / "SUMMARY.md", DST / "e_SUMMARY.md")
    log.append("e_SUMMARY.md: 文档副本（原版已就地改名）")

    print("\n".join(log))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
