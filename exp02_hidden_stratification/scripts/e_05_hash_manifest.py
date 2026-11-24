r"""生成 EXP-02E 证据文件的哈希清单（可复现，不读任何数据）。

为什么需要它：`_workpoints_frozen.json` 里 `calib_config_table_sha256` 是
**在内存里未落盘前**对 CSV 文本算的，而落盘的 CSV 带 UTF-8 BOM（便于 Excel 中文）
并且换行是 CRLF（Windows 文本模式）。于是"用 `sha256sum` 直接核验"必然对不上。
本脚本同时给出三种指纹并说明哪一种能复现 frozen 里的字段，避免下游误判"文件被改过"。

运行
----
    python exp02_hidden_stratification\scripts\e_05_hash_manifest.py
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
EXP02_ROOT = HERE.parents[1]
REPO_ROOT = EXP02_ROOT.parent
sys.path.insert(0, str(EXP02_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "exp01_intrinsic" / "src"))

from exp02 import config as C  # noqa: E402

FILES = (
    "_workpoints_declared.json",
    "_workpoints_declared_v1_before_refine.json",
    "_workpoints_frozen.json",
    "_workpoints_frozen_v1_before_info_scope.json",
    "_calib_config_digest.csv",
    "e_workpoints.csv",
    "e_frontier.csv",
    "e_pareto.csv",
    "e_budget_dist.csv",
    "e_group_budget.csv",
    "e_compare.csv",
    "_eval_meta.json",
    "_refreeze_check.txt",
)
SIDECARS = ("_workpoints_frozen.json", "_calib_config_digest.csv")


def fingerprints(raw: bytes) -> dict:
    no_bom = raw[3:] if raw.startswith(b"\xef\xbb\xbf") else raw
    return {
        "bytes": len(raw),
        "has_bom": raw.startswith(b"\xef\xbb\xbf"),
        "raw": hashlib.sha256(raw).hexdigest(),
        "no_bom": hashlib.sha256(no_bom).hexdigest(),
        "no_bom_lf": hashlib.sha256(no_bom.replace(b"\r\n", b"\n")).hexdigest(),
    }


def main() -> int:
    out: list[str] = []
    out.append("EXP-02E 证据文件哈希清单（sha256）｜由 scripts/e_05_hash_manifest.py 生成")
    out.append("")
    out.append("三种指纹，含义不同，都能用来判『文件有没有被改』，但必须说清用的是哪一种：")
    out.append("  raw        sha256sum <file>                    —— 文件原始字节（推荐；与 sha256sum 一致）")
    out.append("  no_bom     去掉 UTF-8 BOM 后的字节（CSV 由 pandas 以 utf-8-sig 写出，带 BOM）")
    out.append("  no_bom_lf  在 no_bom 基础上把 CRLF 换成 LF（JSON 由 Path.write_text 写出，Windows 下是 CRLF）")
    out.append("")
    out.append("★ `_workpoints_frozen.json` 里的 `calib_config_table_sha256` 对应 **no_bom** 列")
    out.append("  （该字段在 CSV 落盘前于内存中计算）。核验它请用 `scripts/e_05_hash_manifest.py`")
    out.append("  或手工：`python -c \"import hashlib,sys;b=open(f,'rb').read();"
               "print(hashlib.sha256(b[3:] if b[:3]==b'\\xef\\xbb\\xbf' else b).hexdigest())\"`。")
    out.append("")
    header = "%-46s %8s %6s  %-64s  %-64s  %s" % (
        "file", "bytes", "BOM", "raw", "no_bom", "no_bom_lf")
    out.append(header)
    out.append("-" * len(header))
    table = {}
    for name in FILES:
        p = C.SUB_DIRS["e"] / name
        if not p.exists():
            continue
        fp = fingerprints(p.read_bytes())
        table[name] = fp
        out.append("%-46s %8d %6s  %s  %s  %s" % (
            name, fp["bytes"], "yes" if fp["has_bom"] else "no",
            fp["raw"], fp["no_bom"], fp["no_bom_lf"]))
    out.append("")
    out.append("sidecar（`sha256sum -c` 兼容，内容为 raw 指纹）：")
    for name in SIDECARS:
        if name not in table:
            continue
        p = C.SUB_DIRS["e"] / (Path(name).stem + ".sha256")
        p.write_text("%s  %s\n" % (table[name]["raw"], name), encoding="utf-8", newline="")
        out.append("  %-40s -> %s" % (p.name, table[name]["raw"]))
    out.append("")
    out.append("注：`grid_sha256`（在 `_workpoints_frozen.json` 里）**不是**任何文件的哈希，")
    out.append("    它是**搜索空间定义**的哈希（arms / recall targets / spec 约束 / tau,delta,k_min,k_max 网格取值），")
    out.append("    由 `e_01_declare.py` 计算，用来证明网格在评价前已固定。")
    text = "\n".join(out) + "\n"
    path = C.SUB_DIRS["e"] / "_hash_manifest.txt"
    path.write_text(text, encoding="utf-8", newline="")
    print(text)
    print(f"写入 {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
