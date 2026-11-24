r"""EXP-02C 措辞 lint：把"绝对措辞 + 具体数字"的组合扫出来（captain 要求）。

为什么需要它
------------
本轮的三次事故都是同一个模式：**绝对措辞 + 一个具体数字**（"完全复现"、"逐位相等"、
"L≥5 显著，p≤0.043"）。人读会漏，字符串扫描不会。

规则
----
对 `outputs/c/**.md` 与 `outputs/c_robust/**.md` 扫描 5 个模式：
`完全复现` / `逐位相等` / `p≤0.043` / `L≥5` / `增量存在`（可按需扩展）。

每一处命中被分成两类：
- **OK（修订痕迹/禁用声明）**：所在行同时出现 `作废`/`不成立`/`已更正`/`不能写`/`禁止`/
  `旧说法`/`错：`/`引用` 之一，或位于 `deviations.md`（修订记录本来就要引用旧说法）；
- **FAIL（仍在断言里用旧措辞）**：其余全部。

退出码：有任何 FAIL 即非零。

运行
----
    $env:PYTHONIOENCODING = "utf-8"
    python exp02_hidden_stratification/scripts/c_21_wording_lint.py
"""

from __future__ import annotations

import io
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import c_lib as L  # noqa: E402

PATTERNS = {
    "完全复现": "绝对措辞：应写成'在 fixed 池 L=1/3/5 挽回人数逐人相同'",
    "逐位相等": "绝对措辞：只允许用在该事实成立的那一对上，或作为修订痕迹引用",
    "p≤0.043": "未校正 p 值：应用 BH-FDR 的 q（4/8 存活）",
    "L≥5": "过度概括：只有 fixed L=5/L=10 与 dynamic L=10 存活，且 dynamic L=1 反向显著",
    "增量存在": "过度概括：应为'在部分预算上有增量、但不单调'",
}
EXCUSE = ("作废", "不成立", "已更正", "不能写", "禁止", "旧说法", "错：", "引用", "已澄清", "修订")
MD_ROOTS = (L.C.sub_dir("c"), L.C.OUTPUT_DIR / "c_robust")


def main() -> int:
    fails: list[tuple[str, int, str, str]] = []
    oks: list[tuple[str, int, str, str]] = []
    for root in MD_ROOTS:
        for f in sorted(Path(root).glob("*.md")):
            text = io.open(f, encoding="utf-8-sig").read().splitlines()
            revision_log = f.name == "deviations.md"
            for i, line in enumerate(text, 1):
                for pat, why in PATTERNS.items():
                    if pat not in line:
                        continue
                    excused = revision_log or any(k in line for k in EXCUSE)
                    (oks if excused else fails).append((str(f), i, pat, why))
    print(f"扫描 {len(MD_ROOTS)} 个目录的 *.md；模式 {len(PATTERNS)} 个")
    print(f"命中（允许：修订痕迹/禁用声明）{len(oks)} 处")
    for f, i, pat, why in oks:
        print(f"  [ok  ] {Path(f).name}:{i}  [{pat}]")
    print(f"命中（**违规：仍在断言里**）{len(fails)} 处")
    for f, i, pat, why in fails:
        print(f"  [FAIL] {Path(f).name}:{i}  [{pat}]  {why}")
    print(f"\n通过 {not fails}；违规 {len(fails)} 处")
    return 0 if not fails else 1


if __name__ == "__main__":
    raise SystemExit(main())
