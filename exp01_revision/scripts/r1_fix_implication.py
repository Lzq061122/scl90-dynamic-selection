# -*- coding: utf-8 -*-
"""R1 修正：统一 EXP-01 中关于 C1=>C3 的表述（幂等，可重复运行）。

问题：EXP-01A 子实验已正确区分「经验蕴含 vs 逻辑蕴含」并给出见证答卷，
但 Lead 在对外汇报中把它升格成了「严格数学蕴含 / 数学上不可能」，属汇报失真。
主报告原文基本正确，只需收紧两处措辞。
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

ROOT = Path(r"E:\lzq的文件\大学\03_竞赛与项目\心理组\scl90-dynamic-selection\exp01_intrinsic")
REPORT = ROOT / "EXP-01_数据内在规律研究报告.md"
BRIEF = ROOT / "EXP-01_汇报.md"


def read_lines(p: Path) -> list[str]:
    return io.open(p, encoding="utf-8").read().split("\n")


def write_lines(p: Path, lines: list[str]) -> None:
    io.open(p, "w", encoding="utf-8", newline="\n").write("\n".join(lines))


def must(cond: bool, msg: str) -> None:
    if not cond:
        print(f"[FAIL] {msg}")
        sys.exit(1)
    print(f"[ok]   {msg}")


NEW_PARAS = """**G1 和 G4 在本数据中观测为 0，但它们在规则上完全可达。** 这两件事必须分开说：

> **逻辑层：C1 ⇒ C3 不成立。** ¬C3 只要求每个因子至少留一道 0 分题。9 个因子共 83 题，
> 容量 Σ(n_k−1) = 74；另有 7 题不属于任何因子（每题最多 4 分）→ ¬C3 时总分上界
> **74 + 28 = 102 ≥ 70**，阳性题数上界 **74 + 7 = 81 > 43**。规则并未排除 G1/G4。
> 仓库已构造并逐条复算两个见证答卷：G1（总分 70 / pst 20 / 最大因子均分 0.923）、
> G4（总分 70 / pst 44 / 0.917），均被判入对应组（`outputs/a/a_rule_witness.json`，
> `logically_reachable: {G1: true, G4: true}`）。

> **经验层：在本样本中 C1 完全被 C3 包含。** P(C3|C1) = 1.000（2,908/2,908，零反例，
> 1,000 次聚类 bootstrap 反例恒为 0），且 φ(C1,C3) = 0.5767 恰好等于边际上界 φ_max = 0.5767。
> 这是**经验蕴含**，不是逻辑必然，也不是数学定理。

**为什么本样本里没有反例**：¬C3 时观测到的总分最高只有 **68 分**，距阈值 70 仅 2 分；
¬C3 且总分 ≥60 的只有 17 条；而所有 C1 记录的最大因子均分最小值恰为 1.000。
把总分推到 70 的常见方式是"大面积 1–2 分"或"少数 4 分"，前者顺带填满多个因子，
后者若集中在同一因子内也立即触发 C3。**这是"总分高"与"某因子被填满"在本量表上
几乎同时发生的应答形态事实**，不是规则推出来的结论。

**影响（两条，不要混成一条）**：
1. 把 G0–G7 当 8 类独立标签去做建模分层，在本数据上会有 2 个空类、浪费自由度。
   正确表述是"6 个可观测类 + 2 个规则可达但本样本空缺的类"。
2. **不能因为"样本里没有"就断定"机制上不可能"**：换人群、换作答分布，G1/G4 完全可能出现。
   R0 规则不得因此被简化，两个分支必须保留。""".split("\n")


# --------------------------------------------------------------------------
# 1. 对外汇报
# --------------------------------------------------------------------------
lines = read_lines(BRIEF)
joined = "\n".join(lines)

if "这两件事必须分开说" in joined and "在数学上不可能存在" not in joined:
    print("[skip] 汇报 §3.1 段落已修正（幂等）")
else:
    must("在数学上不可能存在" in lines[97], f"锚点行 98：{lines[97][:36]}")
    must("一条逻辑蕴含" in lines[107], f"锚点行 108：{lines[107][:36]}")
    lines[97:108] = NEW_PARAS
    print("[ok]   重写 §3.1 核心段落（11 行 -> 新段落）")

if any("1 条逻辑蕴含 + 2 条软约束" in x for x in lines):
    for i, x in enumerate(lines):
        if "1 条逻辑蕴含 + 2 条软约束" in x:
            lines[i] = (
                "| **最硬的三条结论** | ① 本样本中 C1 完全被 C3 包含，但这是**经验蕴含而非逻辑必然**"
                '（G1/G4 规则上可达，见证答卷见 §3.1）；② 题目间的"强关联"大半是标签结构假象；'
                '③ 不存在"某类人的专属好题" |'
            )
            print(f"[ok]   改写 §0 速览表（行 {i + 1}）")
            break
else:
    print("[skip] §0 速览表已修正")

if any("C1⇒C3 严格蕴含" in x for x in lines):
    for i, x in enumerate(lines):
        if "C1⇒C3 严格蕴含" in x:
            lines[i] = (
                "A：不是数据问题，但也不是规则必然。**逻辑层**：¬C3 只要求每个因子留一道 0 分题，"
                "容量 74 分 + 非因子题 28 分 = 102，超过 70，且 pst 上界 81 > 43——规则并未排除 G1/G4，"
                "仓库已构造见证答卷（total 70 / maxfac 0.923 判入 G1）。**经验层**：本样本中 "
                "P(C3|C1)=1.000、零反例，¬C3 时总分最高仅 68。所以正确说法是\"本数据中未观察到\"，"
                "不能推广为\"数学上不可能\"。"
            )
            print(f"[ok]   改写 §10 预答（行 {i + 1}）")
            break
else:
    print("[skip] §10 预答已修正")

write_lines(BRIEF, lines)
print(f"[ok]   写入 {BRIEF.name}")

# --------------------------------------------------------------------------
# 2. 主报告：收紧措辞
# --------------------------------------------------------------------------
rep = read_lines(REPORT)
changed = []
for i, x in enumerate(rep):
    if "规则与作答分布耦合**的必然结果" in x:
        rep[i] = x.replace(
            "规则与作答分布耦合**的必然结果",
            "规则与作答分布在本样本中耦合**的结果",
        )
        if i + 1 < len(rep) and rep[i + 1].startswith("都会有两个空类"):
            rep[i + 1] = "在本数据上都会有两个空类，浪费自由度。"
        changed.append(i + 1)
    if "且是分布必然而非规则禁止" in x:
        rep[i] = x.replace("分布必然", "分布结果")
        changed.append(i + 1)

print(f"[ok]   主报告修改行（1-based）：{changed}")
write_lines(REPORT, rep)
print(f"[ok]   写入 {REPORT.name}")

# --------------------------------------------------------------------------
# 3. 残留检查
# --------------------------------------------------------------------------
BAD = ["数学上不可能", "严格逻辑蕴含", "严格数学蕴含", "数学必然", "1 条逻辑蕴含", "分布必然"]
for p in (REPORT, BRIEF):
    txt = io.open(p, encoding="utf-8").read()
    hits = [b for b in BAD if b in txt]
    print(f"[chk]  {p.name}: 残留 = {hits if hits else '无'}")
