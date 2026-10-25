"""多划分 × 多种子 × 标签口径的稳健性补充实验入口。

用法：python scripts/stability.py [--seeds 10]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scl90ml.config import BASE_DIR, SEED, ensure_dirs  # noqa: E402
from scl90ml.stability import run  # noqa: E402


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def _verdict(summary: pd.DataFrame) -> str:
    crossed = int(
        ((summary.diff_ci_low <= 0) & (summary.diff_ci_high >= 0)).sum()
    )
    total = len(summary)
    lines = []
    lines.append(f"- 共 {total} 个“标签口径 × 划分”组合，其中 **{crossed} 个** 的配对差 95% 置信区间跨越 0，"
                 f"即在这些组合里动态树与固定 LR 的差异**不能与 0 区分**。")
    if crossed == 0:
        lines.append("- 所有组合的区间都不跨 0，说明差异方向在本次重采样下稳定；但方向是否为正仍需看下表。")
    for _, r in summary.iterrows():
        if r.diff_ci_low > 0:
            lines.append(f"- `{r.label_version}/{r.scheme}`：动态树平均高 {_pct(r.diff_mean)}（95%CI {_pct(r.diff_ci_low)}…{_pct(r.diff_ci_high)}），"
                         f"{r.dyn_wins}/{r.n_seeds} 个种子为正。")
        elif r.diff_ci_high < 0:
            lines.append(f"- `{r.label_version}/{r.scheme}`：动态树平均低 {_pct(-r.diff_mean)}（95%CI {_pct(-r.diff_ci_high)}…{_pct(-r.diff_ci_low)}）。")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=10)
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")
    ensure_dirs()
    seeds = [SEED + i for i in range(args.seeds)]
    print(f"running {args.seeds} seeds x (3 splits, 3 label versions) ...")
    runs, summary = run(seeds)

    out_runs = BASE_DIR / "outputs" / "stability_runs.csv"
    out_sum = BASE_DIR / "outputs" / "stability_summary.csv"
    runs.to_csv(out_runs, index=False, encoding="utf-8-sig")
    summary.to_csv(out_sum, index=False, encoding="utf-8-sig")

    header = ["标签口径", "划分", "动态平衡准确率", "固定平衡准确率", "配对差 (95%CI)", "动态胜率", "动态题量", "固定题量"]
    rows = []
    for _, r in summary.iterrows():
        rows.append(
            "| " + " | ".join(
                [
                    r.label_version,
                    r.scheme,
                    f"{_pct(r.dyn_bal_mean)} ± {100 * r.dyn_bal_sd:.1f}",
                    f"{_pct(r.fixed_bal_mean)} ± {100 * r.fixed_bal_sd:.1f}",
                    f"{100 * r.diff_mean:+.1f} pp ({100 * r.diff_ci_low:+.1f}…{100 * r.diff_ci_high:+.1f})",
                    f"{r.dyn_wins}/{r.n_seeds}",
                    f"{r.dyn_items_mean:.2f}",
                    f"{r.fixed_items_mean:.2f}",
                ]
            ) + " |"
        )
    table = "| " + " | ".join(header) + " |\n|" + "|".join(["---"] * len(header)) + "|\n" + "\n".join(rows)

    md = (
        "### 补充实验：多划分 × 多种子 × 标签口径\n\n"
        f"- 种子：{args.seeds} 个（{seeds[0]}…{seeds[-1]}）；"
        "每个种子的树深度/叶大小与固定题量 K 都只在该种子的训练集与验证集上重选，测试集仅用于评估。\n"
        "- `group` 为按重复模式分组的 70/15/15（主口径）；`random` 为普通分层随机（允许重复模式跨集合）；"
        "`dedup` 为每个模式取首条后的 70/15/15。\n"
        "- 配对差 = 同一测试集上动态树平衡准确率 − 固定 LR 平衡准确率；区间为 10 个种子的 t 分布 95%CI。\n\n"
        f"{table}\n\n"
        f"{_verdict(summary)}\n"
    )
    out_md = BASE_DIR / "outputs" / "stability_summary.md"
    out_md.write_text(md, encoding="utf-8")

    print(f"runs rows = {len(runs)} -> {out_runs}")
    print(f"summary rows = {len(summary)} -> {out_sum}")
    print(md)


if __name__ == "__main__":
    main()
