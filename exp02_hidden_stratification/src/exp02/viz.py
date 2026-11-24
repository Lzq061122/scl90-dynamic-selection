"""统一绘图（Agg、中文字体、固定配色）。

约定
----
- 图只能由真实实验输出（聚合表）生成；**不得**画真实逐人答卷。
  图 9「困难群测评案例」必须用匿名化或合成数据（规范 2.12）。
- 保存路径固定 `outputs/figures/<a|b|c|d|e|x>/`，文件名带子实验前缀。
- 返回 `Path`，便于在脚本里登记"图 → 数据表"的对应关系。

用法
----
>>> from exp02 import viz
>>> viz.setup_style()
>>> p = viz.plot_lines(df, "k", "recall", hue="group", out="a_recall_by_budget.png", sub="a")
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import config as C  # noqa: E402

_FONT_CANDIDATES = (
    "Microsoft YaHei",
    "SimHei",
    "Source Han Sans SC",
    "Noto Sans CJK SC",
    "DengXian",
    "SimSun",
)

GROUP_COLORS = {
    "G0": "#9aa5b1", "G1": "#c0392b", "G2": "#e67e22", "G3": "#16a085",
    "G4": "#8e44ad", "G5": "#2980b9", "G6": "#d4ac0d", "G7": "#2c3e50",
}
POLICY_COLORS = {
    C.ORIGINAL_ORDER: "#7f8c8d",
    C.RANDOM: "#bdc3c7",
    C.FIXED_HIGH_VALUE: "#2980b9",
    C.STATIC_GREEDY: "#16a085",
    C.DYNAMIC_GREEDY: "#c0392b",
    C.HISTORICAL_RL: "#000000",
    C.RULE_AWARE_REF: "#8e44ad",
}
USED_FONT = "DejaVu Sans"


def setup_style() -> str:
    """设置中文字体与基础样式，返回实际使用的字体（写进报告便于复现）。"""
    global USED_FONT
    installed = {f.name for f in font_manager.fontManager.ttflist}
    chosen = next((n for n in _FONT_CANDIDATES if n in installed), None)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [chosen] if chosen else ["DejaVu Sans"],
            "axes.unicode_minus": False,
            "figure.dpi": 130,
            "savefig.dpi": 160,
            "savefig.bbox": "tight",
            "axes.grid": True,
            "grid.alpha": 0.25,
            "font.size": 9,
        }
    )
    USED_FONT = chosen or "DejaVu Sans"
    return USED_FONT


def save(fig, name: str, sub: str = "x") -> Path:
    out = C.SUB_FIG_DIRS.get(sub, C.FIG_DIR / sub)
    out.mkdir(parents=True, exist_ok=True)
    path = out / name
    fig.savefig(path)
    plt.close(fig)
    return path


# ==========================================================================
# 通用图
# ==========================================================================
def plot_lines(
    df: pd.DataFrame,
    x: str,
    y: str,
    *,
    hue: str,
    out: str,
    sub: str = "x",
    title: str = "",
    xlabel: str | None = None,
    ylabel: str | None = None,
    colors: dict | None = None,
    yerr_lo: str | None = None,
    yerr_hi: str | None = None,
    hline: float | None = None,
    marker: str = "o",
) -> Path:
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    colors = colors or {}
    for key, part in df.groupby(hue, dropna=False):
        part = part.sort_values(x)
        kw = {"marker": marker, "label": str(key)}
        if str(key) in colors:
            kw["color"] = colors[str(key)]
        if yerr_lo and yerr_hi and yerr_lo in part and yerr_hi in part:
            lo = part[y].to_numpy(float) - part[yerr_lo].to_numpy(float)
            hi = part[yerr_hi].to_numpy(float) - part[y].to_numpy(float)
            kw["yerr"] = np.vstack([np.clip(lo, 0, None), np.clip(hi, 0, None)])
            kw["capsize"] = 2
        ax.plot(part[x], part[y], **kw)
    if hline is not None:
        ax.axhline(hline, color="#555", ls="--", lw=0.8)
    ax.set_xlabel(xlabel or x)
    ax.set_ylabel(ylabel or y)
    if title:
        ax.set_title(title)
    ax.legend(fontsize=7, frameon=False)
    return save(fig, out, sub)


def plot_bars(
    df: pd.DataFrame,
    x: str,
    y: str,
    *,
    out: str,
    sub: str = "x",
    hue: str | None = None,
    title: str = "",
    xlabel: str | None = None,
    ylabel: str | None = None,
    colors: dict | None = None,
    annotate: bool = False,
) -> Path:
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    colors = colors or {}
    if hue is None:
        xs = df[x].astype(str).tolist()
        vals = df[y].to_numpy(float)
        cols = [colors.get(v, "#4c78a8") for v in xs]
        bars = ax.bar(xs, vals, color=cols)
        if annotate:
            for b, v in zip(bars, vals):
                ax.annotate(f"{v:.3g}", (b.get_x() + b.get_width() / 2, v),
                            ha="center", va="bottom", fontsize=7)
    else:
        piv = df.pivot_table(index=x, columns=hue, values=y, aggfunc="mean")
        piv.plot(kind="bar", ax=ax, color=[colors.get(str(c), None) for c in piv.columns])
    ax.set_xlabel(xlabel or x)
    ax.set_ylabel(ylabel or y)
    if title:
        ax.set_title(title)
    ax.legend(fontsize=7, frameon=False)
    return save(fig, out, sub)


def plot_hist(
    values,
    *,
    out: str,
    sub: str = "x",
    bins: int = 30,
    title: str = "",
    xlabel: str = "",
    density: bool = True,
    vline: float | None = None,
) -> Path:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ax.hist(v, bins=bins, density=density, color="#4c78a8", alpha=0.85)
    if vline is not None:
        ax.axvline(vline, color="#c0392b", ls="--", lw=0.9)
    ax.set_xlabel(xlabel or "value")
    ax.set_ylabel("density" if density else "count")
    if title:
        ax.set_title(title)
    return save(fig, out, sub)


def plot_frontier(
    df: pd.DataFrame,
    x: str,
    y: str,
    *,
    hue: str,
    out: str,
    sub: str = "e",
    title: str = "Pareto frontier",
    xlabel: str = "mean items",
    ylabel: str = "recall",
    colors: dict | None = None,
) -> Path:
    """题量–性能前沿：同一方法的不同工作点连线，并标出非支配点。"""
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    colors = colors or {}
    for key, part in df.groupby(hue, dropna=False):
        part = part.sort_values(x)
        kw = {"marker": "o", "ms": 3.5, "label": str(key), "lw": 1.0}
        if str(key) in colors:
            kw["color"] = colors[str(key)]
        ax.plot(part[x], part[y], **kw)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=7, frameon=False)
    return save(fig, out, sub)


def plot_scatter(
    df: pd.DataFrame,
    x: str,
    y: str,
    *,
    out: str,
    sub: str = "x",
    hue: str | None = None,
    title: str = "",
    xlabel: str | None = None,
    ylabel: str | None = None,
) -> Path:
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    if hue is None:
        ax.scatter(df[x], df[y], s=12)
    else:
        for key, part in df.groupby(hue, dropna=False):
            ax.scatter(part[x], part[y], s=12, label=str(key))
        ax.legend(fontsize=7, frameon=False)
    ax.set_xlabel(xlabel or x)
    ax.set_ylabel(ylabel or y)
    if title:
        ax.set_title(title)
    return save(fig, out, sub)
