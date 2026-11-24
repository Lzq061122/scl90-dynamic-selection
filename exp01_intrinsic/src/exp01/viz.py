"""统一绘图设置：中文字体、配色、保存约定。

所有图必须由真实实验输出生成；保存路径固定为 outputs/figures/<子实验>/。
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

from .config import FIG_DIR, SUB_FIG_DIRS  # noqa: E402

_FONT_CANDIDATES = (
    "Microsoft YaHei",
    "SimHei",
    "Source Han Sans SC",
    "Noto Sans CJK SC",
    "DengXian",
    "SimSun",
)


def setup_style() -> str:
    """设置中文字体，返回实际使用的字体名（写进报告便于复现）。"""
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
    return chosen or "DejaVu Sans"


GROUP_COLORS = {
    "G0": "#9aa5b1",
    "G1": "#c0392b",
    "G2": "#e67e22",
    "G3": "#16a085",
    "G4": "#8e44ad",
    "G5": "#2980b9",
    "G6": "#d4ac0d",
    "G7": "#2c3e50",
}


def save(fig, name: str, sub: str = "x") -> Path:
    out = SUB_FIG_DIRS.get(sub, FIG_DIR / sub)
    out.mkdir(parents=True, exist_ok=True)
    path = out / name
    fig.savefig(path)
    plt.close(fig)
    return path
