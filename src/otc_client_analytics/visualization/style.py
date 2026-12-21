"""全项目统一图表配色与 Matplotlib 样式配置。"""

from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt

matplotlib.use("Agg")

# 统一机构研报配色（5 状态与 6 状态兼容）
STATE_COLORS: dict[str, str] = {
    "S0_未激活": "#CBD5E1",
    "S1_活跃交易": "#1D4ED8",
    "S1_高频活跃": "#1E3A8A",
    "S2_常规活跃": "#3B82F6",
    "S2_存续观望": "#F59E0B",
    "S3_存续观望": "#F59E0B",
    "S3_短期休眠": "#EA580C",
    "S4_短期休眠": "#EA580C",
    "S4_深度沉睡": "#64748B",
    "S5_深度沉睡": "#64748B",
}


def configure_plot_style() -> None:
    """配置统一中文字体、分辨率与极简坐标轴样式。"""
    plt.rcParams.update(
        {
            "font.sans-serif": ["PingFang SC", "Heiti SC", "Hiragino Sans GB", "STHeiti", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "figure.dpi": 180,
            "savefig.dpi": 180,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )
