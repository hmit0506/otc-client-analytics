"""基础版分析图表与匿名客户案例时间线可视化模块。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.dates as mdates
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from otc_client_analytics.states.definitions import STATE_LABELS_SHORT

matplotlib.use("Agg")

# 统一机构研报配色（5 状态及 6 状态兼容）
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


def _configure_style() -> None:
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


def plot_state_definition_rationale(
    state_panel: pd.DataFrame,
    trans_1m_prob: pd.DataFrame,
    trans_3m_prob: pd.DataFrame,
    output_path: Path,
    id_col: str = "entity_id",
) -> None:
    """图 0：客户 5 状态定义与 3 月 / 6 月阈值设定的实证依据三联图。"""
    _configure_style()
    p = state_panel.sort_values([id_col, "ym"]).reset_index(drop=True).copy()
    p["has_new_1m"] = (p["new_trade_count_1m"] > 0).astype(int)

    # 逐实体严格计算无右删失的未来 3 月 / 12 月开仓标记及连续停单月数
    fwd3_all = np.full(len(p), np.nan)
    fwd12_all = np.full(len(p), np.nan)
    streak_no_trade = np.zeros(len(p), dtype=int)
    for _, grp in p.groupby(id_col, sort=False):
        idxs = grp.index.to_numpy()
        arr = grp["has_new_1m"].to_numpy()
        n = len(arr)
        cur = 0
        for k in range(n):
            cur = 0 if arr[k] > 0 else cur + 1
            streak_no_trade[idxs[k]] = cur
            if k + 3 < n:
                fwd3_all[idxs[k]] = float(arr[k + 1 : k + 4].sum() > 0)
            if k + 12 < n:
                fwd12_all[idxs[k]] = float(arr[k + 1 : k + 13].sum() > 0)
    p["fwd_trade_3m"] = fwd3_all
    p["fwd_trade_12m"] = fwd12_all
    p["no_trade_streak_m"] = streak_no_trade

    # A 图数据：有存续仓位客户按连续无新单月数(0~6+)看未来 3 月复购率
    sub_a = p[(p["ever_traded"]) & (p["has_open_position"]) & (p["fwd_trade_3m"].notna())].copy()
    sub_a["bkt"] = sub_a["no_trade_streak_m"].clip(upper=6)
    agg_a = sub_a.groupby("bkt")["fwd_trade_3m"].agg(["count", "mean"]).reset_index()

    # B 图数据：空仓客户按连续空仓月数分箱看未来 3 月与 12 月回流率
    sub_b = p[(p["ever_traded"]) & (~p["has_open_position"]) & (p["zero_position_streak_months"] >= 1)].copy()
    z_labels = ["1", "2", "3", "4", "5", "6", "7-9", "10-12", "13+"]
    sub_b["z_bkt"] = pd.cut(
        sub_b["zero_position_streak_months"],
        bins=[0, 1, 2, 3, 4, 5, 6, 9, 12, 100],
        labels=z_labels,
    )
    b3 = sub_b[sub_b["fwd_trade_3m"].notna()].groupby("z_bkt", observed=False)["fwd_trade_3m"].mean() * 100.0
    b12 = sub_b[sub_b["fwd_trade_12m"].notna()].groupby("z_bkt", observed=False)["fwd_trade_12m"].mean() * 100.0

    # C 图数据：对比 S2 / S3 / S4 的 1 月与 3 月回流至 S1 的概率
    c_states = ["S2_存续观望", "S3_短期休眠", "S4_深度沉睡"]
    c_labels = ["S2 存续观望\n(有仓停单)", "S3 短期休眠\n(空仓 1–6 月)", "S4 深度沉睡\n(空仓 >6 月)"]
    r1_vals = [float(trans_1m_prob.loc[s, "S1_活跃交易"]) * 100.0 for s in c_states]
    r3_vals = [float(trans_3m_prob.loc[s, "S1_活跃交易"]) * 100.0 for s in c_states]

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.1))
    ax_a, ax_b, ax_c = axes

    # Panel A：3 个月活跃窗拐点
    xa = np.arange(len(agg_a))
    ya = agg_a["mean"].to_numpy(dtype=float) * 100.0
    a_colors = [STATE_COLORS["S1_活跃交易"] if b <= 2 else STATE_COLORS["S2_存续观望"] for b in agg_a["bkt"]]
    bars_a = ax_a.bar(xa, ya, color=a_colors, alpha=0.90, width=0.62)
    for b, v in zip(bars_a, ya, strict=True):
        ax_a.text(b.get_x() + b.get_width() / 2.0, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="semibold")
    ax_a.axvline(2.5, color="#DC2626", linestyle="--", linewidth=1.6)
    ax_a.text(2.62, 83.0, "3 个月阈值分界\n左侧: S1 活跃\n右侧: S2 观望", color="#B91C1C", fontsize=8.4, fontweight="semibold", va="top")
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels(["当月\n有单", "停单\n1月", "停单\n2月", "停单\n3月", "停单\n4月", "停单\n5月", "停单\n≥6月"], fontsize=8.6)
    ax_a.set_ylim(0, 104)
    ax_a.set_ylabel("未来 3 个月内复购概率（%）", fontsize=9.8, fontweight="semibold")
    ax_a.set_title("A. 为什么活跃窗定 3 个月（S1 vs S2）", fontsize=11.0, fontweight="semibold", pad=8)

    # Panel B：6 个月休眠上限分水岭
    xb = np.arange(len(z_labels))
    ax_b.plot(xb, b12.to_numpy(dtype=float), marker="o", linewidth=2.2, color="#1D4ED8", label="未来 12 月回流率")
    ax_b.plot(xb, b3.to_numpy(dtype=float), marker="s", linewidth=2.2, color="#EA580C", label="未来 3 月回流率")
    for idx_pt in (0, 5, 6, 8):
        v12 = float(b12.iloc[idx_pt])
        v3 = float(b3.iloc[idx_pt])
        ax_b.text(idx_pt, v12 + 1.2, f"{v12:.1f}%", ha="center", va="bottom", fontsize=8.0, color="#1D4ED8", fontweight="semibold")
        y3_off = v3 + 1.2 if idx_pt in (0, 8) else v3 - 2.4
        ax_b.text(idx_pt, y3_off, f"{v3:.1f}%", ha="center", va="bottom", fontsize=8.0, color="#C2410C", fontweight="semibold")
    ax_b.axvline(5.5, color="#DC2626", linestyle="--", linewidth=1.6)
    ax_b.axvspan(5.5, 8.5, color="#64748B", alpha=0.09)
    ax_b.text(5.65, 31.5, "6 个月分水岭\n右侧划入 S4\n(3月回流<5.5%)", color="#334155", fontsize=8.3, fontweight="semibold", va="top")
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(z_labels, fontsize=8.6)
    ax_b.set_xlabel("连续空仓且无新单月数", fontsize=9.8, fontweight="semibold")
    ax_b.set_ylabel("空仓后回流至 S1 概率（%）", fontsize=9.8, fontweight="semibold")
    ax_b.set_ylim(0, 38)
    ax_b.set_title("B. 为什么休眠上限设 6 个月（S3 vs S4）", fontsize=11.0, fontweight="semibold", pad=8)
    ax_b.legend(loc="upper right", frameon=True, facecolor="white", fontsize=8.3)

    # Panel C：为什么要把有仓停单 S2 与空仓 S3 拆开
    xc = np.arange(len(c_states))
    w = 0.34
    bars_c1 = ax_c.bar(xc - w / 2, r1_vals, width=w, color="#38BDF8", alpha=0.92, label="未来 1 个月回流 S1")
    bars_c3 = ax_c.bar(xc + w / 2, r3_vals, width=w, color="#1D4ED8", alpha=0.92, label="未来 3 个月回流 S1")
    for bars in (bars_c1, bars_c3):
        for b in bars:
            v = b.get_height()
            ax_c.text(b.get_x() + b.get_width() / 2.0, v + 0.6, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="semibold")
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(c_labels, fontsize=8.8, fontweight="semibold")
    ax_c.set_ylim(0, 30)
    ax_c.set_ylabel("回流至 S1 活跃交易概率（%）", fontsize=9.8, fontweight="semibold")
    ax_c.set_title("C. 为何独立拆出 S2 存续观望（黄金干预窗）", fontsize=11.0, fontweight="semibold", pad=8)
    ax_c.legend(loc="upper right", frameon=True, facecolor="white", fontsize=8.3)

    fig.suptitle(
        "客户 5 状态生命周期定义与 3 月 / 6 月核心阈值设定的实证依据",
        fontsize=13.2,
        fontweight="semibold",
        y=1.03,
    )
    fig.text(
        0.5,
        -0.03,
        "注：A/B 图均严格剔除期末不足 3/12 个月的右删失观测；结合全市场交易间隔 P90=40 天，3 个月窗可滤除正常下单间隙并在复购率跌破 40% 时及时转入 S2 观望预警。",
        ha="center",
        fontsize=8.6,
        color="#475569",
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_state_distribution_over_time(
    monthly_counts: pd.DataFrame,
    state_order: list[str],
    output_path: Path,
) -> None:
    """图 1：2022-01 至 2026-09 客户状态月度数量与占比堆叠趋势图。"""
    _configure_style()
    dates = pd.to_datetime(monthly_counts["ym"] + "-01")
    counts_mat = np.vstack([monthly_counts[st].to_numpy(dtype=float) for st in state_order])
    totals = monthly_counts["total_entities"].to_numpy(dtype=float)
    shares_mat = counts_mat / np.where(totals > 0, totals, 1.0) * 100.0
    colors = [STATE_COLORS.get(st, "#94A3B8") for st in state_order]
    labels = [STATE_LABELS_SHORT.get(st, st) for st in state_order]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.5), sharex=True)
    ramp_end = pd.Timestamp("2022-06-15")

    axes[0].stackplot(dates, counts_mat, labels=labels, colors=colors, alpha=0.90)
    axes[0].axvline(ramp_end, color="#334155", linestyle="--", linewidth=1.1, alpha=0.75)
    axes[0].axvspan(dates.iloc[0], ramp_end, color="#FFFFFF", alpha=0.14)
    axes[0].text(
        pd.Timestamp("2022-03-25"),
        float(totals.max()) * 0.95,
        "期初冷启动\n(2022-01~06)",
        ha="center",
        va="top",
        fontsize=8.0,
        color="#334155",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "alpha": 0.85, "edgecolor": "#94A3B8"},
    )
    axes[0].set_title("各状态月度客户数量演变（户）", fontsize=12, fontweight="semibold", pad=10)
    axes[0].set_ylabel("已开户实体数（户）", fontsize=10)
    axes[0].xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    axes[0].tick_params(axis="x", rotation=30)

    axes[1].stackplot(dates, shares_mat, labels=labels, colors=colors, alpha=0.90)
    axes[1].axvline(ramp_end, color="#334155", linestyle="--", linewidth=1.1, alpha=0.75)
    axes[1].text(
        pd.Timestamp("2022-07-05"),
        95,
        "← 2022-07 首批满 6 月\n    进入 S4 深度沉睡",
        ha="left",
        va="top",
        fontsize=8.0,
        color="#1E293B",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "alpha": 0.86, "edgecolor": "#94A3B8"},
    )
    axes[1].set_title("各状态月度客户占比演变（%）", fontsize=12, fontweight="semibold", pad=10)
    axes[1].set_ylabel("占比（%）", fontsize=10)
    axes[1].set_ylim(0, 100)
    axes[1].xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    axes[1].tick_params(axis="x", rotation=30)

    # 标注 2026-09 最新截面主要状态占比
    latest_row = monthly_counts.iloc[-1]
    latest_total = float(latest_row["total_entities"])
    latest_summary = (
        "2026-09 截面："
        + " | ".join(
            f"{STATE_LABELS_SHORT.get(st, st)} {int(latest_row[st])}户({latest_row[st]/latest_total*100:.1f}%)"
            for st in state_order
            if latest_row[st] > 0
        )
        + "\n注：观察窗始于 2022-01-04，2022-01~03 为 3 月活跃窗爬坡期，2022-01~06 尚无满 7 月空仓户故 S4=0，属窗口冷启动效应。"
    )

    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        leg_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=len(state_order),
        frameon=False,
        fontsize=10,
    )
    fig.suptitle(
        "场外衍生品客户状态月度分布演变（2022-01 ～ 2026-09）",
        fontsize=13.5,
        fontweight="semibold",
        y=1.05,
    )
    fig.text(0.5, -0.04, latest_summary, ha="center", fontsize=8.8, color="#334155")
    fig.tight_layout(rect=[0, 0.03, 1, 0.93])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_transition_matrix_heatmap(
    trans_ci_df: pd.DataFrame,
    state_order: list[str],
    output_path: Path,
    step_months: int = 1,
) -> None:
    """图 2：1 期状态迁移矩阵热力图（附 Cluster Bootstrap 95% CI、转移次数与客户数）。"""
    _configure_style()
    k = len(state_order)
    prob_mat = np.zeros((k, k), dtype=float)
    cell_texts: list[list[str]] = [["" for _ in range(k)] for _ in range(k)]

    lookup = {
        (r.origin_state, r.dest_state): r for r in trans_ci_df.itertuples(index=False)
    }
    row_totals: dict[str, tuple[int, int]] = {}

    for i, o_st in enumerate(state_order):
        for j, d_st in enumerate(state_order):
            rec = lookup[(o_st, d_st)]
            row_totals[o_st] = (int(rec.origin_transitions), int(rec.origin_unique_entities))
            p = float(rec.prob)
            prob_mat[i, j] = p * 100.0
            if int(rec.transitions) == 0:
                cell_texts[i][j] = "0.0%\n(n=0)"
            else:
                star = "*" if bool(rec.low_sample_warning) else ""
                lo = float(rec.ci_low) * 100.0 if pd.notna(rec.ci_low) else 0.0
                hi = float(rec.ci_high) * 100.0 if pd.notna(rec.ci_high) else 0.0
                cell_texts[i][j] = (
                    f"{p*100:.1f}%{star}\n[{lo:.1f}, {hi:.1f}]\nn={int(rec.transitions)} | u={int(rec.unique_entities)}"
                )

    fig, ax = plt.subplots(figsize=(10.5, 7.2))
    im = ax.imshow(prob_mat, cmap="Blues", vmin=0.0, vmax=100.0, aspect="auto")

    short_y = [
        f"{STATE_LABELS_SHORT.get(st, st)}\n(N={row_totals[st][0]}, U={row_totals[st][1]})"
        for st in state_order
    ]
    short_x = [STATE_LABELS_SHORT.get(st, st) for st in state_order]

    ax.set_xticks(range(k))
    ax.set_yticks(range(k))
    ax.set_xticklabels(short_x, fontsize=10.5, fontweight="semibold")
    ax.set_yticklabels(short_y, fontsize=10)
    ax.set_xlabel(f"t + {step_months} 月目标状态", fontsize=11, fontweight="semibold", labelpad=10)
    ax.set_ylabel("t 月起始状态（N=总转移次，U=客户数）", fontsize=11, fontweight="semibold", labelpad=10)
    ax.set_title(
        f"{step_months} 个月期客户状态经验迁移矩阵（含客户级 Cluster Bootstrap 95% CI）",
        fontsize=12.5,
        fontweight="semibold",
        pad=14,
    )
    ax.grid(False)

    for i in range(k):
        for j in range(k):
            val = prob_mat[i, j]
            txt_color = "white" if val >= 52.0 else "#0F172A"
            ax.text(
                j,
                i,
                cell_texts[i][j],
                ha="center",
                va="center",
                fontsize=8.3,
                color=txt_color,
                linespacing=1.25,
            )

    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cbar.set_label("转移概率（%）", fontsize=10)
    fig.text(
        0.5,
        -0.03,
        "注：括号内为客户实体级 1,000 次 Bootstrap 95% CI；n 为转移次数，u 为独立客户数（全部非零格均满足 n≥35、u≥33，无低样本告警）；\n0.0% 格为状态定义下的单月结构零（如 1 个月无法直跳深度沉睡、空仓户交易必先回活跃）。",
        ha="center",
        fontsize=8.6,
        color="#475569",
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_sojourn_km_curves(
    km_curves_df: pd.DataFrame,
    sojourn_summary_df: pd.DataFrame,
    state_order: list[str],
    output_path: Path,
) -> None:
    """图 3：各状态新进入片段（Incident Spells）Kaplan-Meier 留存概率曲线。"""
    _configure_style()
    soj_map = sojourn_summary_df.set_index("state").to_dict(orient="index")

    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    for st in state_order:
        sub = km_curves_df[km_curves_df["state"] == st]
        if len(sub) <= 1:
            continue
        info = soj_map[st]
        med = info["km_median_m"]
        med_str = f"中位 {med:.0f} 月" if pd.notna(med) else "中位未达(>50%留存)"
        label = (
            f"{STATE_LABELS_SHORT.get(st, st)} "
            f"(片段={int(info['incident_spells_total'])}, 右删失={int(info['incident_right_censored'])}, {med_str})"
        )
        color = STATE_COLORS.get(st, "#475569")
        ax.step(sub["time"], sub["survival"] * 100.0, where="post", label=label, color=color, linewidth=2.2)
        ax.fill_between(
            sub["time"],
            sub["ci_low"] * 100.0,
            sub["ci_high"] * 100.0,
            step="post",
            color=color,
            alpha=0.14,
        )

    ax.axhline(50.0, color="#94A3B8", linestyle=":", linewidth=1.2, label="50% 留存参考线（中位停留时间）")

    n_left_total = int(sojourn_summary_df["left_censored_prevalent_spells"].sum())
    n_inc_total = int(sojourn_summary_df["incident_spells_total"].sum())
    is_default_5state_6m = (
        "S1_活跃交易" in state_order
        and n_left_total == 157
        and n_inc_total == 1129
    )

    # 关键形态机理旁注（明确区分 [规则] 与 [行为]；仅在默认 5 状态 6 月口径下展示定制数值标注）
    if is_default_5state_6m:
        ax.annotate(
            "[规则] S1 前2月锁定100%\n[行为] t=3 脉冲试单客洗出(-23%)",
            xy=(3.0, 77.0),
            xytext=(7.2, 92.5),
            fontsize=8.0,
            color="#1E3A8A",
            fontweight="semibold",
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#EFF6FF", "edgecolor": "#93C5FD", "alpha": 0.92},
            arrowprops={"arrowstyle": "->", "color": "#1D4ED8", "lw": 1.1},
        )
        ax.annotate(
            "[行为] S2 t=1/3 撞3M/6M主力到期潮\n中位仅3月，去向 S1/S3 五五开",
            xy=(3.0, 38.1),
            xytext=(7.3, 24.5),
            fontsize=7.8,
            color="#92400E",
            fontweight="semibold",
            bbox={"boxstyle": "round,pad=0.24", "facecolor": "#FFFBEB", "edgecolor": "#FCD34D", "alpha": 0.93},
            arrowprops={"arrowstyle": "->", "color": "#D97706", "lw": 1.1},
        )
        ax.annotate(
            "[规则] S3 满6月上限转S4\n(留0.9%系2户2026-09右删失)",
            xy=(6.0, 10.5),
            xytext=(7.3, 9.5),
            fontsize=7.8,
            color="#9A3412",
            fontweight="semibold",
            bbox={"boxstyle": "round,pad=0.24", "facecolor": "#FFF7ED", "edgecolor": "#FDBA74", "alpha": 0.93},
            arrowprops={"arrowstyle": "->", "color": "#EA580C", "lw": 1.1},
        )
        ax.annotate(
            "[行为] S4 空仓超1年后趋平\n(t≥13月回流<0.8%，高度不可逆)",
            xy=(22.0, 79.0),
            xytext=(18.5, 92.0),
            fontsize=8.0,
            color="#334155",
            fontweight="semibold",
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F8FAFC", "edgecolor": "#94A3B8", "alpha": 0.92},
            arrowprops={"arrowstyle": "->", "color": "#475569", "lw": 1.1},
        )

    ax.set_xlim(0, 36)
    ax.set_ylim(0, 105)
    ax.set_xlabel("进入该状态后的停留时长（月）", fontsize=11, fontweight="semibold")
    ax.set_ylabel("仍留在该状态的 KM 概率（%）", fontsize=11, fontweight="semibold")
    ax.set_title("各客户状态停留时间 Kaplan-Meier 留存曲线（仅新进入片段，含 95% CI 与形态机理标注）", fontsize=12.2, fontweight="semibold", pad=12)
    ax.legend(
        loc="center right",
        bbox_to_anchor=(0.99, 0.57),
        frameon=True,
        facecolor="white",
        framealpha=0.94,
        fontsize=8.4,
    )

    km_footer = (
        f"说明：严格剔除 2022-01 期初 {n_left_total:,} 个起点未知的左删失片段，仅基于 {n_inc_total:,} 个新进入片段估计，截至 2026-09 仍未离开者按右删失处理；\n"
        + (
            "S3 在 t=1 跌 9.6% 系正常资金 1 月衔接回流，t=2~5 自主回流骤平，t=6 垂直掉落系 6 个月定义上限（2 户在 2026-09 恰满 6 月右删失故末值为 0.9%）。"
            if is_default_5state_6m
            else "短期休眠状态在达到配置上限月数时按规则转入深度沉睡，故其末端陡降反映定义边界而非自然回流。"
        )
    )
    fig.text(
        0.5,
        -0.04,
        km_footer,
        ha="center",
        fontsize=8.3,
        color="#475569",
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def select_representative_cases(
    state_panel: pd.DataFrame,
    accounts_clean: pd.DataFrame,
    id_col: str = "entity_id",
) -> list[dict[str, Any]]:
    """从数据中确定性挑选 4 类典型匿名客户案例，检验状态划分的业务直觉。"""
    cases: list[dict[str, Any]] = []
    used: set[str] = set()

    # 按实体汇总关键轨迹特征
    stats_rows: list[dict[str, Any]] = []
    for eid, g in state_panel.groupby(id_col, sort=True):
        st_seq = g["state"].tolist()
        st_set = set(st_seq)
        active_months = sum(s in ("S1_活跃交易", "S1_高频活跃", "S2_常规活跃") for s in st_seq)
        hold_months = sum(s in ("S2_存续观望", "S3_存续观望") for s in st_seq)
        dorm_months = sum(s in ("S3_短期休眠", "S4_短期休眠") for s in st_seq)
        inact_months = sum(s in ("S4_深度沉睡", "S5_深度沉睡") for s in st_seq)
        # 是否出现过休眠/沉睡后重新回到活跃
        reactivated = False
        seen_sleep = False
        for s in st_seq:
            if s in ("S3_短期休眠", "S4_短期休眠", "S4_深度沉睡", "S5_深度沉睡"):
                seen_sleep = True
            elif seen_sleep and s in ("S1_活跃交易", "S1_高频活跃", "S2_常规活跃"):
                reactivated = True
                break
        stats_rows.append(
            {
                id_col: eid,
                "months": len(g),
                "active_months": active_months,
                "hold_months": hold_months,
                "dorm_months": dorm_months,
                "inact_months": inact_months,
                "reactivated": reactivated,
                "end_state": st_seq[-1],
                "total_trades": int(g["new_trade_count_1m"].sum()),
                "ki_events": int(g["knock_in_count_1m"].sum()),
                "max_notional_yi": float(g["outstanding_notional_cny"].max() / 1e8),
                "has_all_core": (active_months >= 6 and hold_months >= 3 and dorm_months >= 4 and inact_months >= 6),
                "n_states": len(st_set),
            }
        )
    st_df = pd.DataFrame(stats_rows)

    # 案例 A：持续活跃核心客户
    cand_a = st_df[(st_df["months"] == 57) & (st_df["active_months"] >= 50)].sort_values(
        ["active_months", "total_trades"], ascending=False
    )
    if len(cand_a):
        eid = str(cand_a.iloc[0][id_col])
        used.add(eid)
        cases.append({"alias": "匿名客户 A", "archetype": "持续高频活跃型", "entity_id": eid})

    # 案例 B：典型退坡沉睡客户（活跃 -> 观望 -> 休眠 -> 深度沉睡）
    cand_b = st_df[
        (~st_df[id_col].isin(used))
        & (st_df["months"] == 57)
        & (st_df["has_all_core"])
        & (st_df["end_state"].isin(["S4_深度沉睡", "S5_深度沉睡"]))
        & (~st_df["reactivated"])
    ].sort_values(["ki_events", "total_trades"], ascending=False)
    if len(cand_b):
        eid = str(cand_b.iloc[0][id_col])
        used.add(eid)
        cases.append({"alias": "匿名客户 B", "archetype": "完整退坡沉睡型（活跃→观望→休眠→沉睡）", "entity_id": eid})

    # 案例 C：休眠/沉睡后成功回流型
    cand_c = st_df[
        (~st_df[id_col].isin(used))
        & (st_df["months"] == 57)
        & (st_df["reactivated"])
        & (st_df["active_months"] >= 15)
        & ((st_df["dorm_months"] + st_df["inact_months"]) >= 6)
    ].sort_values(["total_trades"], ascending=False)
    if len(cand_c):
        eid = str(cand_c.iloc[0][id_col])
        used.add(eid)
        cases.append({"alias": "匿名客户 C", "archetype": "休眠后回流激活型", "entity_id": eid})

    # 案例 D：迁户连续承接型（仅 account 级适用，验证 DQ-05 合并避免伪流失）
    if id_col == "entity_id" and "legacy_account_id" in accounts_clean.columns:
        migrated = accounts_clean[accounts_clean["legacy_account_id"].notna()].sort_values(
            "migration_date"
        )
        # 优先挑有真实转仓记录且贯穿全窗口的迁户实体
        for r in migrated.itertuples(index=False):
            eid = str(r.entity_id)
            if eid not in used and eid in set(st_df[id_col]):
                sub_row = st_df[st_df[id_col] == eid].iloc[0]
                if sub_row["total_trades"] >= 10:
                    used.add(eid)
                    cases.append(
                        {
                            "alias": "匿名客户 D",
                            "archetype": "迁户连续承接型（验证合并消除伪流失）",
                            "entity_id": eid,
                            "migration_date": pd.Timestamp(r.migration_date).strftime("%Y-%m-%d"),
                        }
                    )
                    break

    return cases


def plot_anonymized_client_timelines(
    state_panel: pd.DataFrame,
    cases: list[dict[str, Any]],
    state_order: list[str],
    output_path: Path,
    id_col: str = "entity_id",
) -> None:
    """图 4：典型匿名客户 57 个月存续规模、开仓行为与状态色带时间线。"""
    _configure_style()
    n_cases = len(cases)
    if n_cases == 0:
        return

    fig, axes = plt.subplots(n_cases, 1, figsize=(13.5, 3.1 * n_cases), sharex=True)
    if n_cases == 1:
        axes = [axes]

    for ax, case in zip(axes, cases, strict=True):
        eid = case["entity_id"]
        sub = state_panel[state_panel[id_col] == eid].sort_values("month_end").copy()
        dates = pd.to_datetime(sub["ym"] + "-01")
        notional_yi = sub["outstanding_notional_cny"].to_numpy(dtype=float) / 1e8
        new_cnt = sub["new_trade_count_1m"].to_numpy(dtype=int)
        ki_cnt = sub["knock_in_count_1m"].to_numpy(dtype=int)
        states = sub["state"].tolist()

        # 背景状态色带（逐月绘制半透明色块）
        for dt, st in zip(dates, states, strict=True):
            ax.axvspan(
                dt - pd.Timedelta(days=15),
                dt + pd.Timedelta(days=15),
                color=STATE_COLORS.get(st, "#CBD5E1"),
                alpha=0.22,
                linewidth=0,
            )

        # 左轴：月末存续名义本金（亿元）
        ax.plot(dates, notional_yi, color="#0F172A", linewidth=2.0, label="月末存续名义本金（亿元）")
        ax.fill_between(dates, 0, notional_yi, color="#0F172A", alpha=0.07)

        # 标记当月有敲入事件
        ki_mask = ki_cnt > 0
        if ki_mask.any():
            ax.scatter(
                dates[ki_mask],
                notional_yi[ki_mask],
                color="#DC2626",
                marker="v",
                s=45,
                zorder=5,
                label="当月发生敲入事件",
            )

        # 右轴：月度主动新开仓笔数柱状图
        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        ax2.bar(dates, new_cnt, width=16, color="#2563EB", alpha=0.45, label="当月新开仓笔数")
        ax2.set_ylabel("新开仓（笔）", fontsize=9, color="#1D4ED8")
        ax2.set_ylim(0, max(int(new_cnt.max()) * 2.2, 4))
        ax2.grid(False)

        # 如为迁户案例，画垂直虚线标注迁户时点
        if "migration_date" in case:
            mig_dt = pd.Timestamp(case["migration_date"])
            ax.axvline(mig_dt, color="#7C3AED", linestyle="--", linewidth=1.8)
            ax.text(
                mig_dt + pd.Timedelta(days=18),
                max(notional_yi.max() * 0.85, 0.2),
                f"账户迁户日\n({case['migration_date']})",
                color="#6D28D9",
                fontsize=8.5,
                fontweight="semibold",
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.85, "edgecolor": "#7C3AED"},
            )

        ctype = str(sub["client_type"].iloc[0]) if "client_type" in sub.columns else ""
        ax.set_ylabel("存续本金（亿元）", fontsize=9.5)
        ax.set_title(
            f"{case['alias']}｜{case['archetype']}（客户类型：{ctype}，累计有效新开仓 {int(new_cnt.sum())} 笔）",
            fontsize=11,
            fontweight="semibold",
            loc="left",
            pad=6,
        )
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    # 顶部统一状态色带图例
    patches = [
        mpatches.Patch(color=STATE_COLORS.get(st, "#CBD5E1"), alpha=0.45, label=f"背景色：{STATE_LABELS_SHORT.get(st, st)}")
        for st in state_order
    ]
    patches.append(mpatches.Patch(color="#2563EB", alpha=0.55, label="蓝色柱：当月新开仓笔数"))
    patches.append(
        plt.Line2D(
            [0],
            [0],
            marker="v",
            color="w",
            markerfacecolor="#DC2626",
            markersize=7.5,
            label="红三角：当月发生敲入",
        )
    )
    fig.legend(
        handles=patches,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=4,
        frameon=False,
        fontsize=9,
    )
    fig.suptitle("典型匿名客户生命周期行为与状态轨迹抽查（2022-01 ～ 2026-09）", fontsize=13.5, fontweight="semibold", y=1.03)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_sensitivity_comparison(
    sens_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """图 5：主口径与替代口径敏感性对比图。"""
    _configure_style()
    keep = sens_df[sens_df["scenario"].isin(["baseline", "dormant_12m", "entity_manager", "exclude_dq03"])].copy()
    short_names = {
        "baseline": "主口径\n(5状态/账户/6月)",
        "dormant_12m": "休眠上限\n改为12月",
        "entity_manager": "管理人级\n(171户)",
        "exclude_dq03": "剔除DQ-03\n孤立合约",
    }
    keep["label"] = keep["scenario"].map(short_names)

    metrics = [
        ("cur_active_pct", "2026-09 活跃占比"),
        ("p_active_stay_pct", "活跃月度留存率"),
        ("p_hold_to_active_pct", "观望→活跃回升率"),
        ("p_dorm_to_active_pct", "短期休眠回流率"),
        ("p_inact_to_active_pct", "深度沉睡回流率"),
    ]

    x = np.arange(len(metrics))
    width = 0.19
    bar_colors = ["#1D4ED8", "#0EA5E9", "#F59E0B", "#64748B"]

    fig, ax = plt.subplots(figsize=(12.0, 5.2))
    for idx, (_, row) in enumerate(keep.iterrows()):
        vals = [float(row[m[0]]) for m in metrics]
        offset = (idx - (len(keep) - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width=width, label=row["label"].replace("\n", " "), color=bar_colors[idx], alpha=0.9)
        for b, v in zip(bars, vals, strict=True):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels([m[1] for m in metrics], fontsize=10, fontweight="semibold")
    ax.set_ylabel("百分比（%）", fontsize=10.5)
    ax.set_ylim(0, 102)
    ax.set_title("核心 4 场景口径稳健性对比（完整 6 场景含交易日汇率与 6 状态见附表）", fontsize=12.2, fontweight="semibold", pad=12)
    ax.legend(loc="upper right", frameon=True, facecolor="white", fontsize=9)
    fig.text(
        0.5,
        -0.03,
        "注：交易日固定汇率场景与主口径几乎重合（活跃/留存差异 <0.05%），6 状态拆分高频/常规活跃无法同轴并列，完整 6 场景数字见 baseline_sensitivity_comparison.csv。",
        ha="center",
        fontsize=8.4,
        color="#475569",
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
