"""第 3 周深化版可视化模块（fig10～fig13：外生模型与特征块检验、S4 回流突破、续作分化与 S2 归因、外生冲击个案轨迹）。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.dates as mdates
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

from otc_client_analytics.models.rollover import cluster_bootstrap_rate
from otc_client_analytics.states.definitions import STATE_LABELS_SHORT
from otc_client_analytics.visualization.baseline_plots import STATE_COLORS

matplotlib.use("Agg")

DEEPENING_MODEL_LABELS: dict[str, str] = {
    "M2_endogenous_logit": "M2 纯内生 Logit\n(34 维)",
    "M3_endogenous_gbdt": "M3 纯内生 GBDT\n(34 维)",
    "M4_deepening_logit": "M4 全量深化 Logit\n(62 维)",
    "M5_deepening_gbdt": "M5 全量深化 GBDT\n(62 维)",
}

DEEPENING_MODEL_COLORS: dict[str, str] = {
    "M2_endogenous_logit": "#64748B",
    "M3_endogenous_gbdt": "#0EA5E9",
    "M4_deepening_logit": "#1D4ED8",
    "M5_deepening_gbdt": "#0F766E",
}

BLOCK_CN: dict[str, str] = {
    "maturity_schedule": "到期排期 (内生)",
    "rating_and_aum": "历史时点评级与季末AUM (外生)",
    "lifecycle_stress": "敲入与平仓压力 (内生)",
    "trading_momentum": "开仓动能与峰值比 (内生)",
    "market_regime": "外部市场与标的回撤 (外生)",
    "product_and_history": "产品结构与历史 (内生静态)",
    "client_profile": "客户静态画像 (外生静态)",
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
            "grid.alpha": 0.24,
            "grid.linestyle": "--",
        }
    )


def plot_deepening_model_and_blocks(
    overall_df: pd.DataFrame,
    origin_df: pd.DataFrame,
    forward_df: pd.DataFrame,
    ablation_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """图 10：深化版 3 个月预测主模型增益（全局 + S2/S4 分起点）与前向增量/留一消融双视角块检验。"""
    _configure_style()
    fig, axes = plt.subplots(1, 2, figsize=(15.6, 6.2), gridspec_kw={"width_ratios": [1.02, 1.18]})

    # ── 左图 A：3 个月外推全局与关键起点（S2、S4）Log-Loss 对比 ──
    ax = axes[0]
    models = [
        "M2_endogenous_logit",
        "M3_endogenous_gbdt",
        "M4_deepening_logit",
        "M5_deepening_gbdt",
    ]
    groups = ["全局 5 状态\n(n=6,416)", "S2 存续观望\n(n=565)", "S4 深度沉睡\n(n=2,673)"]
    x = np.arange(len(groups)) * 1.12
    width = 0.21

    for idx, m_name in enumerate(models):
        ov_row = overall_df[(overall_df["horizon_m"] == 3) & (overall_df["model"] == m_name)].iloc[0]
        s2_row = origin_df[
            (origin_df["horizon_m"] == 3)
            & (origin_df["model"] == m_name)
            & (origin_df["origin_state"] == "S2_存续观望")
        ].iloc[0]
        s4_row = origin_df[
            (origin_df["horizon_m"] == 3)
            & (origin_df["model"] == m_name)
            & (origin_df["origin_state"] == "S4_深度沉睡")
        ].iloc[0]

        vals = [float(ov_row["log_loss"]), float(s2_row["log_loss"]), float(s4_row["log_loss"])]
        sigs = [
            ("**" if ov_row["sig_better_than_m3"] else ("*" if ov_row["sig_better_than_m2"] else "")),
            ("**" if s2_row["sig_better_than_m3"] else ("*" if s2_row["sig_better_than_m2"] else "")),
            ("**" if s4_row["sig_better_than_m3"] else ("*" if s4_row["sig_better_than_m2"] else "")),
        ]
        offset = (idx - 1.5) * width
        bars = ax.bar(
            x + offset,
            vals,
            width=width,
            color=DEEPENING_MODEL_COLORS[m_name],
            alpha=0.92,
            label=DEEPENING_MODEL_LABELS[m_name].replace("\n", " "),
        )
        y_stagger = 0.012 if idx % 2 == 0 else 0.036
        for b, v, s_mark in zip(bars, vals, sigs, strict=True):
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                v + y_stagger,
                f"{v:.3f}{s_mark}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="semibold",
                color="#0F172A",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=10.0, fontweight="semibold")
    ax.set_ylabel("样本外 3 个月 Multi-class Log-Loss（越低越好）", fontsize=9.8, fontweight="semibold")
    ax.set_ylim(0, 0.99)
    ax.set_title("A. 3 个月预测全局与关键起点改善（纯内生 vs 全量深化）", fontsize=11.3, fontweight="semibold", pad=10)
    ax.legend(loc="upper right", frameon=True, facecolor="white", fontsize=8.3)

    ax.annotate(
        "M5 全面突破：\n全局 -0.013 vs M3**\nS2 准确率 65.0%→67.6%\nS4 首次显著战胜 M0/M2/M3",
        xy=(x[2] + 1.5 * width, 0.165),
        xytext=(x[1] + 0.50, 0.44),
        fontsize=8.1,
        color="#0F766E",
        fontweight="semibold",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F0FDFA", "edgecolor": "#0F766E", "alpha": 0.96},
        arrowprops={"arrowstyle": "->", "color": "#0F766E", "lw": 1.15},
    )

    # ── 右图 B：双视角特征块检验（前向增量 ΔLL vs M2 + 留一消融 ΔLL vs M4 Full）──
    ax2 = axes[1]
    fwd3 = forward_df[forward_df["horizon_m"] == 3].sort_values("delta_ll_vs_m2", ascending=True).copy()
    abl3 = ablation_df[ablation_df["horizon_m"] == 3].sort_values("delta_ll_vs_full", ascending=False).copy()

    # 统一画在同一森林图：上方 7 行=留一剔除式消融（>0 不可替代），下方 3 行=前向增量对照（<0 显著增效）
    rows_plot: list[dict[str, Any]] = []
    for _, r in abl3.iterrows():
        rows_plot.append(
            {
                "label": f"[消融] M4 − {BLOCK_CN.get(r['dropped_block'], r['dropped_block'])}",
                "val": float(r["delta_ll_vs_full"]),
                "lo": float(r["delta_ll_vs_full_ci_low"]),
                "hi": float(r["delta_ll_vs_full_ci_high"]),
                "kind": "abl_hurt"
                if r["sig_hurts_when_dropped"]
                else ("abl_help" if r["sig_helps_when_dropped"] else "abl_ns"),
                "section": "ablation",
            }
        )
    for _, r in fwd3.iterrows():
        rows_plot.append(
            {
                "label": f"[增量] M2 + {BLOCK_CN.get(r['added_block'], r['added_block'])}",
                "val": float(r["delta_ll_vs_m2"]),
                "lo": float(r["delta_ll_vs_m2_ci_low"]),
                "hi": float(r["delta_ll_vs_m2_ci_high"]),
                "kind": "fwd_good"
                if r["sig_better_than_m2"]
                else ("fwd_bad" if float(r["delta_ll_vs_m2_ci_low"]) > 0.0 else "fwd_ns"),
                "section": "forward",
            }
        )

    # 从上到下排布，中间留 0.9 间隔线
    y_positions = [10.8, 9.8, 8.8, 7.8, 6.8, 5.8, 4.8, 3.0, 2.0, 1.0]
    color_map = {
        "abl_hurt": "#0F766E",  # 剔除显著恶化 -> 不可替代（绿）
        "abl_help": "#DC2626",  # 剔除显著变好 -> 静态增噪（红）
        "abl_ns": "#64748B",
        "fwd_good": "#1D4ED8",  # 单加显著改善（蓝）
        "fwd_bad": "#DC2626",   # 单加显著恶化（红）
        "fwd_ns": "#64748B",
    }

    ax2.axvline(0.0, color="#334155", lw=1.2, ls="--", zorder=1)
    ax2.axhline(3.9, color="#CBD5E1", lw=1.0, ls="-", zorder=1)

    for y, item in zip(y_positions, rows_plot, strict=True):
        c = color_map[item["kind"]]
        v = item["val"]
        ax2.errorbar(
            v,
            y,
            xerr=[[max(v - item["lo"], 0.0)], [max(item["hi"] - v, 0.0)]],
            fmt="o",
            color=c,
            ecolor=c,
            elinewidth=1.8,
            capsize=3.5,
            markersize=6.2,
            zorder=3,
        )
        txt_x = item["hi"] + 0.0014 if v >= 0 else item["lo"] - 0.0014
        ha = "left" if v >= 0 else "right"
        ax2.text(
            txt_x,
            y,
            f"{v:+.4f}",
            va="center",
            ha=ha,
            fontsize=8.2,
            fontweight="semibold",
            color=c,
        )

    ax2.set_yticks(y_positions)
    ax2.set_yticklabels([r["label"] for r in rows_plot], fontsize=8.4)
    ax2.set_xlim(-0.028, 0.044)
    ax2.set_ylim(0.2, 11.7)
    ax2.set_xlabel("配对 3 个月 ΔLog-Loss 及客户级 95% Bootstrap CI", fontsize=9.6, fontweight="semibold")
    ax2.set_title("B. 留一剔除式消融（上）与前向单块增量（下）结果对比", fontsize=11.3, fontweight="semibold", pad=10)

    ax2.text(
        0.0425,
        11.25,
        "留一消融：>0 表示剔除后损失恶化（不可替代）；<0 表示剔除反改善（增噪）",
        ha="right",
        va="center",
        fontsize=7.8,
        color="#334155",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
    )
    ax2.text(
        0.0425,
        3.48,
        "前向增量：<0 表示单加该外生块显著优于 M2；>0 表示增噪",
        ha="right",
        va="center",
        fontsize=7.8,
        color="#334155",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#EFF6FF", "edgecolor": "#93C5FD"},
    )

    fig.suptitle(
        "图 10｜深化版 3 个月预测增益与两类特征块检验：动态状态/冲击显著有效，静态标签持续增噪",
        fontsize=12.6,
        fontweight="semibold",
        y=0.98,
    )
    fig.text(
        0.012,
        0.010,
        "注：左图 * 表示配对客户级 Cluster Bootstrap 95% 显著优于 M2，** 表示同时显著优于 M2 与 M3（5 折外推 2024-07 至 2026-09）。"
        "右图两类检验结论一致：历史时点评级与季末 AUM 为首位外生驱动块（单加即降 -0.0133 优于全量 M4，剔除显著恶化 +0.0091），"
        "客户静态画像与产品静态历史在两种检验中均为冗余/增噪；外部市场线性主效应温和（-0.0035），但与 AUM/评级在 M5 树模型中产生明显非线性交互。",
        fontsize=8.1,
        color="#475569",
    )
    fig.tight_layout(rect=(0.0, 0.055, 1.0, 0.94))
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_deepening_reactivation_and_drivers(
    oof_by_model_3m: dict[str, pd.DataFrame],
    deep_feature_panel: pd.DataFrame,
    alerts_df: pd.DataFrame,
    output_path: Path,
    id_col: str = "entity_id",
) -> None:
    """图 11：沉睡回流预警 PR 曲线突破（M2→M5）与 S4 外生信号分层实证回流阶梯。"""
    _configure_style()
    fig, axes = plt.subplots(1, 2, figsize=(15.4, 6.0), gridspec_kw={"width_ratios": [1.0, 1.12]})

    # ── 左图 A：3 个月沉睡回流预警 PR 曲线（S3/S4 -> S1）──
    ax = axes[0]
    models = [
        "M2_endogenous_logit",
        "M3_endogenous_gbdt",
        "M4_deepening_logit",
        "M5_deepening_gbdt",
    ]
    styles = {
        "M2_endogenous_logit": {"ls": "--", "lw": 1.8},
        "M3_endogenous_gbdt": {"ls": "-.", "lw": 1.9},
        "M4_deepening_logit": {"ls": "-", "lw": 2.1},
        "M5_deepening_gbdt": {"ls": "-", "lw": 2.7},
    }

    base_rate = 0.0
    m5_top20_pt: tuple[float, float] | None = None
    for m_name in models:
        oof = oof_by_model_3m[m_name]
        sub = oof[oof["origin_state"].isin(["S3_短期休眠", "S4_深度沉睡"])].copy()
        y_true = (sub["target_state_3m"] == "S1_活跃交易").astype(int).to_numpy()
        score = sub["prob_S1_活跃交易"].to_numpy()
        base_rate = float(y_true.mean())

        prec, rec, _ = precision_recall_curve(y_true, score)
        ap = float(average_precision_score(y_true, score))
        al_row = alerts_df[(alerts_df["model"] == m_name) & (alerts_df["task"] == "reactivate_to_active_3m")].iloc[0]
        top20 = float(al_row["top20_capture_pct"])
        lbl = f"{DEEPENING_MODEL_LABELS[m_name].splitlines()[0]} (AP={ap:.3f}, Top20%={top20:.1f}%)"
        ax.plot(rec, prec, color=DEEPENING_MODEL_COLORS[m_name], label=lbl, **styles[m_name])

        if m_name == "M5_deepening_gbdt":
            k_top = max(round(0.20 * len(y_true)), 1)
            order = np.argsort(-score)
            tp_top = int(y_true[order[:k_top]].sum())
            m5_top20_pt = (tp_top / float(y_true.sum()), tp_top / float(k_top))

    ax.axhline(base_rate, color="#94A3B8", ls=":", lw=1.3, label=f"随机基准 (正样本率 {base_rate * 100:.2f}%)")
    if m5_top20_pt is not None:
        ax.scatter([m5_top20_pt[0]], [m5_top20_pt[1]], color="#0F766E", s=55, zorder=5)
        ax.annotate(
            f"M5 Top-20% 唤醒名单\n召回 {m5_top20_pt[0]*100:.1f}% 真实回流\n精确率 {m5_top20_pt[1]*100:.1f}% (Lift 3.08x)",
            xy=m5_top20_pt,
            xytext=(0.50, 0.225),
            fontsize=8.2,
            fontweight="semibold",
            color="#0F766E",
            bbox={"boxstyle": "round,pad=0.34", "facecolor": "#F0FDFA", "edgecolor": "#0F766E"},
            arrowprops={"arrowstyle": "->", "color": "#0F766E", "lw": 1.15},
        )

    ax.annotate(
        "高分峰值（Recall≈0.20）：\nM5 捕捉“AUM扩增+销售上调\n+市场回暖”，精确率达 30.5%",
        xy=(0.20, 0.305),
        xytext=(0.06, 0.405),
        fontsize=7.9,
        color="#1E3A8A",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#EFF6FF", "edgecolor": "#93C5FD"},
        arrowprops={"arrowstyle": "->", "color": "#1D4ED8", "lw": 1.0},
    )

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 0.54)
    ax.set_xlabel("召回率 Recall（真实 3 个月内回流活跃被捕获比例）", fontsize=9.6, fontweight="semibold")
    ax.set_ylabel("精确率 Precision（命中率）", fontsize=9.6, fontweight="semibold")
    ax.set_title("A. 沉睡回流预警 PR 曲线（S3/S4 → S1，n=3,255，正样本 3.59%）", fontsize=11.0, fontweight="semibold", pad=10)
    ax.legend(loc="upper right", frameon=True, facecolor="white", fontsize=8.0)

    # ── 右图 B：S4 深度沉睡按外生信号分层的实证 3 个月回流率（含 95% Cluster Bootstrap CI）──
    ax2 = axes[1]
    s4 = deep_feature_panel[
        (deep_feature_panel["state"] == "S4_深度沉睡") & (deep_feature_panel["target_state_3m"].notna())
    ].copy()
    s4["react"] = (s4["target_state_3m"] == "S1_活跃交易").astype(float)
    s4_win = s4[s4["aum_window_active"] == 1.0].copy()

    strata_defs = [
        ("季末 AUM：归零 (0.0)", s4_win[s4_win["aum_is_zero"] == 1.0], "#DC2626"),
        ("季末 AUM：缺失 (NaN)", s4_win[s4_win["aum_is_missing"] == 1.0], "#94A3B8"),
        (
            "季末 AUM：正规模·环比收缩 (<-2%)",
            s4_win[(s4_win["aum_is_zero"] == 0.0) & (s4_win["aum_is_missing"] == 0.0) & (s4_win["aum_qoq_log_change"] < -0.02)],
            "#F59E0B",
        ),
        (
            "季末 AUM：正规模·平稳 (-2%~+2%)",
            s4_win[
                (s4_win["aum_is_zero"] == 0.0)
                & (s4_win["aum_is_missing"] == 0.0)
                & (s4_win["aum_qoq_log_change"].between(-0.02, 0.02))
            ],
            "#3B82F6",
        ),
        (
            "季末 AUM：正规模·环比扩增 (>+2%)",
            s4_win[(s4_win["aum_is_zero"] == 0.0) & (s4_win["aum_is_missing"] == 0.0) & (s4_win["aum_qoq_log_change"] > 0.02)],
            "#0F766E",
        ),
        ("评级变动：近 6 月无销售上调", s4[s4["rating_upgrade_sales_6m"] == 0.0], "#64748B"),
        ("评级变动：近 6 月销售推动上调", s4[s4["rating_upgrade_sales_6m"] == 1.0], "#0F766E"),
        ("外部市场：标的深度回撤 (<=-15%)", s4[s4["client_mkt_deep_drawdown_flag"] == 1.0], "#D97706"),
        ("外部市场：标的正常市场 (>-15%)", s4[s4["client_mkt_deep_drawdown_flag"] == 0.0], "#2563EB"),
    ]

    y_pos = [9.8, 8.9, 8.0, 7.1, 6.2, 4.7, 3.8, 2.3, 1.4]
    ax2.axhline(5.45, color="#CBD5E1", lw=0.95, ls="-")
    ax2.axhline(3.05, color="#CBD5E1", lw=0.95, ls="-")

    s4_base_rate = float(s4["react"].mean()) * 100.0
    ax2.axvline(s4_base_rate, color="#94A3B8", lw=1.1, ls="--", zorder=1)
    ax2.text(s4_base_rate + 0.35, 10.35, f"S4 均值 {s4_base_rate:.1f}%", fontsize=7.8, color="#64748B")

    labels_y = []
    for y, (lbl, sub, col) in zip(y_pos, strata_defs, strict=True):
        st = cluster_bootstrap_rate(sub["react"].to_numpy(), sub[id_col].to_numpy(), n_resamples=1000, seed=42)
        r_pct = float(st["rate"]) * 100.0
        lo_pct = float(st["ci_low"]) * 100.0
        hi_pct = float(st["ci_high"]) * 100.0
        ax2.barh(y, r_pct, height=0.58, color=col, alpha=0.86, zorder=2)
        ax2.errorbar(
            r_pct,
            y,
            xerr=[[max(r_pct - lo_pct, 0.0)], [max(hi_pct - r_pct, 0.0)]],
            fmt="none",
            ecolor="#1E293B",
            elinewidth=1.25,
            capsize=2.8,
            zorder=3,
        )
        txt_x = hi_pct + 0.55 if hi_pct > 0 else 0.55
        ax2.text(
            txt_x,
            y,
            f"{r_pct:.1f}%  (n={st['n_events']:,}, {st['n_entities']}户)",
            va="center",
            ha="left",
            fontsize=8.0,
            fontweight="semibold",
            color="#0F172A",
        )
        labels_y.append(lbl)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels_y, fontsize=8.4)
    ax2.set_xlim(0.0, 32.5)
    ax2.set_ylim(0.7, 10.7)
    ax2.set_xlabel("S4 深度沉睡客户 3 个月实际回流率 (%) 及客户级 95% CI", fontsize=9.6, fontweight="semibold")
    ax2.set_title("B. 外生信号如何区分 S4 沉睡客群（分组实际回流率）", fontsize=11.0, fontweight="semibold", pad=10)

    ax2.annotate(
        "0/783 零回流！\nAUM 归零精准识别\n25% 退出客户，减少无效外呼",
        xy=(11.0, 9.8),
        xytext=(18.2, 8.75),
        fontsize=8.0,
        fontweight="semibold",
        color="#B91C1C",
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "#FEF2F2", "edgecolor": "#F87171"},
        arrowprops={"arrowstyle": "->", "color": "#DC2626", "lw": 1.05},
    )

    fig.suptitle(
        "图 11｜沉睡回流预警突破内生瓶颈（Top-20% 捕获 61.5%、Lift 3.08x）：AUM 归零排除退出客户，扩增与上调锁定高回流群体",
        fontsize=12.0,
        fontweight="semibold",
        y=0.98,
    )
    fig.text(
        0.012,
        0.010,
        "注：左图基于 5 折外推 2024-07 至 2026-09 全部 S3/S4 样本，M5 将回流 PR-AUC 由 M2 的 0.071 翻倍提升至 0.160（AUROC 0.797，Brier 显著优于 M2 与 M3）。"
        "右图基于全周期 S4 分组统计（AUM 分组限定 2023-06 起有披露窗口），直观展示 M5 改进来源：AUM 从归零（0.0%）到环比扩增（12.4%）回流率严格递增，"
        "近 6 月销售推动评级上调使回流率跃升 6 倍（2.4%→14.5%），客户偏好标的走出深度回撤使回流率提升 1.8 倍。",
        fontsize=8.0,
        color="#475569",
    )
    fig.tight_layout(rect=(0.0, 0.055, 1.0, 0.94))
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_rollover_and_s2_drift(
    mech_df: pd.DataFrame,
    seg_df: pd.DataFrame,
    s2_yearly_df: pd.DataFrame,
    s2_kitagawa_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """图 12：合约了结后 90 天续作机制断崖与外生梯度（左）+ 2025–2026 年 S2→S3 退出率大幅上升的通道拆分与 Kitagawa 归因（右）。"""
    _configure_style()
    fig, axes = plt.subplots(1, 2, figsize=(15.8, 6.3), gridspec_kw={"width_ratios": [1.12, 1.05]})

    # ── 左图 A：90 天续作率机制断崖与外生梯度 ──
    ax = axes[0]
    m90 = mech_df[mech_df["horizon_days"] == 90]
    s90 = seg_df[seg_df["horizon_days"] == 90]

    def _pick(df: pd.DataFrame, dim: str, st: str) -> pd.Series:
        return df[(df["dimension"] == dim) & (df["stratum"] == st)].iloc[0]

    items = [
        ("非清仓了结（仍有其他存续）", _pick(m90, "book_emptying", "非清仓了结(仍有存续)"), "#2563EB"),
        ("正常到期（MATURITY_未敲入）", _pick(m90, "exit_mechanism", "MATURITY_未敲入"), "#3B82F6"),
        ("止盈敲出（KNOCK_OUT_未敲入）", _pick(m90, "exit_mechanism", "KNOCK_OUT_未敲入"), "#0EA5E9"),
        ("敲入后解套敲出（KNOCK_OUT_曾敲入）", _pick(m90, "exit_mechanism", "KNOCK_OUT_曾敲入"), "#F59E0B"),
        ("敲入承压到期（MATURITY_曾敲入）", _pick(m90, "exit_mechanism", "MATURITY_曾敲入"), "#EA580C"),
        ("清仓式了结（了结后剩余 0 笔）", _pick(m90, "book_emptying", "清仓式了结(剩余0笔)"), "#DC2626"),
        ("清仓 + 敲入到期（极限高危）", _pick(m90, "book_emptying_x_mechanism", "清仓_MATURITY_曾敲入"), "#991B1B"),
        ("近 6 月销售推动上调", _pick(s90, "rating_regime_at_exit", "近6月销售推动上调"), "#0F766E"),
        ("近 6 月风险压降下调", _pick(s90, "rating_regime_at_exit", "近6月风险压降下调"), "#D97706"),
        ("AUM 平稳或增长（2023-06+）", _pick(s90, "aum_regime_at_exit", "AUM平稳或增长"), "#0D9488"),
        ("AUM 环比收缩 <-5%（2023-06+）", _pick(s90, "aum_regime_at_exit", "AUM环比收缩(<-5%)"), "#E11D48"),
    ]

    y_pos = [12.0, 11.1, 10.2, 9.3, 8.4, 7.5, 6.6, 5.0, 4.1, 2.7, 1.8]
    ax.axhline(5.8, color="#CBD5E1", lw=1.0, ls="-")
    ax.axhline(3.4, color="#CBD5E1", lw=0.9, ls=":")

    overall_90 = float(_pick(m90, "overall", "全样本(MATURITY+KNOCK_OUT)")["rollover_any_rate"]) * 100.0
    ax.axvline(overall_90, color="#64748B", lw=1.1, ls="--", zorder=1)
    ax.text(overall_90 - 1.0, 12.6, f"全样本均值 {overall_90:.1f}%", ha="right", fontsize=7.8, color="#475569")

    for y, (_lbl, r, col) in zip(y_pos, items, strict=True):
        rate = float(r["rollover_any_rate"]) * 100.0
        lo = float(r["rollover_any_ci_low"]) * 100.0
        hi = float(r["rollover_any_ci_high"]) * 100.0
        n_ev = int(r["n_events"])
        med_d = float(r["median_days_to_rollover_max_h"])
        ax.barh(y, rate, height=0.60, color=col, alpha=0.87, zorder=2)
        ax.errorbar(
            rate,
            y,
            xerr=[[max(rate - lo, 0.0)], [max(hi - rate, 0.0)]],
            fmt="none",
            ecolor="#0F172A",
            elinewidth=1.2,
            capsize=2.6,
            zorder=3,
        )
        txt_x = hi + 1.2
        ax.text(
            txt_x,
            y,
            f"{rate:.1f}% (n={n_ev:,}, 中位{med_d:.0f}天)",
            va="center",
            ha="left",
            fontsize=7.7,
            fontweight="semibold",
            color="#0F172A",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels([it[0] for it in items], fontsize=8.3)
    ax.set_xlim(0.0, 138.0)
    ax.set_ylim(1.1, 13.0)
    ax.set_xlabel("合约了结后 90 天全口径续作率 (%) 及客户级 95% CI", fontsize=9.6, fontweight="semibold")
    ax.set_title("A. 90 天续作率：清仓与敲入导致大幅回落，外生冲击呈清晰梯度", fontsize=11.0, fontweight="semibold", pad=10)

    ax.text(
        135.5,
        12.45,
        "清仓 × 敲入机制分层",
        ha="right",
        va="center",
        fontsize=7.8,
        color="#334155",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
    )
    ax.text(
        135.5,
        5.55,
        "评级与 AUM 外生冲击分层",
        ha="right",
        va="center",
        fontsize=7.8,
        color="#0F766E",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F0FDFA", "edgecolor": "#99F6E4"},
    )

    # ── 右图 B：2022–2026 年 S2→S3 退出率通道拆分 + 结构薄化与 Kitagawa 归因 ──
    ax2 = axes[1]
    yr_order = ["2022", "2023", "2024", "2025", "2026"]
    sub_y = s2_yearly_df[s2_yearly_df["period"].isin(yr_order)].set_index("period").loc[yr_order]

    x = np.arange(len(yr_order))
    w = 0.50
    c_mat = sub_y["exit_share_pure_mat"].to_numpy() * 100.0
    c_ko = sub_y["exit_share_pure_ko"].to_numpy() * 100.0
    c_et = sub_y["exit_share_pure_et"].to_numpy() * 100.0
    c_mix = sub_y["exit_share_mixed"].to_numpy() * 100.0
    tot = sub_y["s2_to_s3_rate"].to_numpy() * 100.0

    ax2.bar(x, c_mat, width=w, color="#3B82F6", alpha=0.88, label="纯正常到期清仓 (pure_MAT)")
    ax2.bar(x, c_ko, width=w, bottom=c_mat, color="#0F766E", alpha=0.90, label="纯止盈敲出清仓 (pure_KO)")
    ax2.bar(x, c_et, width=w, bottom=c_mat + c_ko, color="#F59E0B", alpha=0.90, label="纯主动提前终止 (pure_ET)")
    ax2.bar(x, c_mix, width=w, bottom=c_mat + c_ko + c_et, color="#94A3B8", alpha=0.85, label="混合通道")

    for xi, t_val, n_r in zip(x, tot, sub_y["n_rows"].to_numpy(), strict=True):
        ax2.text(
            xi - (0.18 if xi == 3 else 0.0),
            t_val + 0.65,
            f"{t_val:.1f}%\n(n={int(n_r)})",
            ha="right" if xi == 3 else "center",
            va="bottom",
            fontsize=8.1,
            fontweight="semibold",
            color="#0F172A",
            bbox={"boxstyle": "round,pad=0.12", "facecolor": "white", "edgecolor": "none", "alpha": 0.78}
            if xi == 3
            else None,
        )

    # 双轴叠加两条决定性结构指标线：已敲入存续占比 vs 3月内全到期占比
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.grid(False)
    ki_share = sub_y["share_has_ki_live"].to_numpy() * 100.0
    mat3_share = sub_y["share_all_mature_3m"].to_numpy() * 100.0

    ax2_r.plot(
        x,
        ki_share,
        color="#B91C1C",
        marker="s",
        lw=2.1,
        ls="-",
        label="S2 持已敲入合约占比 (右轴)",
    )
    ax2_r.plot(
        x,
        mat3_share,
        color="#7C3AED",
        marker="^",
        lw=2.0,
        ls="--",
        label="S2 3月内全仓到期占比 (右轴)",
    )

    ax2_r.annotate(
        "2024 敲入锁仓峰值\n78.9% 滞留在 S2",
        xy=(2, ki_share[2]),
        xytext=(0.15, 76.5),
        fontsize=7.8,
        fontweight="semibold",
        color="#B91C1C",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FEF2F2", "edgecolor": "#FCA5A5"},
        arrowprops={"arrowstyle": "->", "color": "#B91C1C", "lw": 1.0},
    )
    ax2_r.annotate(
        "2026 敲入归零 (0%)\n全到期占比升至 42.3%",
        xy=(4, mat3_share[4]),
        xytext=(2.58, 92.5),
        fontsize=7.8,
        fontweight="semibold",
        color="#6D28D9",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F5F3FF", "edgecolor": "#C4B5FD"},
        arrowprops={"arrowstyle": "->", "color": "#7C3AED", "lw": 1.0},
    )

    # Kitagawa 归因总结框
    k25 = s2_kitagawa_df[
        (s2_kitagawa_df["comparison"] == "2025_vs_2022_2024")
        & (s2_kitagawa_df["decomposition_scheme"] == "book_thinness_x_maturity_4cell")
        & (s2_kitagawa_df["stratum"] == "合计(TOTAL)")
    ].iloc[0]
    k26 = s2_kitagawa_df[
        (s2_kitagawa_df["comparison"] == "2026_vs_2022_2024")
        & (s2_kitagawa_df["decomposition_scheme"] == "book_thinness_x_maturity_4cell")
        & (s2_kitagawa_df["stratum"] == "合计(TOTAL)")
    ].iloc[0]
    c25_pct = float(k25["composition_effect"]) / float(k25["rate_delta"]) * 100.0
    c26_pct = float(k26["composition_effect"]) / float(k26["rate_delta"]) * 100.0
    r26_pct = float(k26["rate_effect"]) / float(k26["rate_delta"]) * 100.0

    ax2.text(
        0.02,
        0.975,
        f"Kitagawa 归因（vs 2022–24 均值 8.8%）：\n"
        f"• 2025 (+5.4pp)：{c25_pct:.1f}% 薄仓/短久期结构效应\n"
        f"• 2026 (+15.6pp)：{c26_pct:.1f}% 结构 + {r26_pct:.1f}% 敲出/早赎\n"
        f"• 全市场 90天续作率反升：81.5%(24)→90.5%(26)",
        transform=ax2.transAxes,
        va="top",
        ha="left",
        fontsize=7.6,
        color="#0F172A",
        bbox={"boxstyle": "round,pad=0.30", "facecolor": "#FFFBEB", "edgecolor": "#F59E0B", "alpha": 0.96},
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(yr_order, fontsize=9.8, fontweight="semibold")
    ax2.set_ylabel("S2 次月转 S3 退出率拆分 (%)", fontsize=9.6, fontweight="semibold")
    ax2.set_ylim(0.0, 42.0)
    ax2_r.set_ylabel("S2 存量池结构占比 (%)", fontsize=9.4, fontweight="semibold", color="#475569")
    ax2_r.set_ylim(0.0, 124.0)
    ax2.set_title("B. 2025–2026 年 S2→S3 加速退出的双重驱动归因", fontsize=11.0, fontweight="semibold", pad=32)

    h1, lb1 = ax2.get_legend_handles_labels()
    h2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(
        h1 + h2,
        lb1 + lb2,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=3,
        frameon=True,
        facecolor="white",
        fontsize=7.1,
        columnspacing=0.9,
        handlelength=1.6,
    )

    fig.suptitle(
        "图 12｜合约续作分化与 S2 跨年退出归因：曾敲入+清仓续作率最低，2025–2026 S2 提速源于敲入出清薄仓与止盈敲出",
        fontsize=12.2,
        fontweight="semibold",
        y=0.98,
    )
    fig.text(
        0.012,
        0.010,
        "注：左图严格剔除期末右删失窗口（90 天有效 n=7,368 笔、247 户），全样本 30/60/90 天续作率 76.8%/83.2%/85.5%（T+0 滚续 18.3%、中位间隔 5 天），"
        "近九成续作在 30 天内落地；清仓+敲入到期 90 天续作仅 14.3%（30 天 5.7%）。右图表明 2025–2026 年 S2 退出率上升并非客户流失恶化，"
        "而是 2024 敲入锁仓出清使 S2 池大幅缩容并薄仓化，叠加上涨行情触发纯敲出清仓占比增至 8 倍（0.9%→7.7%）、同时 2026 年 S2→S1 回升至 20.5%。",
        fontsize=8.0,
        color="#475569",
    )
    fig.tight_layout(rect=(0.0, 0.055, 1.0, 0.94))
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def select_deepening_exogenous_cases(
    oof_m2_3m: pd.DataFrame,
    oof_m4_3m: pd.DataFrame,
    oof_m5_3m: pd.DataFrame,
    deep_feature_panel: pd.DataFrame,
    id_col: str = "entity_id",
) -> list[dict[str, Any]]:
    """程序化筛选 3 个最能体现外生信号增量价值的样本外匿名轨迹案例（确保全部来自 OOS 区间）。"""
    ym_col = "origin_ym" if "origin_ym" in oof_m5_3m.columns else "ym"
    m = oof_m5_3m[
        [id_col, ym_col, "origin_state", "target_state_3m", "prob_S1_活跃交易", "prob_S3_短期休眠", "prob_S4_深度沉睡"]
    ].rename(
        columns={
            ym_col: "ym",
            "prob_S1_活跃交易": "m5_p_s1",
            "prob_S3_短期休眠": "m5_p_s3",
            "prob_S4_深度沉睡": "m5_p_s4",
        }
    )
    m = m.merge(
        oof_m4_3m[[id_col, ym_col, "prob_S1_活跃交易", "prob_S3_短期休眠", "prob_S4_深度沉睡"]].rename(
            columns={
                ym_col: "ym",
                "prob_S1_活跃交易": "m4_p_s1",
                "prob_S3_短期休眠": "m4_p_s3",
                "prob_S4_深度沉睡": "m4_p_s4",
            }
        ),
        on=[id_col, "ym"],
    )
    m = m.merge(
        oof_m2_3m[[id_col, ym_col, "prob_S1_活跃交易", "prob_S3_短期休眠", "prob_S4_深度沉睡"]].rename(
            columns={
                ym_col: "ym",
                "prob_S1_活跃交易": "m2_p_s1",
                "prob_S3_短期休眠": "m2_p_s3",
                "prob_S4_深度沉睡": "m2_p_s4",
            }
        ),
        on=[id_col, "ym"],
    )
    feat_cols = [
        id_col,
        "ym",
        "client_type",
        "outstanding_notional_cny",
        "live_contract_count",
        "aum_is_zero",
        "aum_is_missing",
        "log_aum_yi_filled",
        "aum_qoq_log_change",
        "rating_upgrade_sales_6m",
        "rating_downgrade_risk_6m",
        "client_mkt_ret_3m",
        "client_mkt_drawdown_12m",
    ]
    m = m.merge(deep_feature_panel[feat_cols], on=[id_col, "ym"], how="left")
    m["m5_dg"] = m["m5_p_s3"] + m["m5_p_s4"]
    m["m4_dg"] = m["m4_p_s3"] + m["m4_p_s4"]
    m["m2_dg"] = m["m2_p_s3"] + m["m2_p_s4"]

    # 案例 A：S4 深度沉睡 -> S1 回流，外生信号（销售上调 + 正 AUM + 市场回暖）令 M4/M5 均远超 M2
    cand_a = m[
        (m["origin_state"] == "S4_深度沉睡")
        & (m["target_state_3m"] == "S1_活跃交易")
        & (m["rating_upgrade_sales_6m"] == 1.0)
        & (m["m4_p_s1"] >= 0.15)
        & (m["m5_p_s1"] >= 0.18)
    ].copy()
    cand_a["gain"] = cand_a["m5_p_s1"] - cand_a["m2_p_s1"]
    if len(cand_a) == 0:
        cand_a = m[(m["origin_state"] == "S4_深度沉睡") & (m["target_state_3m"] == "S1_活跃交易")].copy()
        cand_a["gain"] = cand_a["m5_p_s1"] - cand_a["m2_p_s1"]
    row_a = cand_a.sort_values(["gain", "ym"], ascending=[False, True]).iloc[0]
    eid_a = str(row_a[id_col])

    # 案例 B：S4 长期 AUM=0.0 零规模退出客户稳定排除（至少 20 个样本外月全程 S4 且无回流，M5 全程维持低概率）
    s4_zero_grp = (
        m[(m["origin_state"] == "S4_深度沉睡") & (m["aum_is_zero"] == 1.0)]
        .groupby(id_col)
        .agg(
            n=("ym", "size"),
            mean_m5=("m5_p_s1", "mean"),
            any_s1=("target_state_3m", lambda s: (s == "S1_活跃交易").any()),
        )
    )
    s4_zero_valid = s4_zero_grp[(s4_zero_grp["n"] >= 20) & (~s4_zero_grp["any_s1"])].sort_values("mean_m5")
    eid_b = str(s4_zero_valid.index[0])

    # 案例 C：仍在 S1/S2 持有大额在手仓位（>=3 亿元）时，AUM 骤降令 M5 提前 3 个月拉响高风险警报而 M2 漏报
    cand_c = m[
        (m["origin_state"].isin(["S1_活跃交易", "S2_存续观望"]))
        & (m["target_state_3m"].isin(["S3_短期休眠", "S4_深度沉睡"]))
        & (m["outstanding_notional_cny"] >= 3.0e8)
        & (m["aum_qoq_log_change"] <= -0.35)
        & (m["m5_dg"] >= 0.55)
        & (m["m2_dg"] <= 0.25)
    ].copy()
    cand_c["gain"] = cand_c["m5_dg"] - cand_c["m2_dg"]
    if len(cand_c) == 0:
        cand_c = m[
            (m["origin_state"].isin(["S1_活跃交易", "S2_存续观望"]))
            & (m["target_state_3m"].isin(["S3_短期休眠", "S4_深度沉睡"]))
            & (m["outstanding_notional_cny"] >= 5.0e7)
        ].copy()
        cand_c["gain"] = cand_c["m5_dg"] - cand_c["m2_dg"]
    row_c = cand_c.sort_values(["gain", "ym"], ascending=[False, True]).iloc[0]
    eid_c = str(row_c[id_col])

    cases = [
        {
            "case_code": "案例 A",
            "role": "沉睡唤醒精准捕捉（S4 → S1）",
            "mode": "reactivation",
            "entity_id": eid_a,
            "trigger_ym": str(row_a["ym"]),
            "df": m[m[id_col] == eid_a].sort_values("ym").reset_index(drop=True),
        },
        {
            "case_code": "案例 B",
            "role": "AUM 归零退出客户稳定排除（全程 S4，零误报）",
            "mode": "reactivation",
            "entity_id": eid_b,
            "trigger_ym": None,
            "df": m[m[id_col] == eid_b].sort_values("ym").reset_index(drop=True),
        },
        {
            "case_code": "案例 C",
            "role": "在盘大仓 AUM 骤降提前 3 个月退坡预警（S1 → S3）",
            "mode": "downgrade",
            "entity_id": eid_c,
            "trigger_ym": str(row_c["ym"]),
            "df": m[m[id_col] == eid_c].sort_values("ym").reset_index(drop=True),
        },
    ]
    return cases


def plot_deepening_exogenous_cases(
    cases: list[dict[str, Any]],
    output_path: Path,
) -> pd.DataFrame:
    """图 13：外生冲击驱动的 3 个样本外匿名客户轨迹对比（纯内生 M2 vs 外生深化 M4/M5）。"""
    _configure_style()
    fig, axes = plt.subplots(3, 1, figsize=(14.4, 10.6), sharex=False)

    audit_frames: list[pd.DataFrame] = []
    for ax, case in zip(axes, cases, strict=True):
        sub = case["df"].copy()
        sub["case_code"] = case["case_code"]
        sub["case_role"] = case["role"]
        audit_frames.append(sub)

        dates = pd.to_datetime(sub["ym"] + "-01")
        mode = case["mode"]
        ct = str(sub["client_type"].iloc[0])

        # 背景色带：当月真实所处状态
        for i in range(len(sub)):
            st = str(sub["origin_state"].iloc[i])
            d0 = dates.iloc[i]
            d1 = d0 + pd.DateOffset(months=1)
            ax.axvspan(d0, d1, color=STATE_COLORS.get(st, "#E2E8F0"), alpha=0.14, lw=0)

        if mode == "reactivation":
            y_m2 = sub["m2_p_s1"].to_numpy() * 100.0
            y_m4 = sub["m4_p_s1"].to_numpy() * 100.0
            y_m5 = sub["m5_p_s1"].to_numpy() * 100.0
            ylabel = "3 个月回流活跃概率\nP(t+3 = S1) (%)"
            ylim_top = 34.0 if case["case_code"] == "案例 A" else 12.0
        else:
            y_m2 = sub["m2_dg"].to_numpy() * 100.0
            y_m4 = sub["m4_dg"].to_numpy() * 100.0
            y_m5 = sub["m5_dg"].to_numpy() * 100.0
            ylabel = "3 个月退坡空仓概率\nP(t+3 ∈ S3/S4) (%)"
            ylim_top = 108.0

        # 仅对 S4/S3 回流段在案例 A 中标注清楚（案例 A 在 2025-12 已变成 S1，为避免混淆只画回流预测在 S3/S4 或截断 y 轴清晰标注）
        if case["case_code"] == "案例 A":
            s4_mask = sub["origin_state"].isin(["S3_短期休眠", "S4_深度沉睡"]).to_numpy()
            y_m2_plot = np.where(s4_mask, y_m2, np.nan)
            y_m4_plot = np.where(s4_mask, y_m4, np.nan)
            y_m5_plot = np.where(s4_mask, y_m5, np.nan)
            ax.plot(dates, y_m2_plot, color="#64748B", ls="--", lw=1.8, marker="o", ms=3.5, label="M2 纯内生 Logit")
            ax.plot(dates, y_m4_plot, color="#1D4ED8", ls="-.", lw=2.0, marker="s", ms=3.5, label="M4 外生深化 Logit")
            ax.plot(dates, y_m5_plot, color="#0F766E", ls="-", lw=2.5, marker="^", ms=4.5, label="M5 外生深化 GBDT")

            trig_ym = case["trigger_ym"]
            trig_row = sub[sub["ym"] == trig_ym].iloc[0]
            trig_dt = pd.to_datetime(trig_ym + "-01")
            react_rows = sub[sub["origin_state"] == "S1_活跃交易"]
            if len(react_rows) > 0:
                first_s1_dt = pd.to_datetime(str(react_rows["ym"].iloc[0]) + "-01")
                ax.axvline(first_s1_dt, color="#0F766E", ls=":", lw=1.6)
                ax.text(
                    first_s1_dt + pd.Timedelta(days=6),
                    13.5,
                    f"{react_rows['ym'].iloc[0]} 真实复购回归 S1\n（S1 期不绘制沉睡回流概率）",
                    fontsize=8.2,
                    fontweight="semibold",
                    color="#0F766E",
                    bbox={"boxstyle": "round,pad=0.28", "facecolor": "#F0FDFA", "edgecolor": "#0F766E"},
                )
            ax.annotate(
                f"{trig_ym} 触发高唤醒信号：\n销售推动评级上调 + AUM恢复(1.64亿)\n+ 标的3M反弹+11.2%\nM5={trig_row['m5_p_s1']*100:.1f}% / M4={trig_row['m4_p_s1']*100:.1f}% vs M2={trig_row['m2_p_s1']*100:.1f}%",
                xy=(trig_dt, float(trig_row["m5_p_s1"]) * 100.0),
                xytext=(pd.to_datetime("2024-11-01"), 17.5),
                fontsize=8.1,
                fontweight="semibold",
                color="#0F766E",
                bbox={"boxstyle": "round,pad=0.32", "facecolor": "#F0FDFA", "edgecolor": "#0F766E"},
                arrowprops={"arrowstyle": "->", "color": "#0F766E", "lw": 1.2},
            )
        elif case["case_code"] == "案例 B":
            ax.plot(dates, y_m2, color="#64748B", ls="--", lw=1.8, marker="o", ms=3.5, label="M2 纯内生 Logit")
            ax.plot(dates, y_m4, color="#1D4ED8", ls="-.", lw=2.0, marker="s", ms=3.5, label="M4 外生深化 Logit")
            ax.plot(dates, y_m5, color="#0F766E", ls="-", lw=2.5, marker="^", ms=4.2, label="M5 外生深化 GBDT")
            ax.text(
                0.02,
                0.78,
                f"全程 25+ 个月季末 AUM = 0.0（规模归零）：即便 2025-10 / 2026-05 行情大涨 +20%，\n"
                f"M5 仍将回流概率稳定控制在均值 {y_m5.mean():.2f}%（最高 {y_m5.max():.2f}%），避免销售无效外呼。",
                transform=ax.transAxes,
                fontsize=8.3,
                fontweight="semibold",
                color="#B91C1C",
                bbox={"boxstyle": "round,pad=0.34", "facecolor": "#FEF2F2", "edgecolor": "#FCA5A5"},
            )
        else:
            ax.plot(dates, y_m2, color="#64748B", ls="--", lw=1.8, marker="o", ms=3.5, label="M2 纯内生 Logit")
            ax.plot(dates, y_m4, color="#1D4ED8", ls="-.", lw=2.0, marker="s", ms=3.5, label="M4 外生深化 Logit")
            ax.plot(dates, y_m5, color="#0F766E", ls="-", lw=2.5, marker="^", ms=4.5, label="M5 外生深化 GBDT")

            # 右轴叠画名义本金（亿元）
            ax_r = ax.twinx()
            ax_r.spines["top"].set_visible(False)
            ax_r.grid(False)
            notional_yi = sub["outstanding_notional_cny"].to_numpy() / 1e8
            ax_r.fill_between(dates, 0, notional_yi, color="#94A3B8", alpha=0.18, label="月末存续本金(亿元, 右轴)")
            ax_r.set_ylabel("月末存续本金 (亿元)", fontsize=8.8, color="#475569")
            ax_r.set_ylim(0, max(float(notional_yi.max()) * 1.25, 2.0))

            trig_ym = case["trigger_ym"]
            trig_row = sub[sub["ym"] == trig_ym].iloc[0]
            trig_dt = pd.to_datetime(trig_ym + "-01")
            s3_rows = sub[(sub["ym"] > trig_ym) & (sub["origin_state"] == "S3_短期休眠")]
            if len(s3_rows) > 0:
                s3_dt = pd.to_datetime(str(s3_rows["ym"].iloc[0]) + "-01")
                ax.axvline(s3_dt, color="#DC2626", ls=":", lw=1.6)
                ax.text(
                    s3_dt + pd.Timedelta(days=6),
                    32.0,
                    f"{s3_rows['ym'].iloc[0]} 真实清仓滑入 S3\n（后随 AUM 续降跌入 S4）",
                    fontsize=8.1,
                    fontweight="semibold",
                    color="#B91C1C",
                    bbox={"boxstyle": "round,pad=0.28", "facecolor": "#FEF2F2", "edgecolor": "#F87171"},
                )
            ax.annotate(
                f"{trig_ym}（仍在 S1，持仓 {trig_row['outstanding_notional_cny']/1e8:.2f} 亿）：\n"
                f"季末 AUM 骤降（Δlog={trig_row['aum_qoq_log_change']:.2f}）\n"
                f"M5 提前发出 {trig_row['m5_dg']*100:.1f}% 高风险预警，M2 仅 {trig_row['m2_dg']*100:.1f}%！",
                xy=(trig_dt, float(trig_row["m5_dg"]) * 100.0),
                xytext=(pd.to_datetime("2024-08-01"), 58.0),
                fontsize=8.1,
                fontweight="semibold",
                color="#0F766E",
                bbox={"boxstyle": "round,pad=0.32", "facecolor": "#F0FDFA", "edgecolor": "#0F766E"},
                arrowprops={"arrowstyle": "->", "color": "#0F766E", "lw": 1.2},
            )

        ax.set_ylabel(ylabel, fontsize=9.2, fontweight="semibold")
        ax.set_ylim(-0.5, ylim_top)
        ax.set_title(
            f"{case['case_code']}｜{case['role']}（匿名实体 {case['entity_id']}，{ct}）",
            fontsize=10.6,
            fontweight="semibold",
            loc="left",
            pad=6,
        )
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.tick_params(axis="x", labelsize=8.4)
        ax.legend(loc="upper right", frameon=True, facecolor="white", fontsize=8.0, ncol=3)

    # 底部状态背景图例
    state_patches = [
        mpatches.Patch(color=STATE_COLORS[st], alpha=0.22, label=f"背景色带：{STATE_LABELS_SHORT[st]}")
        for st in ["S1_活跃交易", "S2_存续观望", "S3_短期休眠", "S4_深度沉睡"]
    ]
    fig.legend(
        handles=state_patches,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.036),
        ncol=4,
        frameon=True,
        facecolor="white",
        fontsize=8.4,
    )

    fig.suptitle(
        "图 13｜外生信号在具体客户轨迹中的增量价值：捕捉 M2 失明的沉睡唤醒、稳定排除归零退出客户、提前预警大仓退坡",
        fontsize=12.4,
        fontweight="semibold",
        y=0.985,
    )
    fig.text(
        0.012,
        0.008,
        "注：全部概率均取自严格样本外 5 折滚动预测（2024-07 至 2026-09），预测时点仅使用当月末及以前可得的交易、评级、季末 AUM 与市场行情（零未来泄露）。",
        fontsize=8.1,
        color="#475569",
    )
    fig.tight_layout(rect=(0.0, 0.068, 1.0, 0.955))
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return pd.concat(audit_frames, ignore_index=True)
