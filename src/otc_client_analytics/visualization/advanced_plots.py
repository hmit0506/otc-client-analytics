"""第 2 周进阶版可视化模块（四级模型对比与特征块前向增量、分起点状态增益、退坡预警三联图与匿名提前预警时间线）。"""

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

from otc_client_analytics.states.definitions import STATE_LABELS_SHORT
from otc_client_analytics.visualization.baseline_plots import STATE_COLORS

matplotlib.use("Agg")

MODEL_LABELS: dict[str, str] = {
    "M0_markov_baseline": "M0 静态马尔可夫",
    "M1_semi_markov_clock": "M1 半马尔可夫/时钟",
    "M2_behavioral_logit": "M2 行为+到期 Logit",
    "M3_gbdt_calibrated": "M3 校准树模型 GBDT",
}

MODEL_COLORS: dict[str, str] = {
    "M0_markov_baseline": "#94A3B8",
    "M1_semi_markov_clock": "#38BDF8",
    "M2_behavioral_logit": "#1D4ED8",
    "M3_gbdt_calibrated": "#0F766E",
}

BLOCK_LABELS: dict[str, str] = {
    "M1 + maturity_schedule": "M1 + 合约自然到期排期\n(maturity_schedule)",
    "M1 + lifecycle_stress": "M1 + 敲入与平仓压力\n(lifecycle_stress)",
    "M1 + trading_momentum": "M1 + 开仓动能与峰值比\n(trading_momentum)",
    "M1 + product_and_history": "M1 + 产品结构与历史\n(product_and_history)",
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


def plot_model_comparison_and_incremental_blocks(
    overall_df: pd.DataFrame,
    incremental_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """图 6：四级模型样本外 Log-Loss 对比（含 95% CI）与单一特征块前向增量对照。"""
    _configure_style()
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.6), gridspec_kw={"width_ratios": [1.12, 1.0]})

    # 左图：t->t+1 与 t->t+3 四级模型 Log-Loss + 95% CI
    ax = axes[0]
    models = [
        "M0_markov_baseline",
        "M1_semi_markov_clock",
        "M2_behavioral_logit",
        "M3_gbdt_calibrated",
    ]
    x = np.arange(2)
    width = 0.19

    for idx, m_name in enumerate(models):
        vals, err_lo, err_hi = [], [], []
        for h in (1, 3):
            row = overall_df[(overall_df["model"] == m_name) & (overall_df["horizon_m"] == h)].iloc[0]
            v = float(row["log_loss"])
            vals.append(v)
            err_lo.append(max(v - float(row["log_loss_ci_low"]), 0.0))
            err_hi.append(max(float(row["log_loss_ci_high"]) - v, 0.0))
        offset = (idx - 1.5) * width
        bars = ax.bar(
            x + offset,
            vals,
            width=width,
            yerr=[err_lo, err_hi],
            capsize=3.5,
            color=MODEL_COLORS[m_name],
            alpha=0.92,
            label=MODEL_LABELS[m_name],
            error_kw={"elinewidth": 1.1, "ecolor": "#334155"},
        )
        for b, v, eh in zip(bars, vals, err_hi, strict=True):
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                v + eh + 0.012,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="semibold",
                color="#0F172A",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(["1 个月期预测 (t → t+1)", "3 个月期预测 (t → t+3)"], fontsize=10.5, fontweight="semibold")
    ax.set_ylabel("样本外 Multi-class Log-Loss（越低越好）", fontsize=10, fontweight="semibold")
    ax.set_ylim(0, 0.59)
    ax.set_title("A. 四级模型样本外全局 Log-Loss（含客户级 95% CI）", fontsize=11.5, fontweight="semibold", pad=10)
    ax.legend(loc="upper left", frameon=True, facecolor="white", fontsize=8.8)

    # 右图：t->t+3 在 M1 基础上逐块加入单一特征块的前向增量 ΔLog-Loss（负值为增益）
    ax2 = axes[1]
    inc3 = incremental_df[incremental_df["horizon_m"] == 3].sort_values("delta_ll_vs_m1", ascending=True).copy()
    y_pos = np.arange(len(inc3))
    deltas = inc3["delta_ll_vs_m1"].to_numpy(dtype=float)
    ci_lo = inc3["delta_ll_vs_m1_ci_low"].to_numpy(dtype=float)
    ci_hi = inc3["delta_ll_vs_m1_ci_high"].to_numpy(dtype=float)
    bar_colors = [
        "#1D4ED8" if (sig and d < 0) else ("#DC2626" if d > 0 else "#94A3B8")
        for sig, d in zip(inc3["sig_better_than_m1"], deltas, strict=True)
    ]

    ax2.barh(
        y_pos,
        deltas,
        xerr=[np.maximum(deltas - ci_lo, 0.0), np.maximum(ci_hi - deltas, 0.0)],
        height=0.52,
        color=bar_colors,
        alpha=0.90,
        capsize=3.5,
        error_kw={"elinewidth": 1.2, "ecolor": "#334155"},
    )
    ax2.axvline(0.0, color="#0F172A", linewidth=1.2)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([BLOCK_LABELS.get(k, k) for k in inc3["block_combo"]], fontsize=9.2)
    ax2.set_xlabel("相对 M1 的 3 月期 ΔLog-Loss（负值表示显著改善，95% CI）", fontsize=9.8, fontweight="semibold")
    ax2.set_xlim(-0.058, 0.029)
    ax2.set_title("B. 业务特征块前向增量对照（t → t+3，以 M1 规则时钟为基线）", fontsize=11.5, fontweight="semibold", pad=10)

    for yi, d, lo, hi, sig in zip(y_pos, deltas, ci_lo, ci_hi, inc3["sig_better_than_m1"], strict=True):
        tag = " (显著)" if sig else (" (增噪)" if d > 0 else " (不显著)")
        if d < 0:
            ax2.text(lo - 0.0012, yi, f"{d:+.4f}{tag}", ha="right", va="center", fontsize=8.3, fontweight="semibold", color="#1E3A8A")
        else:
            ax2.text(hi + 0.0012, yi, f"{d:+.4f}{tag}", ha="left", va="center", fontsize=8.3, fontweight="semibold", color="#B91C1C")

    fig.suptitle("第 2 周进阶版对比结果：规则时钟剥离与核心业务特征增量贡献（2024-07 ～ 2026-09 样本外）", fontsize=13, fontweight="semibold", y=1.02)
    fig.text(
        0.5,
        -0.03,
        "注：左图误差棒为各模型绝对 Log-Loss 的非配对边际 95% CI（含跨客户难度方差）；模型间显著性由右图及附表中的“同客户配对差值 Cluster Bootstrap”检验得出。",
        ha="center",
        fontsize=8.4,
        color="#475569",
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_origin_state_gain_breakdown(
    by_origin_df: pd.DataFrame,
    state_order: list[str],
    output_path: Path,
) -> None:
    """图 7：按起点状态拆解的 3 个月期 Log-Loss 对比（凸显 S2 大幅改善、S1 提升与 S4 无内部增益）。"""
    _configure_style()
    sub = by_origin_df[by_origin_df["horizon_m"] == 3].copy()
    models = [
        "M0_markov_baseline",
        "M1_semi_markov_clock",
        "M2_behavioral_logit",
        "M3_gbdt_calibrated",
    ]

    x = np.arange(len(state_order))
    width = 0.19

    fig, ax = plt.subplots(figsize=(13.2, 5.6))
    for idx, m_name in enumerate(models):
        vals, err_lo, err_hi = [], [], []
        for st in state_order:
            r = sub[(sub["model"] == m_name) & (sub["origin_state"] == st)].iloc[0]
            v = float(r["log_loss"])
            vals.append(v)
            err_lo.append(max(v - float(r["log_loss_ci_low"]), 0.0))
            err_hi.append(max(float(r["log_loss_ci_high"]) - v, 0.0))
        offset = (idx - 1.5) * width
        bars = ax.bar(
            x + offset,
            vals,
            width=width,
            yerr=[err_lo, err_hi],
            capsize=3,
            color=MODEL_COLORS[m_name],
            alpha=0.92,
            label=MODEL_LABELS[m_name],
            error_kw={"elinewidth": 1.0, "ecolor": "#334155"},
        )
        for b, v, eh in zip(bars, vals, err_hi, strict=True):
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                v + eh + 0.018,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
                color="#0F172A",
            )

    n_map = (
        sub[sub["model"] == "M0_markov_baseline"]
        .set_index("origin_state")["n_obs"]
        .to_dict()
    )
    x_labels = [
        f"{STATE_LABELS_SHORT.get(st, st)}\n(n={int(n_map.get(st, 0))})" for st in state_order
    ]
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=10, fontweight="semibold")
    ax.set_ylabel("3 个月期样本外 Log-Loss（越低越好）", fontsize=10.5, fontweight="semibold")
    ax.set_ylim(0, 1.32)
    ax.set_title("分起点状态 3 个月期样本外 Log-Loss 拆解（2024-07 ～ 2026-09，含客户级 95% CI）", fontsize=12.5, fontweight="semibold", pad=12)
    ax.legend(loc="upper right", frameon=True, facecolor="white", fontsize=9.2)

    # 关键业务批注
    ax.annotate(
        "M2/M3 相对 M1 大幅降误差\n(S2: -0.197 / -0.271，均显著)",
        xy=(2.20, 0.96),
        xytext=(2.48, 1.15),
        arrowprops={"arrowstyle": "->", "color": "#1D4ED8", "lw": 1.3},
        fontsize=8.8,
        fontweight="semibold",
        color="#1E3A8A",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#EFF6FF", "edgecolor": "#93C5FD"},
    )
    ax.annotate(
        "已沉睡客群内部特征无增益\n(均未显著胜过 M0)",
        xy=(4.0, 0.22),
        xytext=(3.28, 0.48),
        arrowprops={"arrowstyle": "->", "color": "#475569", "lw": 1.2},
        fontsize=8.6,
        color="#334155",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
    )

    fig.text(
        0.5,
        -0.03,
        "注：S0 零持仓零交易，M1 时长已覆盖全部信号；S3 空仓存在“连续空仓≥4月必转S4”的固定时间界限，树模型 M3 单次切分即可命中（-0.057）；主力客群 S1 上线性 M2（0.442）略胜 M3（0.447）。",
        ha="center",
        fontsize=8.4,
        color="#475569",
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_downgrade_alert_diagnostics(
    oof_map: dict[str, pd.DataFrame],
    origin_states: list[str],
    positive_dest_states: list[str],
    output_path: Path,
) -> None:
    """图 8：3 个月退坡空仓预警（S1/S2 → S3/S4）三联图：PR 曲线、累计捕获率曲线、概率校准曲线。"""
    _configure_style()
    models = [
        "M0_markov_baseline",
        "M1_semi_markov_clock",
        "M2_behavioral_logit",
        "M3_gbdt_calibrated",
    ]
    prob_cols = [f"prob_{st}" for st in positive_dest_states]

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.0))
    ax_pr, ax_gain, ax_cal = axes

    base_rate = None
    for m_name in models:
        oof = oof_map[m_name]
        sub = oof[oof["origin_state"].isin(origin_states)].copy()
        y_true = sub["target_state_3m"].isin(positive_dest_states).astype(int).to_numpy()
        y_score = sub[prob_cols].sum(axis=1).to_numpy(dtype=float)
        if base_rate is None:
            base_rate = float(y_true.mean())

        color = MODEL_COLORS[m_name]
        lw = 2.4 if m_name in ("M2_behavioral_logit", "M3_gbdt_calibrated") else 1.7
        ls = "--" if m_name == "M0_markov_baseline" else "-"

        # 1) PR 曲线
        prec, rec, _ = precision_recall_curve(y_true, y_score)
        ap = float(average_precision_score(y_true, y_score))
        ax_pr.plot(rec, prec, color=color, linewidth=lw, linestyle=ls, label=f"{MODEL_LABELS[m_name]} (AP={ap:.3f})")

        # 2) 累计捕获率（Cumulative Gains / Lift，平局按均值处理）
        tmp = pd.DataFrame({"y": y_true, "s": y_score})
        grp = (
            tmp.groupby("s", as_index=False)
            .agg(cnt=("y", "count"), pos=("y", "sum"))
            .sort_values("s", ascending=False)
        )
        cum_x = np.concatenate([[0.0], grp["cnt"].cumsum().to_numpy(dtype=float) / len(y_true) * 100.0])
        cum_y = np.concatenate([[0.0], grp["pos"].cumsum().to_numpy(dtype=float) / y_true.sum() * 100.0])
        # 与 evaluation.py 保持完全一致的离散 ceil(0.20*N) 捕获率口径
        k20 = max(int(np.ceil(len(y_true) * 0.20)), 1)
        rem, cap_pos = k20, 0.0
        for gr in grp.itertuples(index=False):
            if rem <= 0:
                break
            take = min(rem, int(gr.cnt))
            cap_pos += (take / int(gr.cnt)) * float(gr.pos)
            rem -= take
        cap20 = cap_pos / float(y_true.sum()) * 100.0
        ax_gain.plot(cum_x, cum_y, color=color, linewidth=lw, linestyle=ls, label=f"{MODEL_LABELS[m_name]} (Top20%={cap20:.1f}%)")

        # 3) 概率校准曲线（按分位/等宽混合分箱，保证每箱样本充足）
        if m_name in ("M1_semi_markov_clock", "M2_behavioral_logit", "M3_gbdt_calibrated"):
            bins = np.quantile(y_score, np.linspace(0.0, 1.0, 11))
            bins = np.unique(bins)
            if len(bins) >= 3:
                bin_ids = np.digitize(y_score, bins[1:-1], right=True)
                bx, by = [], []
                for b in range(len(bins) - 1):
                    mask = bin_ids == b
                    if mask.sum() >= 15:
                        bx.append(float(y_score[mask].mean()))
                        by.append(float(y_true[mask].mean()))
                ax_cal.plot(bx, by, marker="o", markersize=5, color=color, linewidth=lw, label=MODEL_LABELS[m_name])
        else:
            # M0 仅两个起点风险档位（S1 与 S2），直接绘出两点
            bx, by = [], []
            for s_val in sorted(np.unique(np.round(y_score, 4))):
                mask = np.round(y_score, 4) == s_val
                if mask.sum() >= 15:
                    bx.append(float(y_score[mask].mean()))
                    by.append(float(y_true[mask].mean()))
            ax_cal.scatter(bx, by, color=color, s=48, zorder=5, label=MODEL_LABELS[m_name])

    # PR 面板修饰与 M1 断崖/横平机理旁注
    if base_rate is not None:
        ax_pr.axhline(base_rate, color="#CBD5E1", linestyle=":", linewidth=1.3, label=f"随机基准 ({base_rate:.3f})")
    ax_pr.annotate(
        "M1 前16%高分:\n仅靠时钟识别54户\n已空仓边缘样本",
        xy=(0.15, 0.72),
        xytext=(0.24, 0.87),
        fontsize=7.6,
        color="#0369A1",
        fontweight="semibold",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F0F9FF", "edgecolor": "#7DD3FC", "alpha": 0.93},
        arrowprops={"arrowstyle": "->", "color": "#0284C7", "lw": 1.0},
    )
    ax_pr.annotate(
        "M1 0.23~0.70 横平(~30%):\n看不到到期日历，在600+普通\nS2间失去排序区分度",
        xy=(0.48, 0.31),
        xytext=(0.17, 0.06),
        fontsize=7.6,
        color="#0369A1",
        fontweight="semibold",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F0F9FF", "edgecolor": "#7DD3FC", "alpha": 0.93},
        arrowprops={"arrowstyle": "->", "color": "#0284C7", "lw": 1.0},
    )
    ax_pr.set_xlim(0, 1.0)
    ax_pr.set_ylim(0, 1.02)
    ax_pr.set_xlabel("召回率 Recall", fontsize=10, fontweight="semibold")
    ax_pr.set_ylabel("精确率 Precision", fontsize=10, fontweight="semibold")
    ax_pr.set_title("A. Precision-Recall 曲线", fontsize=11.5, fontweight="semibold", pad=8)
    ax_pr.legend(loc="upper right", frameon=True, facecolor="white", fontsize=7.8)

    # Gains 面板修饰
    ax_gain.plot([0, 100], [0, 100], color="#CBD5E1", linestyle=":", linewidth=1.3, label="随机排序")
    ax_gain.axvline(20.0, color="#DC2626", linestyle="--", linewidth=1.1, alpha=0.75)
    ax_gain.set_xlim(0, 100)
    ax_gain.set_ylim(0, 102)
    ax_gain.set_xlabel("按风险概率降序触达的客户比例（%）", fontsize=10, fontweight="semibold")
    ax_gain.set_ylabel("捕获的实际退坡空仓客户比例（%）", fontsize=10, fontweight="semibold")
    ax_gain.set_title("B. 累计捕获率（Top-20% 预警效率）", fontsize=11.5, fontweight="semibold", pad=8)
    ax_gain.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.0)

    # Calibration 面板修饰
    ax_cal.plot([0, 0.85], [0, 0.85], color="#94A3B8", linestyle=":", linewidth=1.3, label="理想校准线 (y=x)")
    ax_cal.set_xlim(0, 0.85)
    ax_cal.set_ylim(0, 0.85)
    ax_cal.set_xlabel("模型预测的 3 月退坡空仓概率", fontsize=10, fontweight="semibold")
    ax_cal.set_ylabel("样本外实际退坡空仓发生率", fontsize=10, fontweight="semibold")
    ax_cal.set_title("C. 概率校准曲线（分位分箱）", fontsize=11.5, fontweight="semibold", pad=8)
    ax_cal.legend(loc="upper left", frameon=True, facecolor="white", fontsize=8.0)

    fig.suptitle(
        "核心业务预警评估：在盘客户（S1/S2）未来 3 个月滑入空仓休眠/沉睡预警（n=3,007，正例 11.3%）",
        fontsize=13,
        fontweight="semibold",
        y=1.03,
    )
    fig.text(
        0.5,
        -0.04,
        "注：A 图表明 M1 仅靠时钟只能识别前 16% 已空仓的边缘客户，随后在 S2 观望户中失去区分度；M2/M3 凭借合约到期排期在 Recall 20%~70% 区间保持 55%~80% 精确率。\nC 图中 M0 呈多散点，是因为 5 个滚动折各自拟合的 S1/S2 基准率随年份略有变化；M1 预测上限仅 36% 且高分箱高估，M2/M3 延伸至 63% 仍紧贴 45° 校准线。",
        ha="center",
        fontsize=8.2,
        color="#475569",
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def select_early_warning_cases(
    feature_panel: pd.DataFrame,
    oof_m0_3m: pd.DataFrame,
    oof_m2_3m: pd.DataFrame,
    id_col: str = "entity_id",
) -> list[dict[str, Any]]:
    """确定性挑选 3 个样本外期（2024-04 起）典型匿名预警案例：2 个“仓位仍显著存续时提前预警”真案例 + 1 个稳健活跃零误报对照。"""
    p_cols = ["prob_S3_短期休眠", "prob_S4_深度沉睡"]
    m2 = oof_m2_3m[[id_col, "origin_ym", "origin_state", "target_state_3m", *p_cols]].copy()
    m2["m2_risk"] = m2[p_cols].sum(axis=1)
    m0 = oof_m0_3m[[id_col, "origin_ym", *p_cols]].copy()
    m0["m0_risk"] = m0[p_cols].sum(axis=1)

    merged = m2.merge(m0[[id_col, "origin_ym", "m0_risk"]], on=[id_col, "origin_ym"], how="inner")
    merged = merged.merge(
        feature_panel[
            [
                id_col,
                "ym",
                "client_type",
                "outstanding_notional_cny",
                "live_contract_count",
                "maturing_notional_share_3m",
                "all_positions_mature_within_3m",
                "knock_in_count_1m",
            ]
        ],
        left_on=[id_col, "origin_ym"],
        right_on=[id_col, "ym"],
        how="left",
    )

    cases: list[dict[str, Any]] = []
    used: set[str] = set()

    # 汇总每个实体在样本外期的预警轨迹特征（严格要求预警时手里仍有真实存续本金 >= 0.5 亿且有在手合约，杜绝“已空仓才报警”）
    cand_rows: list[dict[str, Any]] = []
    for eid, g in merged.sort_values("origin_ym").groupby(id_col, sort=True):
        if len(g) < 18:
            continue
        states = g["origin_state"].tolist()
        in_book = g["origin_state"].isin(["S1_活跃交易", "S2_存续观望"])
        target_sleep = g["target_state_3m"].isin(["S3_短期休眠", "S4_深度沉睡"])
        has_live_book = (g["outstanding_notional_cny"] >= 5e7) & (g["live_contract_count"] >= 1)

        pre_empty_cliff = in_book & target_sleep & has_live_book & (g["all_positions_mature_within_3m"] == 1)
        pre_empty_s1_cliff = pre_empty_cliff & (g["origin_state"] == "S1_活跃交易")
        pre_empty_s2_cliff = pre_empty_cliff & (g["origin_state"] == "S2_存续观望")

        max_m2_pre_cliff = float(g.loc[pre_empty_cliff, "m2_risk"].max()) if pre_empty_cliff.any() else 0.0
        max_m0_pre_cliff = float(g.loc[pre_empty_cliff, "m0_risk"].max()) if pre_empty_cliff.any() else 0.0
        max_m2_s1_cliff = float(g.loc[pre_empty_s1_cliff, "m2_risk"].max()) if pre_empty_s1_cliff.any() else 0.0
        max_m2_s2_cliff = float(g.loc[pre_empty_s2_cliff, "m2_risk"].max()) if pre_empty_s2_cliff.any() else 0.0

        # 记录首个触发 >=60% 的真在盘到期悬崖月（用于图面精准标注）
        hi_pre = g[pre_empty_cliff & (g["m2_risk"] >= 0.60)]
        first_warn_ym = str(hi_pre.iloc[0]["origin_ym"]) if len(hi_pre) > 0 else ""
        first_warn_not_yi = float(hi_pre.iloc[0]["outstanding_notional_cny"] / 1e8) if len(hi_pre) > 0 else 0.0
        first_warn_risk = float(hi_pre.iloc[0]["m2_risk"]) if len(hi_pre) > 0 else 0.0

        max_notional_yi = float(g["outstanding_notional_cny"].max() / 1e8)
        starts_active = states[0] == "S1_活跃交易"
        ends_sleep = states[-1] in ("S3_短期休眠", "S4_深度沉睡")
        always_active = all(s == "S1_活跃交易" for s in states)
        cand_rows.append(
            {
                id_col: eid,
                "client_type": str(g["client_type"].iloc[0]),
                "starts_active": starts_active,
                "ends_sleep": ends_sleep,
                "always_active": always_active,
                "n_pre_cliff_months": int(pre_empty_cliff.sum()),
                "max_m2_pre_cliff": max_m2_pre_cliff,
                "max_m2_s1_cliff": max_m2_s1_cliff,
                "max_m2_s2_cliff": max_m2_s2_cliff,
                "risk_advantage": max_m2_pre_cliff - max_m0_pre_cliff,
                "max_notional_yi": max_notional_yi,
                "max_m2_risk_all": float(g["m2_risk"].max()),
                "first_warn_ym": first_warn_ym,
                "first_warn_not_yi": first_warn_not_yi,
                "first_warn_risk": first_warn_risk,
            }
        )
    cdf = pd.DataFrame(cand_rows)

    # 案例 A：活跃核心大户在仍处 S1 且手握显著存续本金时，M2 提前 2-3 个月捕捉全部合约到期悬崖
    c1 = cdf[
        cdf["starts_active"]
        & (cdf["max_m2_s1_cliff"] >= 0.70)
        & (cdf["n_pre_cliff_months"] >= 2)
        & (cdf["max_notional_yi"] >= 2.0)
    ].sort_values(["max_notional_yi", "risk_advantage"], ascending=False)
    if len(c1):
        r1 = c1.iloc[0]
        eid = str(r1[id_col])
        used.add(eid)
        cases.append(
            {
                "alias": "预警案例 A",
                "archetype": "活跃核心户到期悬崖退坡（在盘期提前 3 月预警）",
                "entity_id": eid,
                "warn_ym": str(r1["first_warn_ym"]),
                "warn_not_yi": round(float(r1["first_warn_not_yi"]), 2),
                "warn_risk_pct": round(float(r1["first_warn_risk"]) * 100.0, 1),
            }
        )

    # 案例 B：存续观望户长单期间 M2 稳定抑制误报，合约跨入 3 月到期悬崖后快速抬升预警（优先不同客户类型）
    c1_type = str(c1.iloc[0]["client_type"]) if len(c1) else ""
    c2 = cdf[
        (~cdf[id_col].isin(used))
        & cdf["ends_sleep"]
        & (cdf["max_m2_s2_cliff"] >= 0.70)
        & (cdf["n_pre_cliff_months"] >= 3)
        & (cdf["max_notional_yi"] >= 2.0)
    ].sort_values(["risk_advantage", "max_notional_yi"], ascending=False)
    c2_diff = c2[c2["client_type"] != c1_type]
    pick2 = c2_diff if len(c2_diff) else c2
    if len(pick2):
        r2 = pick2.iloc[0]
        eid = str(r2[id_col])
        used.add(eid)
        cases.append(
            {
                "alias": "预警案例 B",
                "archetype": "观望户长单静默后到期悬崖（前期抑制误报、临期快速抬升）",
                "entity_id": eid,
                "warn_ym": str(r2["first_warn_ym"]),
                "warn_not_yi": round(float(r2["first_warn_not_yi"]), 2),
                "warn_risk_pct": round(float(r2["first_warn_risk"]) * 100.0, 1),
            }
        )

    # 案例 C：持续稳健活跃对照（验证 M2 风险概率保持低位、零误报）
    c3 = cdf[
        (~cdf[id_col].isin(used))
        & cdf["always_active"]
        & (cdf["max_m2_risk_all"] <= 0.12)
        & (cdf["max_notional_yi"] >= 0.5)
    ].sort_values("max_notional_yi", ascending=False)
    if len(c3):
        eid = str(c3.iloc[0][id_col])
        used.add(eid)
        cases.append(
            {
                "alias": "预警案例 C",
                "archetype": "持续稳健活跃对照（M2 全程维持低风险，零误报）",
                "entity_id": eid,
                "warn_ym": "",
                "warn_not_yi": 0.0,
                "warn_risk_pct": 0.0,
            }
        )

    return cases


def plot_anonymized_early_warning_cases(
    feature_panel: pd.DataFrame,
    oof_m0_3m: pd.DataFrame,
    oof_m2_3m: pd.DataFrame,
    cases: list[dict[str, Any]],
    state_order: list[str],
    output_path: Path,
    id_col: str = "entity_id",
) -> None:
    """图 9：样本外匿名客户 3 个月退坡预警概率时间线（M2 vs M0 静态基线）。"""
    _configure_style()
    n_cases = len(cases)
    if n_cases == 0:
        return

    p_cols = ["prob_S3_短期休眠", "prob_S4_深度沉睡"]
    m2_sub = oof_m2_3m[[id_col, "origin_ym", *p_cols]].copy()
    m2_sub["m2_risk_pct"] = m2_sub[p_cols].sum(axis=1) * 100.0
    m0_sub = oof_m0_3m[[id_col, "origin_ym", *p_cols]].copy()
    m0_sub["m0_risk_pct"] = m0_sub[p_cols].sum(axis=1) * 100.0

    fig, axes = plt.subplots(n_cases, 1, figsize=(13.5, 3.35 * n_cases), sharex=True)
    if n_cases == 1:
        axes = [axes]

    for ax, case in zip(axes, cases, strict=True):
        eid = case["entity_id"]
        sub = feature_panel[
            (feature_panel[id_col] == eid) & (feature_panel["ym"] >= "2024-04")
        ].sort_values("month_end").copy()
        sub = sub.merge(
            m2_sub[m2_sub[id_col] == eid][["origin_ym", "m2_risk_pct"]],
            left_on="ym",
            right_on="origin_ym",
            how="left",
        ).merge(
            m0_sub[m0_sub[id_col] == eid][["origin_ym", "m0_risk_pct"]],
            left_on="ym",
            right_on="origin_ym",
            how="left",
            suffixes=("", "_m0"),
        )

        dates = pd.to_datetime(sub["ym"] + "-01")
        states = sub["state"].tolist()
        notional_yi = sub["outstanding_notional_cny"].to_numpy(dtype=float) / 1e8

        # 仅在盘中状态（S1/S2）绘制预警风险概率（已空仓后无需再预警）
        in_book_mask = sub["state"].isin(["S1_活跃交易", "S2_存续观望"])
        m2_plot = np.where(in_book_mask, sub["m2_risk_pct"].to_numpy(dtype=float), np.nan)
        m0_plot = np.where(in_book_mask, sub["m0_risk_pct"].to_numpy(dtype=float), np.nan)

        # 状态背景色带
        for dt, st in zip(dates, states, strict=True):
            ax.axvspan(
                dt - pd.Timedelta(days=15),
                dt + pd.Timedelta(days=15),
                color=STATE_COLORS.get(st, "#CBD5E1"),
                alpha=0.22,
                linewidth=0,
            )

        # 左轴：预测的未来 3 个月退坡空仓概率（%）
        ax.plot(dates, m2_plot, color="#DC2626", linewidth=2.4, marker="o", markersize=4.0, label="M2 样本外 3 月退坡风险概率（%）")
        ax.plot(dates, m0_plot, color="#64748B", linewidth=1.7, linestyle="--", label="M0 马尔可夫基线概率（%）")
        ax.axhline(30.0, color="#DC2626", linestyle=":", linewidth=1.0, alpha=0.55)
        ax.set_ylabel("3 月空仓风险概率（%）", fontsize=9.5, fontweight="semibold", color="#B91C1C")
        ax.set_ylim(-3, 103)

        # 右轴：月末存续名义本金（亿元）
        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        ax2.plot(dates, notional_yi, color="#0F172A", linewidth=1.6, alpha=0.75, label="存续名义本金（亿元）")
        ax2.fill_between(dates, 0, notional_yi, color="#0F172A", alpha=0.06)
        ax2.set_ylabel("存续本金（亿元）", fontsize=9.2, color="#0F172A")
        ax2.set_ylim(0, max(float(notional_yi.max()) * 1.25, 0.5))
        ax2.grid(False)

        # 标出首个真在盘预警拉响时点（验证触发时仓位仍未归零）
        warn_ym = str(case.get("warn_ym", ""))
        if warn_ym:
            w_dt = pd.to_datetime(warn_ym + "-01")
            w_risk = float(case.get("warn_risk_pct", 0.0))
            w_not = float(case.get("warn_not_yi", 0.0))
            ax.annotate(
                f"提前3月预警 ({warn_ym})\n仍握 {w_not:.2f}亿，M2报 {w_risk:.0f}%",
                xy=(w_dt, w_risk),
                xytext=(w_dt - pd.Timedelta(days=155), min(w_risk + 6.0, 86.0)),
                fontsize=8.0,
                fontweight="semibold",
                color="#B91C1C",
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FEF2F2", "alpha": 0.94, "edgecolor": "#F87171"},
                arrowprops={"arrowstyle": "->", "color": "#DC2626", "lw": 1.2},
            )

        # 标出首次实际进入短期休眠的时点
        sleep_rows = sub[sub["state"].isin(["S3_短期休眠", "S4_深度沉睡"])]
        if len(sleep_rows) > 0:
            first_sleep_dt = pd.to_datetime(sleep_rows.iloc[0]["ym"] + "-01")
            ax.axvline(first_sleep_dt, color="#EA580C", linestyle="--", linewidth=1.6)
            ax.text(
                first_sleep_dt + pd.Timedelta(days=12),
                84.0,
                f"实际滑入空仓\n({sleep_rows.iloc[0]['ym']})",
                color="#C2410C",
                fontsize=8.4,
                fontweight="semibold",
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.9, "edgecolor": "#EA580C"},
            )

        ctype = str(sub["client_type"].iloc[0])
        ax.set_title(
            f"{case['alias']}｜{case['archetype']}（客户类型：{ctype}）",
            fontsize=11,
            fontweight="semibold",
            loc="left",
            pad=6,
        )
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    legend_handles = [
        plt.Line2D([0], [0], color="#DC2626", lw=2.4, marker="o", markersize=4.5, label="红实线：M2 预测 3 月退坡风险(%)"),
        plt.Line2D([0], [0], color="#64748B", lw=1.7, ls="--", label="灰虚线：M0 静态基线风险(%)"),
        plt.Line2D([0], [0], color="#0F172A", lw=1.6, alpha=0.8, label="黑线：月末存续本金(亿元)"),
        mpatches.Patch(color=STATE_COLORS["S1_活跃交易"], alpha=0.45, label="背景：活跃交易"),
        mpatches.Patch(color=STATE_COLORS["S2_存续观望"], alpha=0.45, label="背景：存续观望"),
        mpatches.Patch(color=STATE_COLORS["S3_短期休眠"], alpha=0.45, label="背景：短期休眠"),
        mpatches.Patch(color=STATE_COLORS["S4_深度沉睡"], alpha=0.45, label="背景：深度沉睡"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=4,
        frameon=False,
        fontsize=8.8,
    )
    fig.suptitle(
        "样本外期匿名客户提前预警轨迹：M2 动态风险概率 vs M0 静态基线（2024-04 ～ 2026-09）",
        fontsize=13,
        fontweight="semibold",
        y=1.03,
    )
    fig.text(
        0.5,
        -0.02,
        "注：预警红线仅在盘中状态（S1/S2）绘制；因 3 月前瞻需核验 t+3 月实际状态（数据截断至 2026-09），样本外红线最晚至 2026-06（预测 2026-09）。红色点虚线为 30% 预警参考线。",
        ha="center",
        fontsize=8.4,
        color="#475569",
    )
    fig.tight_layout(rect=[0, 0.02, 1, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
