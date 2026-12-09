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

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4), sharex=True)

    axes[0].stackplot(dates, counts_mat, labels=labels, colors=colors, alpha=0.90)
    axes[0].set_title("各状态月度客户数量演变（户）", fontsize=12, fontweight="semibold", pad=10)
    axes[0].set_ylabel("已开户实体数（户）", fontsize=10)
    axes[0].xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    axes[0].tick_params(axis="x", rotation=30)

    axes[1].stackplot(dates, shares_mat, labels=labels, colors=colors, alpha=0.90)
    axes[1].set_title("各状态月度客户占比演变（%）", fontsize=12, fontweight="semibold", pad=10)
    axes[1].set_ylabel("占比（%）", fontsize=10)
    axes[1].set_ylim(0, 100)
    axes[1].xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    axes[1].tick_params(axis="x", rotation=30)

    # 标注 2026-09 最新截面主要状态占比
    latest_row = monthly_counts.iloc[-1]
    latest_total = float(latest_row["total_entities"])
    latest_summary = "2026-09 截面：" + " | ".join(
        f"{STATE_LABELS_SHORT.get(st, st)} {int(latest_row[st])}户({latest_row[st]/latest_total*100:.1f}%)"
        for st in state_order
        if latest_row[st] > 0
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
    fig.text(0.5, -0.02, latest_summary, ha="center", fontsize=9.5, color="#334155")
    fig.tight_layout(rect=[0, 0.02, 1, 0.93])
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
        -0.02,
        "注：括号内为客户实体级 1,000 次非参数 Bootstrap 95% 置信区间；n 为转移次数，u 为涉及客户数；带 * 号表示低样本迁移（n<10 或 u<5），估计不确定性较大。",
        ha="center",
        fontsize=8.8,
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
    ax.set_xlim(0, 36)
    ax.set_ylim(0, 103)
    ax.set_xlabel("进入该状态后的停留时长（月）", fontsize=11, fontweight="semibold")
    ax.set_ylabel("仍留在该状态的 KM 概率（%）", fontsize=11, fontweight="semibold")
    ax.set_title("各客户状态停留时间 Kaplan-Meier 留存曲线（仅新进入片段，含 95% CI）", fontsize=12.5, fontweight="semibold", pad=12)
    ax.legend(
        loc="center right",
        bbox_to_anchor=(0.99, 0.56),
        frameon=True,
        facecolor="white",
        framealpha=0.94,
        fontsize=8.6,
    )

    fig.text(
        0.5,
        -0.03,
        "说明：严格剔除 2022-01 期初已存在的左删失片段（起点未知），仅基于观察期内新进入片段估计，截至 2026-09 仍未离开者按右删失处理；短期休眠上限 6 个月属状态定义约束。",
        ha="center",
        fontsize=8.6,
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
    ax.set_title("关键口径敏感性对比：核心状态占比与迁移概率稳健性", fontsize=12.5, fontweight="semibold", pad=12)
    ax.legend(loc="upper right", frameon=True, facecolor="white", fontsize=9)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
