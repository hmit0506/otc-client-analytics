"""客户状态分布、迁移矩阵与 Kaplan-Meier 停留时间统计模块。"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm


def compute_state_distributions(
    state_panel: pd.DataFrame,
    state_order: list[str],
    id_col: str = "entity_id",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """计算：1) 全样本与最新截面状态分布汇总；2) 月度状态人数与占比趋势；3) 月度各状态存续名义本金。"""
    latest_ym = str(state_panel["ym"].max())
    latest_df = state_panel[state_panel["ym"] == latest_ym]

    total_obs = len(state_panel)
    total_latest = len(latest_df)
    total_latest_notional = float(latest_df["outstanding_notional_cny"].sum())

    summary_rows: list[dict[str, Any]] = []
    for st in state_order:
        sub_all = state_panel[state_panel["state"] == st]
        sub_cur = latest_df[latest_df["state"] == st]
        cur_notional = float(sub_cur["outstanding_notional_cny"].sum())
        summary_rows.append(
            {
                "state": st,
                "pooled_entity_months": len(sub_all),
                "pooled_share_pct": round(len(sub_all) / total_obs * 100, 2) if total_obs else 0.0,
                "unique_entities_ever_in_state": int(sub_all[id_col].nunique()),
                "latest_ym": latest_ym,
                "latest_entities": len(sub_cur),
                "latest_share_pct": round(len(sub_cur) / total_latest * 100, 2)
                if total_latest
                else 0.0,
                "latest_live_notional_cny_yi": round(cur_notional / 1e8, 2),
                "latest_notional_share_pct": round(cur_notional / total_latest_notional * 100, 2)
                if total_latest_notional > 0
                else 0.0,
            }
        )
    summary_df = pd.DataFrame(summary_rows)

    monthly_counts = (
        state_panel.pivot_table(
            index="ym",
            columns="state",
            values=id_col,
            aggfunc="count",
            fill_value=0,
        )
        .reindex(columns=state_order, fill_value=0)
        .sort_index()
    )
    monthly_counts["total_entities"] = monthly_counts.sum(axis=1)

    monthly_shares = (
        monthly_counts[state_order]
        .div(monthly_counts["total_entities"], axis=0)
        .mul(100.0)
        .round(2)
    )
    monthly_shares["total_entities"] = monthly_counts["total_entities"]

    monthly_notional_yi = (
        state_panel.pivot_table(
            index="ym",
            columns="state",
            values="outstanding_notional_cny",
            aggfunc="sum",
            fill_value=0.0,
        )
        .reindex(columns=state_order, fill_value=0.0)
        .div(1e8)
        .round(3)
        .sort_index()
    )
    monthly_notional_yi["total_notional_yi"] = monthly_notional_yi.sum(axis=1).round(3)

    return summary_df, monthly_counts.reset_index(), monthly_notional_yi.reset_index()


def build_transition_pairs(
    state_panel: pd.DataFrame,
    id_col: str = "entity_id",
    step: int = 1,
) -> pd.DataFrame:
    """抽取严格相隔 step 个连续自然月的 (origin_state -> dest_state) 转移样本对。"""
    df = state_panel[[id_col, "ym", "month_idx", "state"]].sort_values([id_col, "month_idx"]).copy()
    df["next_month_idx"] = df.groupby(id_col)["month_idx"].shift(-step)
    df["dest_state"] = df.groupby(id_col)["state"].shift(-step)
    df["dest_ym"] = df.groupby(id_col)["ym"].shift(-step)

    valid = df[df["dest_state"].notna() & ((df["next_month_idx"] - df["month_idx"]) == step)].copy()
    return valid.rename(columns={"state": "origin_state", "ym": "origin_ym"})[
        [id_col, "origin_ym", "dest_ym", "month_idx", "origin_state", "dest_state"]
    ].reset_index(drop=True)


def compute_transition_matrices(
    state_panel: pd.DataFrame,
    state_order: list[str],
    id_col: str = "entity_id",
    step: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """计算 step 月期转移概率矩阵、转移频次矩阵及各迁移格子的有效客户数矩阵。"""
    pairs = build_transition_pairs(state_panel, id_col=id_col, step=step)

    counts = (
        pd.crosstab(pairs["origin_state"], pairs["dest_state"])
        .reindex(index=state_order, columns=state_order, fill_value=0)
        .astype(int)
    )
    row_totals = counts.sum(axis=1)
    probs = counts.div(row_totals.replace(0, np.nan), axis=0).fillna(0.0)

    unique_entities = (
        pairs.groupby(["origin_state", "dest_state"])[id_col]
        .nunique()
        .unstack(fill_value=0)
        .reindex(index=state_order, columns=state_order, fill_value=0)
        .astype(int)
    )
    origin_unique = (
        pairs.groupby("origin_state")[id_col]
        .nunique()
        .reindex(state_order, fill_value=0)
        .astype(int)
    )

    counts_out = counts.copy()
    counts_out["row_transitions"] = row_totals
    counts_out["origin_unique_entities"] = origin_unique

    return probs, counts_out, unique_entities


def compute_kaplan_meier_curve(
    durations: np.ndarray,
    events: np.ndarray,
    ci_level: float = 0.95,
) -> pd.DataFrame:
    """离散时间 Kaplan-Meier 生存曲线（Greenwood 方差 + log-log 变换 95% CI）。"""
    if len(durations) == 0:
        return pd.DataFrame(
            columns=["time", "at_risk", "events", "censored", "survival", "se", "ci_low", "ci_high"]
        )

    z = float(norm.ppf(0.5 + ci_level / 2.0))
    d_arr = np.asarray(durations, dtype=int)
    e_arr = np.asarray(events, dtype=bool)
    max_t = int(d_arr.max())

    rows: list[dict[str, Any]] = [
        {
            "time": 0,
            "at_risk": len(d_arr),
            "events": 0,
            "censored": 0,
            "survival": 1.0,
            "se": 0.0,
            "ci_low": 1.0,
            "ci_high": 1.0,
        }
    ]
    surv = 1.0
    greenwood_sum = 0.0

    for t in range(1, max_t + 1):
        at_risk = int(np.sum(d_arr >= t))
        if at_risk == 0:
            break
        ev_t = int(np.sum((d_arr == t) & e_arr))
        cens_t = int(np.sum((d_arr == t) & (~e_arr)))

        if ev_t > 0:
            surv *= 1.0 - ev_t / at_risk
            if at_risk > ev_t:
                greenwood_sum += ev_t / (at_risk * (at_risk - ev_t))

        se = surv * np.sqrt(greenwood_sum) if surv > 0 else 0.0
        if 0.0 < surv < 1.0 and greenwood_sum > 0:
            # Kalbfleisch-Prentice log(-log S) 区间，严格保证落在 [0, 1]
            log_neg_log = np.log(-np.log(surv))
            se_ll = np.sqrt(greenwood_sum) / abs(np.log(surv))
            ci_low = float(np.exp(-np.exp(log_neg_log + z * se_ll)))
            ci_high = float(np.exp(-np.exp(log_neg_log - z * se_ll)))
        elif surv >= 1.0:
            ci_low, ci_high = 1.0, 1.0
        else:
            ci_low, ci_high = 0.0, 0.0

        rows.append(
            {
                "time": t,
                "at_risk": at_risk,
                "events": ev_t,
                "censored": cens_t,
                "survival": float(surv),
                "se": float(se),
                "ci_low": float(np.clip(ci_low, 0.0, 1.0)),
                "ci_high": float(np.clip(ci_high, 0.0, 1.0)),
            }
        )

    return pd.DataFrame(rows)


def _km_quantile(curve: pd.DataFrame, prob_threshold: float, col: str = "survival") -> float | None:
    """求 KM 曲线首次 <= prob_threshold 的时间点（未达到则返回 None）。"""
    sub = curve[curve["time"] > 0]
    hit = sub[sub[col] <= prob_threshold]
    if len(hit) == 0:
        return None
    return float(hit.iloc[0]["time"])


def _km_surv_at(curve: pd.DataFrame, t: int) -> float | None:
    sub = curve[curve["time"] <= t]
    if len(sub) == 0 or int(curve["time"].max()) < t:
        return None
    return float(sub.iloc[-1]["survival"])


def compute_sojourn_summary(
    spells: pd.DataFrame,
    state_order: list[str],
    id_col: str = "entity_id",
    ci_level: float = 0.95,
    rmst_horizon: int = 24,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """严格区分新进入片段（Incident）与期初左删失片段（Prevalent），输出停留时间与 KM 曲线。"""
    summary_rows: list[dict[str, Any]] = []
    curve_frames: list[pd.DataFrame] = []

    for st in state_order:
        st_all = spells[spells["state"] == st]
        incident = st_all[~st_all["is_left_censored"]]
        prevalent = st_all[st_all["is_left_censored"]]
        inc_complete = incident[incident["event_observed"]]
        inc_rc = incident[~incident["event_observed"]]

        km = compute_kaplan_meier_curve(
            incident["duration_months"].to_numpy(),
            incident["event_observed"].to_numpy(),
            ci_level=ci_level,
        )
        if len(km) > 0:
            km_with_state = km.copy()
            km_with_state.insert(0, "state", st)
            curve_frames.append(km_with_state)

        # 离散时间 RMST（截至 rmst_horizon 个月的平均停留月数：sum_{t=0}^{H-1} S(t)）
        rmst: float | None = None
        if len(km) > 1:
            t_max_obs = int(km["time"].max())
            h_eff = min(rmst_horizon, t_max_obs)
            # 对 t=0..h_eff-1 累加 S(t)
            s_map = km.set_index("time")["survival"].to_dict()
            rmst = float(sum(s_map.get(t, s_map[t_max_obs]) for t in range(h_eff)))

        km_p25 = _km_quantile(km, 0.75, "survival")
        km_p50 = _km_quantile(km, 0.50, "survival")
        km_p50_low = _km_quantile(km, 0.50, "ci_low")
        km_p50_high = _km_quantile(km, 0.50, "ci_high")
        km_p75 = _km_quantile(km, 0.25, "survival")

        s3 = _km_surv_at(km, 3)
        s6 = _km_surv_at(km, 6)
        s12 = _km_surv_at(km, 12)

        summary_rows.append(
            {
                "state": st,
                "incident_spells_total": len(incident),
                "incident_complete": len(inc_complete),
                "incident_right_censored": len(inc_rc),
                "incident_unique_entities": int(incident[id_col].nunique()),
                "complete_only_median_m": round(float(inc_complete["duration_months"].median()), 2)
                if len(inc_complete)
                else np.nan,
                "complete_only_mean_m": round(float(inc_complete["duration_months"].mean()), 2)
                if len(inc_complete)
                else np.nan,
                "km_p25_m": km_p25,
                "km_median_m": km_p50,
                "km_median_ci_low_m": km_p50_low,
                "km_median_ci_high_m": km_p50_high,
                "km_p75_m": km_p75,
                f"km_rmst_{rmst_horizon}m": round(rmst, 2) if rmst is not None else np.nan,
                "km_surv_3m_pct": round(s3 * 100, 1) if s3 is not None else np.nan,
                "km_surv_6m_pct": round(s6 * 100, 1) if s6 is not None else np.nan,
                "km_surv_12m_pct": round(s12 * 100, 1) if s12 is not None else np.nan,
                "left_censored_prevalent_spells": len(prevalent),
                "left_censored_also_right_censored": int(prevalent["is_right_censored"].sum()),
                "left_censored_obs_lower_bound_median_m": round(
                    float(prevalent["duration_months"].median()), 2
                )
                if len(prevalent)
                else np.nan,
            }
        )

    curves_df = pd.concat(curve_frames, ignore_index=True) if curve_frames else pd.DataFrame()
    return pd.DataFrame(summary_rows), curves_df
