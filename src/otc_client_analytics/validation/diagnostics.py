"""基础版方法边界诊断（时间齐次性与停留时长依赖性初探，为第 2 周选型提供客观依据）。"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

from otc_client_analytics.states.metrics import build_transition_pairs


def diagnose_time_homogeneity(
    state_panel: pd.DataFrame,
    state_order: list[str],
    id_col: str = "entity_id",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """按年份对比 1 期核心迁移概率的时变漂移，并做逐起点行卡方异质性初检。"""
    pairs = build_transition_pairs(state_panel, id_col=id_col, step=1)
    pairs["origin_year"] = pairs["origin_ym"].str.slice(0, 4)

    yearly_rows: list[dict[str, Any]] = []
    for yr, grp in pairs.groupby("origin_year"):
        ct = pd.crosstab(grp["origin_state"], grp["dest_state"]).reindex(
            index=state_order, columns=state_order, fill_value=0
        )
        probs = ct.div(ct.sum(axis=1).replace(0, np.nan), axis=0)
        row: dict[str, Any] = {
            "year": str(yr),
            "total_transitions": len(grp),
            "unique_entities": int(grp[id_col].nunique()),
        }
        if "S1_活跃交易" in state_order:
            row["S1_stay_pct"] = round(float(probs.loc["S1_活跃交易", "S1_活跃交易"]) * 100, 2)
            row["S1_to_S2_pct"] = round(float(probs.loc["S1_活跃交易", "S2_存续观望"]) * 100, 2)
            row["S2_to_S1_pct"] = round(float(probs.loc["S2_存续观望", "S1_活跃交易"]) * 100, 2)
            row["S2_to_S3_pct"] = round(float(probs.loc["S2_存续观望", "S3_短期休眠"]) * 100, 2)
            row["S3_to_S1_pct"] = round(float(probs.loc["S3_短期休眠", "S1_活跃交易"]) * 100, 2)
            row["S4_to_S1_pct"] = round(float(probs.loc["S4_深度沉睡", "S1_活跃交易"]) * 100, 2)
        yearly_rows.append(row)

    # 逐起点状态做（年份 × 目标状态）列联表卡方检验（注：仅作探索性参考，客户聚类会使名义 p 值偏小）
    test_rows: list[dict[str, Any]] = []
    for o_st in state_order:
        sub = pairs[pairs["origin_state"] == o_st]
        ct = pd.crosstab(sub["origin_year"], sub["dest_state"])
        ct = ct.loc[ct.sum(axis=1) > 0, ct.sum(axis=0) > 0]
        if ct.shape[0] >= 2 and ct.shape[1] >= 2:
            chi2, pval, dof, _ = chi2_contingency(ct)
            test_rows.append(
                {
                    "origin_state": o_st,
                    "transitions": len(sub),
                    "chi2_stat": round(float(chi2), 2),
                    "dof": int(dof),
                    "nominal_p_value": round(float(pval), 6),
                    "note": "未校正客户内自相关，仅作探索性异质性指示",
                }
            )

    return pd.DataFrame(yearly_rows), pd.DataFrame(test_rows)


def diagnose_duration_dependence(
    state_panel: pd.DataFrame,
    spells: pd.DataFrame,
    id_col: str = "entity_id",
    exclude_states: tuple[str, ...] = ("S3_短期休眠", "S4_短期休眠"),
) -> pd.DataFrame:
    """在无定义性上限的状态上（严格仅用新进入片段），检查月度离开风险率是否随停留时长变化。"""
    incident_spells = spells[
        (~spells["is_left_censored"]) & (~spells["state"].isin(exclude_states))
    ].copy()

    # 展开每个新进入片段的逐月停留年龄 age = 1..duration，最后 1 月是否观察到离开取决于 event_observed
    obs_rows: list[dict[str, Any]] = []
    for r in incident_spells.itertuples(index=False):
        dur = int(r.duration_months)
        ev_obs = bool(r.event_observed)
        for age in range(1, dur + 1):
            exited = ev_obs and (age == dur)
            obs_rows.append(
                {
                    "state": r.state,
                    id_col: getattr(r, id_col),
                    "age_months": age,
                    "exited": int(exited),
                }
            )

    if not obs_rows:
        return pd.DataFrame()

    age_df = pd.DataFrame(obs_rows)
    bins = [0, 3, 6, 12, 60]
    labels = ["1-3月", "4-6月", "7-12月", "13月+"]
    age_df["age_bucket"] = pd.cut(age_df["age_months"], bins=bins, labels=labels)

    summary = (
        age_df.groupby(["state", "age_bucket"], observed=True)
        .agg(
            person_months=("exited", "count"),
            exits=("exited", "sum"),
            unique_entities=(id_col, "nunique"),
        )
        .reset_index()
    )
    summary["monthly_exit_hazard_pct"] = (summary["exits"] / summary["person_months"] * 100.0).round(2)
    return summary
