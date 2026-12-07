"""关键口径敏感性对比模块（验证主结论在替代口径下的稳健性）。"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np
import pandas as pd

from otc_client_analytics.data.cleaning import CleanedDataset
from otc_client_analytics.data.panel import build_monthly_behavior_panel
from otc_client_analytics.states.definitions import (
    assign_states,
    extract_state_spells,
    get_state_order,
)
from otc_client_analytics.states.metrics import (
    compute_sojourn_summary,
    compute_state_distributions,
    compute_transition_matrices,
)


def _extract_kpis(
    scenario_name: str,
    description: str,
    cleaned: CleanedDataset,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    data_cfg = cfg["data"]
    st_cfg = cfg["states"]
    entity_level = data_cfg["entity_level"]
    id_col = "entity_id" if entity_level == "account" else "manager_id"
    state_order = get_state_order(st_cfg["scheme"])

    panel = build_monthly_behavior_panel(
        cleaned,
        entity_level=entity_level,
        fx_mode=data_cfg["fx_mode"],
        include_reconstructed_orphans=bool(data_cfg["include_reconstructed_orphans"]),
    )
    st_panel = assign_states(panel, st_cfg)
    dist_df, _, _ = compute_state_distributions(st_panel, state_order=state_order, id_col=id_col)
    probs, _, _ = compute_transition_matrices(st_panel, state_order=state_order, id_col=id_col, step=1)
    spells = extract_state_spells(st_panel, id_col=id_col)
    soj_df, _ = compute_sojourn_summary(
        spells,
        state_order=state_order,
        id_col=id_col,
        ci_level=float(cfg["uncertainty"]["ci_level"]),
        rmst_horizon=int(cfg["uncertainty"]["rmst_horizon_months"]),
    )

    dist_map = dist_df.set_index("state")["latest_share_pct"].to_dict()
    soj_map = soj_df.set_index("state")["km_median_m"].to_dict()
    latest_notional_yi = float(dist_df["latest_live_notional_cny_yi"].sum())

    if st_cfg["scheme"] == "5_state":
        active_share = dist_map.get("S1_活跃交易", 0.0)
        hold_share = dist_map.get("S2_存续观望", 0.0)
        dorm_share = dist_map.get("S3_短期休眠", 0.0)
        inact_share = dist_map.get("S4_深度沉睡", 0.0)
        p_active_stay = float(probs.loc["S1_活跃交易", "S1_活跃交易"]) * 100.0
        p_active_to_hold = float(probs.loc["S1_活跃交易", "S2_存续观望"]) * 100.0
        p_hold_to_active = float(probs.loc["S2_存续观望", "S1_活跃交易"]) * 100.0
        p_hold_to_dorm = float(probs.loc["S2_存续观望", "S3_短期休眠"]) * 100.0
        p_dorm_to_active = float(probs.loc["S3_短期休眠", "S1_活跃交易"]) * 100.0
        p_inact_to_active = float(probs.loc["S4_深度沉睡", "S1_活跃交易"]) * 100.0
        km_med_active = soj_map.get("S1_活跃交易", np.nan)
        km_med_hold = soj_map.get("S2_存续观望", np.nan)
    else:
        # 6_state 口径下将高频+常规活跃合并对照核心宏观比例，迁移率取合并后等价转移
        active_share = dist_map.get("S1_高频活跃", 0.0) + dist_map.get("S2_常规活跃", 0.0)
        hold_share = dist_map.get("S3_存续观望", 0.0)
        dorm_share = dist_map.get("S4_短期休眠", 0.0)
        inact_share = dist_map.get("S5_深度沉睡", 0.0)
        p_active_stay = np.nan
        p_active_to_hold = np.nan
        p_hold_to_active = (
            float(probs.loc["S3_存续观望", "S1_高频活跃"] + probs.loc["S3_存续观望", "S2_常规活跃"])
            * 100.0
        )
        p_hold_to_dorm = float(probs.loc["S3_存续观望", "S4_短期休眠"]) * 100.0
        p_dorm_to_active = (
            float(probs.loc["S4_短期休眠", "S1_高频活跃"] + probs.loc["S4_短期休眠", "S2_常规活跃"])
            * 100.0
        )
        p_inact_to_active = (
            float(probs.loc["S5_深度沉睡", "S1_高频活跃"] + probs.loc["S5_深度沉睡", "S2_常规活跃"])
            * 100.0
        )
        km_med_active = soj_map.get("S1_高频活跃", np.nan)
        km_med_hold = soj_map.get("S3_存续观望", np.nan)

    return {
        "scenario": scenario_name,
        "description": description,
        "entities": int(st_panel[id_col].nunique()),
        "entity_months": len(st_panel),
        "latest_live_notional_yi": round(latest_notional_yi, 2),
        "cur_active_pct": round(active_share, 2),
        "cur_holding_pct": round(hold_share, 2),
        "cur_dormant_pct": round(dorm_share, 2),
        "cur_inactive_pct": round(inact_share, 2),
        "p_active_stay_pct": round(p_active_stay, 2) if not np.isnan(p_active_stay) else np.nan,
        "p_active_to_hold_pct": round(p_active_to_hold, 2)
        if not np.isnan(p_active_to_hold)
        else np.nan,
        "p_hold_to_active_pct": round(p_hold_to_active, 2),
        "p_hold_to_dorm_pct": round(p_hold_to_dorm, 2),
        "p_dorm_to_active_pct": round(p_dorm_to_active, 2),
        "p_inact_to_active_pct": round(p_inact_to_active, 2),
        "km_median_active_m": km_med_active,
        "km_median_holding_m": km_med_hold,
    }


def run_sensitivity_suite(
    cleaned: CleanedDataset,
    base_cfg: dict[str, Any],
) -> pd.DataFrame:
    """运行主口径 + 5 项替代口径敏感性对照。"""
    scenarios: list[tuple[str, str, dict[str, Any]]] = []

    scenarios.append(("baseline", "主口径：5状态｜迁户账户(265)｜休眠≤6月｜估值日汇率｜含DQ-03", deepcopy(base_cfg)))

    c_12m = deepcopy(base_cfg)
    c_12m["states"]["dormant_max_months"] = 12
    scenarios.append(("dormant_12m", "敏感性1：休眠上限改为 12 个月", c_12m))

    c_mgr = deepcopy(base_cfg)
    c_mgr["data"]["entity_level"] = "manager"
    scenarios.append(("entity_manager", "敏感性2：主体切换为管理人级（171 户）", c_mgr))

    c_fx = deepcopy(base_cfg)
    c_fx["data"]["fx_mode"] = "trade_date"
    scenarios.append(("fx_trade_date", "敏感性3：外币存续按交易日固定汇率折算", c_fx))

    c_noorph = deepcopy(base_cfg)
    c_noorph["data"]["include_reconstructed_orphans"] = False
    scenarios.append(("exclude_dq03", "敏感性4：剔除 DQ-03 缺失新单的 39 笔孤立合约", c_noorph))

    c_6st = deepcopy(base_cfg)
    c_6st["states"]["scheme"] = "6_state"
    scenarios.append(("scheme_6_state", "敏感性5：6 状态方案（拆分高频/常规活跃）", c_6st))

    rows = [_extract_kpis(name, desc, cleaned, cfg) for name, desc, cfg in scenarios]
    return pd.DataFrame(rows)
