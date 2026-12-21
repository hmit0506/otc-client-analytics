"""第 3 周深化版：零泄露外生协变量特征工程模块（客户画像、历史时点评级与季末 AUM、市场行情与客户标的敞口）。"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from otc_client_analytics.config import DATA_AS_OF_DATE
from otc_client_analytics.data.cleaning import CleanedDataset

RATING_SCORE_MAP: dict[str, float] = {"A": 4.0, "B": 3.0, "C": 2.0, "D": 1.0}
EQUITY_INDICES: tuple[str, ...] = ("IDX_A", "IDX_B", "IDX_C")
ALL_UNDERLYINGS: tuple[str, ...] = ("IDX_A", "IDX_B", "IDX_C", "IDX_H", "CMD_AU")
TIER1_HUBS: frozenset[str] = frozenset({"北京", "上海", "深圳", "杭州"})
AUM_WINDOW_START: pd.Timestamp = pd.Timestamp("2023-06-30")
DEEP_DRAWDOWN_THRESHOLD: float = -0.15


def _month_end_from_ym(ym_series: pd.Series) -> pd.Series:
    return pd.to_datetime(ym_series.astype(str) + "-01") + pd.offsets.MonthEnd(0)


def _compute_client_profile_features(
    cleaned: CleanedDataset,
    panel_keys: pd.DataFrame,
    id_col: str,
) -> pd.DataFrame:
    """特征组 6：客户静态画像与时点管理人开户结构（8 维；严格隔离所有 *_snapshot_20260930 字段）。"""
    acc = cleaned.accounts_clean.copy()
    forbidden = [c for c in acc.columns if "snapshot" in c or "business_permission" in c]
    acc = acc.drop(columns=forbidden, errors="ignore")
    acc["entity_open_date"] = pd.to_datetime(acc["entity_open_date"])

    # 时点管理人开户数：仅统计截至当月末 entity_open_date <= month_end 的同管理人实体数（零未来泄露）
    mgr_open_dates: dict[str, np.ndarray] = {}
    for mgr_id, grp in acc.groupby("manager_id"):
        mgr_open_dates[str(mgr_id)] = np.sort(grp["entity_open_date"].to_numpy(dtype="datetime64[ns]"))

    if id_col == "entity_id":
        ct = acc["client_type"].fillna("")
        st = acc["strategy_tag"].fillna("")
        rg = acc["region"].fillna("")
        static = pd.DataFrame(
            {
                "entity_id": acc["entity_id"].astype("string"),
                "manager_id": acc["manager_id"].astype("string"),
                "is_private_fund": (ct == "私募证券基金").astype(int),
                "is_qfii_offshore": (ct == "QFII").astype(int),
                "is_corporate_client": (ct == "产业客户").astype(int),
                "is_quant_or_neutral_strategy": st.isin({"量化多头", "市场中性"}).astype(int),
                "is_cta_or_multi_strategy": st.isin({"CTA", "多策略"}).astype(int),
                "is_discretionary_long_strategy": (st == "主观多头").astype(int),
                "is_tier1_financial_hub": rg.isin(TIER1_HUBS).astype(int),
            }
        )
        out = panel_keys[[id_col, "ym", "month_end"]].copy()
        out[id_col] = out[id_col].astype("string")
        out = out.merge(static, on="entity_id", how="left")
    else:
        # 管理人层敏感性口径：按最早开户实体的静态属性汇总
        acc_first = acc.sort_values(["manager_id", "entity_open_date"]).drop_duplicates("manager_id")
        ct = acc_first["client_type"].fillna("")
        st = acc_first["strategy_tag"].fillna("")
        rg = acc_first["region"].fillna("")
        static = pd.DataFrame(
            {
                "manager_id": acc_first["manager_id"].astype("string"),
                "is_private_fund": (ct == "私募证券基金").astype(int),
                "is_qfii_offshore": (ct == "QFII").astype(int),
                "is_corporate_client": (ct == "产业客户").astype(int),
                "is_quant_or_neutral_strategy": st.isin({"量化多头", "市场中性"}).astype(int),
                "is_cta_or_multi_strategy": st.isin({"CTA", "多策略"}).astype(int),
                "is_discretionary_long_strategy": (st == "主观多头").astype(int),
                "is_tier1_financial_hub": rg.isin(TIER1_HUBS).astype(int),
            }
        )
        out = panel_keys[[id_col, "ym", "month_end"]].copy()
        out[id_col] = out[id_col].astype("string")
        out = out.merge(static, on="manager_id", how="left")

    counts = np.empty(len(out), dtype=float)
    me_arr = out["month_end"].to_numpy(dtype="datetime64[ns]")
    mgr_arr = out["manager_id"].astype(str).to_numpy()
    for i, (m_id, me_dt) in enumerate(zip(mgr_arr, me_arr, strict=True)):
        dates = mgr_open_dates.get(m_id)
        if dates is None or len(dates) == 0:
            counts[i] = 1.0
        else:
            counts[i] = float(max(int(np.searchsorted(dates, me_dt, side="right")), 1))
    out["manager_open_accounts_t"] = counts

    keep_cols = [
        id_col,
        "ym",
        "is_private_fund",
        "is_qfii_offshore",
        "is_corporate_client",
        "is_quant_or_neutral_strategy",
        "is_cta_or_multi_strategy",
        "is_discretionary_long_strategy",
        "is_tier1_financial_hub",
        "manager_open_accounts_t",
    ]
    return out[keep_cols]


def _compute_rating_and_aum_features(
    cleaned: CleanedDataset,
    panel_keys: pd.DataFrame,
    id_col: str,
) -> pd.DataFrame:
    """特征组 7：历史时点评级变动与季末 AUM 信号（10 维；严格区分 NaN 缺失与 0.0 规模归零）。"""
    rh = cleaned.rating_history_clean.copy()
    rh[id_col] = rh[id_col].astype("string")
    rh["effective_date"] = pd.to_datetime(rh["effective_date"])
    rh["new_score"] = rh["new_rating"].map(RATING_SCORE_MAP).astype(float)
    rh["old_score"] = rh["old_rating"].map(RATING_SCORE_MAP).astype(float)
    rh["ym_ev"] = rh["effective_date"].dt.to_period("M")
    rh["is_real_change"] = (~rh["is_initial_row"].astype(bool)) & (~rh["is_migration_reinit"].astype(bool))
    rh["delta"] = np.where(rh["is_real_change"], rh["new_score"] - rh["old_score"], 0.0)
    rh = rh.sort_values([id_col, "effective_date", "reason_order"]).reset_index(drop=True)

    qp = cleaned.quarterly_profile_clean.copy()
    qp[id_col] = qp[id_col].astype("string")
    qp["as_of_date"] = pd.to_datetime(qp["as_of_date"])
    if id_col == "manager_id":
        # 管理人层汇总：同一季末按管理人求和（全缺失保持 NaN）
        qp = (
            qp.groupby([id_col, "as_of_date"], as_index=False)["aum_yi"]
            .agg(lambda s: np.nan if s.isna().all() else float(s.sum(skipna=True)))
            .sort_values([id_col, "as_of_date"])
        )
    else:
        qp = qp.sort_values([id_col, "as_of_date"]).reset_index(drop=True)

    rh_groups = {str(k): grp for k, grp in rh.groupby(id_col, sort=False)}
    qp_groups = {str(k): grp for k, grp in qp.groupby(id_col, sort=False)}

    pk = panel_keys[[id_col, "ym", "month_end"]].copy()
    pk[id_col] = pk[id_col].astype("string")
    pk["ym_p"] = pd.PeriodIndex(pk["ym"], freq="M")

    n = len(pk)
    rating_score_t = np.full(n, 2.0, dtype=float)
    rating_change_6m = np.zeros(n, dtype=float)
    rating_downgrade_risk_6m = np.zeros(n, dtype=float)
    rating_upgrade_sales_6m = np.zeros(n, dtype=float)
    rating_downgrade_count_12m = np.zeros(n, dtype=float)

    aum_window_active = (pk["month_end"] >= AUM_WINDOW_START).astype(float).to_numpy()
    aum_is_missing = np.zeros(n, dtype=float)
    aum_is_zero = np.zeros(n, dtype=float)
    log_aum_yi_filled = np.zeros(n, dtype=float)
    aum_qoq_log_change = np.zeros(n, dtype=float)

    for ent_id, idx_grp in pk.groupby(id_col, sort=False).groups.items():
        ent_str = str(ent_id)
        idxs = np.asarray(idx_grp, dtype=int)
        mes = pk.loc[idxs, "month_end"].to_numpy()
        yms_p = pk.loc[idxs, "ym_p"].to_numpy()

        # 1) 历史评级时点回溯与滚动 6M/12M 变更统计
        r_sub = rh_groups.get(ent_str)
        if r_sub is not None and len(r_sub) > 0:
            r_dates = r_sub["effective_date"].to_numpy(dtype="datetime64[ns]")
            r_scores = r_sub["new_score"].to_numpy(dtype=float)
            r_real = r_sub["is_real_change"].to_numpy(dtype=bool)
            r_delta = r_sub["delta"].to_numpy(dtype=float)
            r_reason = r_sub["change_reason"].astype(str).to_numpy()
            r_ym_ord = r_sub["ym_ev"].astype("int64").to_numpy()

            for pos, me_dt, ym_p in zip(idxs, mes, yms_p, strict=True):
                me_ns = np.datetime64(me_dt, "ns")
                k = int(np.searchsorted(r_dates, me_ns, side="right"))
                if k > 0:
                    rating_score_t[pos] = r_scores[k - 1]

                ym_ord = int(ym_p.ordinal)
                # 严格月度滚动窗口：[t-5, t]（6 个月）与 [t-11, t]（12 个月）
                in_6m = r_real & (r_ym_ord >= ym_ord - 5) & (r_ym_ord <= ym_ord)
                if in_6m.any():
                    rating_change_6m[pos] = float(r_delta[in_6m].sum())
                    rating_downgrade_risk_6m[pos] = float(
                        np.any((r_reason[in_6m] == "风险压降") & (r_delta[in_6m] < 0))
                    )
                    rating_upgrade_sales_6m[pos] = float(
                        np.any(np.isin(r_reason[in_6m], ["销售申请", "营销推动"]) & (r_delta[in_6m] > 0))
                    )
                in_12m = r_real & (r_ym_ord >= ym_ord - 11) & (r_ym_ord <= ym_ord)
                if in_12m.any():
                    rating_downgrade_count_12m[pos] = float(np.sum(r_delta[in_12m] < 0))

        # 2) 季末 AUM 时点映射（严守 NaN vs 0.0 区分，不引入未来信息）
        q_sub = qp_groups.get(ent_str)
        if q_sub is not None and len(q_sub) > 0:
            q_dates = q_sub["as_of_date"].to_numpy(dtype="datetime64[ns]")
            q_aums = q_sub["aum_yi"].to_numpy(dtype=float)
            for pos, me_dt in zip(idxs, mes, strict=True):
                if aum_window_active[pos] < 0.5:
                    continue
                me_ns = np.datetime64(me_dt, "ns")
                k = int(np.searchsorted(q_dates, me_ns, side="right"))
                if k == 0:
                    aum_is_missing[pos] = 1.0
                    continue
                cur_val = q_aums[k - 1]
                if np.isnan(cur_val):
                    aum_is_missing[pos] = 1.0
                else:
                    aum_is_missing[pos] = 0.0
                    aum_is_zero[pos] = 1.0 if cur_val == 0.0 else 0.0
                    log_cur = float(np.log1p(max(cur_val, 0.0)))
                    log_aum_yi_filled[pos] = log_cur
                    if k >= 2 and not np.isnan(q_aums[k - 2]):
                        log_prev = float(np.log1p(max(q_aums[k - 2], 0.0)))
                        aum_qoq_log_change[pos] = float(np.clip(log_cur - log_prev, -3.0, 3.0))
        else:
            for pos in idxs:
                if aum_window_active[pos] >= 0.5:
                    aum_is_missing[pos] = 1.0

    return pd.DataFrame(
        {
            id_col: pk[id_col],
            "ym": pk["ym"],
            "rating_score_t": rating_score_t,
            "rating_change_6m": rating_change_6m,
            "rating_downgrade_risk_6m": rating_downgrade_risk_6m,
            "rating_upgrade_sales_6m": rating_upgrade_sales_6m,
            "rating_downgrade_count_12m": rating_downgrade_count_12m,
            "aum_window_active": aum_window_active,
            "aum_is_missing": aum_is_missing,
            "aum_is_zero": aum_is_zero,
            "log_aum_yi_filled": log_aum_yi_filled,
            "aum_qoq_log_change": aum_qoq_log_change,
        }
    )


def _compute_monthly_market_indicators(
    market_daily: pd.DataFrame,
    ym_list: list[str],
) -> pd.DataFrame:
    """严格按月末最近交易日截面计算 5 个挂钩标的的 1M/3M 收益、3M 实现波动率、12M 回撤及 USDCNY 3M 变动。"""
    mk = market_daily.copy()
    mk["date"] = pd.to_datetime(mk["date"])
    mk = mk.sort_values("date").reset_index(drop=True)

    # 逐交易日计算 63 日实现波动率与 252 日滚动高点回撤（仅使用 <= d 的历史交易日）
    daily_stats: dict[str, dict[str, pd.Series]] = {}
    for u in ALL_UNDERLYINGS:
        px = mk[u].astype(float)
        ret = px.pct_change()
        vol_63 = ret.rolling(window=63, min_periods=20).std() * np.sqrt(252.0)
        roll_max_252 = px.rolling(window=252, min_periods=20).max()
        dd_252 = px / roll_max_252 - 1.0
        daily_stats[u] = {"px": px, "vol": vol_63, "dd": dd_252}

    mk_dates = mk["date"].to_numpy(dtype="datetime64[ns]")
    usdcny = mk["USDCNY"].astype(float).to_numpy()

    # 覆盖 ym_list 及其往前 3 个月以便精确计算 1M/3M 月末对月末收益
    min_p = pd.Period(min(ym_list), freq="M") - 3
    max_p = pd.Period(max(ym_list), freq="M")
    ext_periods = pd.period_range(start=min_p, end=max_p, freq="M")

    me_px: dict[str, dict[str, float]] = {u: {} for u in ALL_UNDERLYINGS}
    me_vol: dict[str, dict[str, float]] = {u: {} for u in ALL_UNDERLYINGS}
    me_dd: dict[str, dict[str, float]] = {u: {} for u in ALL_UNDERLYINGS}
    me_fx: dict[str, float] = {}

    for p in ext_periods:
        ym = str(p)
        me_dt = np.datetime64(p.to_timestamp(how="end").normalize(), "ns")
        pos = int(np.searchsorted(mk_dates, me_dt, side="right")) - 1
        if pos < 0:
            continue
        me_fx[ym] = float(usdcny[pos])
        for u in ALL_UNDERLYINGS:
            me_px[u][ym] = float(daily_stats[u]["px"].iloc[pos])
            me_vol[u][ym] = float(daily_stats[u]["vol"].iloc[pos])
            me_dd[u][ym] = float(daily_stats[u]["dd"].iloc[pos])

    rows: list[dict[str, Any]] = []
    for ym in sorted(set(ym_list)):
        p = pd.Period(ym, freq="M")
        ym_1m = str(p - 1)
        ym_3m = str(p - 3)
        row: dict[str, Any] = {"ym": ym}
        row["mkt_fx_usdcny_ret_3m"] = me_fx[ym] / me_fx[ym_3m] - 1.0

        for u in ALL_UNDERLYINGS:
            row[f"ret1m_{u}"] = me_px[u][ym] / me_px[u][ym_1m] - 1.0
            row[f"ret3m_{u}"] = me_px[u][ym] / me_px[u][ym_3m] - 1.0
            row[f"vol3m_{u}"] = me_vol[u][ym]
            row[f"dd12m_{u}"] = me_dd[u][ym]

        row["mkt_eq_ret_1m"] = float(np.mean([row[f"ret1m_{u}"] for u in EQUITY_INDICES]))
        row["mkt_eq_ret_3m"] = float(np.mean([row[f"ret3m_{u}"] for u in EQUITY_INDICES]))
        row["mkt_eq_vol_3m"] = float(np.mean([row[f"vol3m_{u}"] for u in EQUITY_INDICES]))
        row["mkt_eq_drawdown_12m"] = float(np.mean([row[f"dd12m_{u}"] for u in EQUITY_INDICES]))
        rows.append(row)

    return pd.DataFrame(rows)


def _compute_client_market_exposure_features(
    cleaned: CleanedDataset,
    panel_keys: pd.DataFrame,
    market_daily: pd.DataFrame,
    id_col: str,
    fx_mode: str,
    include_reconstructed_orphans: bool,
) -> pd.DataFrame:
    """特征组 8：全市场与客户专属标的敞口加权市场环境特征（10 维，100% 因果零泄露）。"""
    ym_labels = sorted(panel_keys["ym"].astype(str).unique().tolist())
    mkt_m = _compute_monthly_market_indicators(market_daily, ym_labels).set_index("ym")

    # 准备截至各月末的合约余额（优先权 1）与历史累计有效成交标的权重（优先权 2）
    as_of = min(pd.Timestamp(DATA_AS_OF_DATE), _month_end_from_ym(pd.Series([max(ym_labels)])).iloc[0])
    month_ends = pd.date_range(start="2022-01-31", end=as_of, freq="ME")
    all_yms = [d.strftime("%Y-%m") for d in month_ends]

    fx = cleaned.fx_daily_calendar.set_index("date")[["CNYCNY", "USDCNY", "HKDCNY"]]
    fx_lookup = {
        "CNY": fx["CNYCNY"].to_dict(),
        "USD": fx["USDCNY"].to_dict(),
        "HKD": fx["HKDCNY"].to_dict(),
    }

    trades = cleaned.trades_clean[~cleaned.trades_clean["is_cancelled"]].copy()
    events = cleaned.lifecycle_events_clean[~cleaned.lifecycle_events_clean["is_cancelled_trade"]].copy()
    opening = cleaned.opening_positions_clean.copy()
    if not include_reconstructed_orphans:
        trades = trades[~trades["is_reconstructed_orphan"]].copy()
        events = events[~events["is_reconstructed_orphan_trade"]].copy()

    trades[id_col] = trades[id_col].astype("string")
    trades["trade_fx"] = [
        float(fx_lookup[ccy][dt]) for dt, ccy in zip(trades["trade_date"], trades["currency"], strict=True)
    ]
    trades["notional_cny"] = trades["notional_corrected"].astype(float) * trades["trade_fx"]
    trades["trade_ym"] = trades["trade_date"].dt.to_period("M").astype(str)

    # 1) 逐笔合约月末余额（含标的）
    op_bal = opening.set_index("trade_id")["outstanding_notional_20220104"].astype(float)
    notional_ev = events[events["event_type"] != "KNOCK_IN"].copy()
    notional_ev["ym"] = notional_ev["event_date"].dt.to_period("M").astype(str)
    ev_pivot = (
        notional_ev.pivot_table(
            index="trade_id",
            columns="ym",
            values="notional_change",
            aggfunc="sum",
            fill_value=0.0,
        )
        .reindex(columns=all_yms, fill_value=0.0)
    )
    all_tids = sorted(set(op_bal.index) | set(ev_pivot.index))
    cum_bal = (
        ev_pivot.reindex(all_tids, fill_value=0.0)
        .cumsum(axis=1)
        .add(op_bal.reindex(all_tids, fill_value=0.0), axis=0)
    )
    cum_bal = cum_bal.where(cum_bal.abs() > 1e-2, 0.0)

    tr_idx = trades.set_index("trade_id")
    meta = pd.DataFrame({"trade_id": all_tids})
    meta[id_col] = meta["trade_id"].map(tr_idx[id_col]).astype("string")
    meta["currency"] = meta["trade_id"].map(tr_idx["currency"])
    meta["trade_fx"] = meta["trade_id"].map(tr_idx["trade_fx"])
    meta["underlying"] = meta["trade_id"].map(tr_idx["underlying"])
    valid_u_mask = meta["underlying"].isin(ALL_UNDERLYINGS).to_numpy()

    # 收集每个 (entity, ym) 的存续标的 CNY 权重
    live_weights: dict[tuple[str, str], np.ndarray] = {}
    u_to_idx = {u: i for i, u in enumerate(ALL_UNDERLYINGS)}
    for me, ym in zip(month_ends, all_yms, strict=True):
        if ym not in mkt_m.index:
            continue
        bal_s = cum_bal[ym].to_numpy(dtype=float)
        mask = (bal_s > 1e-2) & valid_u_mask
        if not mask.any():
            continue
        sub = meta.loc[mask].copy()
        sub["orig_bal"] = bal_s[mask]
        if fx_mode == "valuation_date":
            me_fx_map = {ccy: float(fx_lookup[ccy][me]) for ccy in ("CNY", "USD", "HKD")}
            sub["fx_rate"] = sub["currency"].map(me_fx_map)
        else:
            sub["fx_rate"] = sub["trade_fx"]
        sub["bal_cny"] = sub["orig_bal"] * sub["fx_rate"]
        grp = sub.groupby([id_col, "underlying"], as_index=False)["bal_cny"].sum()
        for ent_id, ent_df in grp.groupby(id_col, sort=False):
            w = np.zeros(len(ALL_UNDERLYINGS), dtype=float)
            for u, val in zip(ent_df["underlying"], ent_df["bal_cny"], strict=True):
                w[u_to_idx[str(u)]] = float(val)
            tot = w.sum()
            if tot > 0:
                live_weights[(str(ent_id), ym)] = w / tot

    # 2) 回退权重：截至 ym 历史累计有效成交的标的 CNY 名义本金权重（零泄露）
    valid_tr = trades[trades["underlying"].isin(ALL_UNDERLYINGS)].copy()
    valid_tr["ym_eff"] = valid_tr["trade_ym"].where(valid_tr["trade_ym"] >= "2022-01", "2022-01")
    hist_piv = (
        valid_tr.pivot_table(
            index=[id_col, "underlying"],
            columns="ym_eff",
            values="notional_cny",
            aggfunc="sum",
            fill_value=0.0,
        )
        .reindex(columns=all_yms, fill_value=0.0)
        .cumsum(axis=1)
    )
    hist_weights: dict[tuple[str, str], np.ndarray] = {}
    for ent_id, ent_piv in hist_piv.groupby(level=0, sort=False):
        ent_str = str(ent_id)
        mat = np.zeros((len(ALL_UNDERLYINGS), len(all_yms)), dtype=float)
        for (_, u), row_vals in ent_piv.iterrows():
            mat[u_to_idx[str(u)], :] = row_vals.to_numpy(dtype=float)
        col_sums = mat.sum(axis=0)
        for j, ym in enumerate(all_yms):
            if col_sums[j] > 0:
                hist_weights[(ent_str, ym)] = mat[:, j] / col_sums[j]

    default_w = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0, 0.0], dtype=float)

    # 预提取月度标的矩阵以便 O(1) 加权点积
    ret1m_mat = {ym: np.array([mkt_m.loc[ym, f"ret1m_{u}"] for u in ALL_UNDERLYINGS]) for ym in mkt_m.index}
    ret3m_mat = {ym: np.array([mkt_m.loc[ym, f"ret3m_{u}"] for u in ALL_UNDERLYINGS]) for ym in mkt_m.index}
    vol3m_mat = {ym: np.array([mkt_m.loc[ym, f"vol3m_{u}"] for u in ALL_UNDERLYINGS]) for ym in mkt_m.index}
    dd12m_mat = {ym: np.array([mkt_m.loc[ym, f"dd12m_{u}"] for u in ALL_UNDERLYINGS]) for ym in mkt_m.index}

    pk = panel_keys[[id_col, "ym"]].copy()
    pk[id_col] = pk[id_col].astype("string")
    n = len(pk)

    c_ret1m = np.empty(n, dtype=float)
    c_ret3m = np.empty(n, dtype=float)
    c_vol3m = np.empty(n, dtype=float)
    c_dd12m = np.empty(n, dtype=float)
    c_deep_dd = np.empty(n, dtype=float)

    ent_arr = pk[id_col].astype(str).to_numpy()
    ym_arr = pk["ym"].astype(str).to_numpy()

    for i, (ent_str, ym) in enumerate(zip(ent_arr, ym_arr, strict=True)):
        w = live_weights.get((ent_str, ym))
        if w is None:
            w = hist_weights.get((ent_str, ym))
        if w is None:
            w = default_w
        c_ret1m[i] = float(np.dot(w, ret1m_mat[ym]))
        c_ret3m[i] = float(np.dot(w, ret3m_mat[ym]))
        c_vol3m[i] = float(np.dot(w, vol3m_mat[ym]))
        dd_val = float(np.dot(w, dd12m_mat[ym]))
        c_dd12m[i] = dd_val
        c_deep_dd[i] = 1.0 if dd_val <= DEEP_DRAWDOWN_THRESHOLD else 0.0

    out = pk.copy()
    out = out.merge(
        mkt_m.reset_index()[
            [
                "ym",
                "mkt_eq_ret_1m",
                "mkt_eq_ret_3m",
                "mkt_eq_vol_3m",
                "mkt_eq_drawdown_12m",
                "mkt_fx_usdcny_ret_3m",
            ]
        ],
        on="ym",
        how="left",
    )
    out["client_mkt_ret_1m"] = c_ret1m
    out["client_mkt_ret_3m"] = c_ret3m
    out["client_mkt_vol_3m"] = c_vol3m
    out["client_mkt_drawdown_12m"] = c_dd12m
    out["client_mkt_deep_drawdown_flag"] = c_deep_dd
    return out


def build_deepening_feature_panel(
    cleaned: CleanedDataset,
    base_feature_panel: pd.DataFrame,
    market_daily: pd.DataFrame,
    baseline_cfg: dict[str, Any],
) -> pd.DataFrame:
    """在第 2 周 34 维内生特征宽表基础上，无泄露并入第 3 周 28 维外生协变量（合计 62 维）。"""
    data_cfg = baseline_cfg["data"]
    entity_level = data_cfg["entity_level"]
    id_col = "entity_id" if entity_level == "account" else "manager_id"
    fx_mode = data_cfg["fx_mode"]
    include_orphans = bool(data_cfg["include_reconstructed_orphans"])

    panel = base_feature_panel.copy()
    panel[id_col] = panel[id_col].astype("string")
    panel["ym"] = panel["ym"].astype(str)

    panel_keys = panel[[id_col, "ym"]].copy()
    panel_keys["month_end"] = _month_end_from_ym(panel_keys["ym"])

    profile_df = _compute_client_profile_features(cleaned, panel_keys, id_col=id_col)
    rating_aum_df = _compute_rating_and_aum_features(cleaned, panel_keys, id_col=id_col)
    market_df = _compute_client_market_exposure_features(
        cleaned=cleaned,
        panel_keys=panel_keys,
        market_daily=market_daily,
        id_col=id_col,
        fx_mode=fx_mode,
        include_reconstructed_orphans=include_orphans,
    )

    out = (
        panel.merge(profile_df, on=[id_col, "ym"], how="left")
        .merge(rating_aum_df, on=[id_col, "ym"], how="left")
        .merge(market_df, on=[id_col, "ym"], how="left")
    )
    assert len(out) == len(panel), "合并外生特征后行数发生变化！"
    assert not any("snapshot" in c or "business_permission" in c for c in out.columns), (
        "检测到违禁快照字段混入特征表！"
    )
    return out
