"""进阶版零泄露客户月度特征工程与前瞻目标构造模块。"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from otc_client_analytics.config import DATA_AS_OF_DATE, OBSERVATION_START
from otc_client_analytics.data.cleaning import CleanedDataset

STRUCTURED_PRODUCTS: frozenset[str] = frozenset({"雪球", "凤凰"})
SWAP_PRODUCTS: frozenset[str] = frozenset({"收益互换", "跨境收益互换"})
OPTION_PRODUCTS: frozenset[str] = frozenset({"香草期权", "价差期权"})


def _compute_live_maturity_and_ki_features(
    cleaned: CleanedDataset,
    id_col: str,
    fx_mode: str,
    include_reconstructed_orphans: bool,
) -> pd.DataFrame:
    """在每个月末严格基于合约期初约定的 scheduled_maturity_date 计算未来到期排期与敲入占比（零泄露）。"""
    as_of = pd.Timestamp(DATA_AS_OF_DATE)
    month_ends = pd.date_range(start="2022-01-31", end=as_of, freq="ME")
    ym_labels = [d.strftime("%Y-%m") for d in month_ends]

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

    trades["trade_fx"] = [
        float(fx_lookup[ccy][dt]) for dt, ccy in zip(trades["trade_date"], trades["currency"], strict=True)
    ]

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
        .reindex(columns=ym_labels, fill_value=0.0)
    )
    all_tids = sorted(set(op_bal.index) | set(ev_pivot.index))
    cum_bal = ev_pivot.reindex(all_tids, fill_value=0.0).cumsum(axis=1).add(
        op_bal.reindex(all_tids, fill_value=0.0), axis=0
    )
    cum_bal = cum_bal.where(cum_bal.abs() > 1e-2, 0.0)

    ki_first_ym = (
        events[events["event_type"] == "KNOCK_IN"]
        .groupby("trade_id")["event_date"]
        .min()
        .dt.to_period("M")
        .astype(str)
    )

    tr_idx = trades.set_index("trade_id")
    meta = pd.DataFrame({"trade_id": all_tids})
    meta[id_col] = meta["trade_id"].map(tr_idx[id_col])
    meta["currency"] = meta["trade_id"].map(tr_idx["currency"])
    meta["trade_fx"] = meta["trade_id"].map(tr_idx["trade_fx"])
    meta["scheduled_maturity_date"] = pd.to_datetime(
        meta["trade_id"].map(tr_idx["scheduled_maturity_date"])
    )
    meta["ki_ym"] = meta["trade_id"].map(ki_first_ym)

    records: list[pd.DataFrame] = []
    for me, ym in zip(month_ends, ym_labels, strict=True):
        bal_s = cum_bal[ym].to_numpy(dtype=float)
        live_mask = bal_s > 1e-2
        if not live_mask.any():
            continue
        sub = meta.loc[live_mask].copy()
        sub["orig_bal"] = bal_s[live_mask]
        if fx_mode == "valuation_date":
            me_fx = {ccy: float(fx_lookup[ccy][me]) for ccy in ("CNY", "USD", "HKD")}
            sub["fx_rate"] = sub["currency"].map(me_fx)
        else:
            sub["fx_rate"] = sub["trade_fx"]
        sub["bal_cny"] = sub["orig_bal"] * sub["fx_rate"]

        # 未来 1 个月与 3 个月自然到期边界（与月末截面严格对齐）
        next_1m_end = me + pd.offsets.MonthEnd(1)
        next_3m_end = me + pd.offsets.MonthEnd(3)
        mat_dt = sub["scheduled_maturity_date"]
        has_mat = mat_dt.notna()

        mat_1m = has_mat & (mat_dt <= next_1m_end)
        mat_3m = has_mat & (mat_dt <= next_3m_end)
        rem_months = np.where(
            has_mat,
            np.maximum((mat_dt - me).dt.days.fillna(0.0).to_numpy(dtype=float), 0.0) / 30.4375,
            0.0,
        )
        sub["bal_mat_1m"] = np.where(mat_1m, sub["bal_cny"], 0.0)
        sub["bal_mat_3m"] = np.where(mat_3m, sub["bal_cny"], 0.0)
        sub["cnt_mat_3m"] = mat_3m.astype(int)
        sub["bal_known_mat"] = np.where(has_mat, sub["bal_cny"], 0.0)
        sub["bal_x_rem"] = np.where(has_mat, sub["bal_cny"] * rem_months, 0.0)

        is_ki = sub["ki_ym"].notna() & (sub["ki_ym"] <= ym)
        sub["bal_ki"] = np.where(is_ki, sub["bal_cny"], 0.0)

        agg = sub.groupby(id_col, as_index=False).agg(
            _total_bal_cny=("bal_cny", "sum"),
            _total_cnt=("trade_id", "count"),
            _bal_mat_1m=("bal_mat_1m", "sum"),
            _bal_mat_3m=("bal_mat_3m", "sum"),
            _cnt_mat_3m=("cnt_mat_3m", "sum"),
            _bal_known_mat=("bal_known_mat", "sum"),
            _bal_x_rem=("bal_x_rem", "sum"),
            _bal_ki=("bal_ki", "sum"),
        )
        agg["maturing_notional_share_1m"] = np.where(
            agg["_total_bal_cny"] > 0, agg["_bal_mat_1m"] / agg["_total_bal_cny"], 0.0
        )
        agg["maturing_notional_share_3m"] = np.where(
            agg["_total_bal_cny"] > 0, agg["_bal_mat_3m"] / agg["_total_bal_cny"], 0.0
        )
        agg["maturing_contract_share_3m"] = np.where(
            agg["_total_cnt"] > 0, agg["_cnt_mat_3m"] / agg["_total_cnt"], 0.0
        )
        agg["weighted_avg_remaining_months"] = np.where(
            agg["_bal_known_mat"] > 0, agg["_bal_x_rem"] / agg["_bal_known_mat"], 0.0
        )
        agg["all_positions_mature_within_3m"] = (
            (agg["_total_cnt"] > 0) & (agg["maturing_contract_share_3m"] >= 0.9999)
        ).astype(int)
        agg["ki_live_notional_share"] = np.where(
            agg["_total_bal_cny"] > 0, agg["_bal_ki"] / agg["_total_bal_cny"], 0.0
        )
        agg["ym"] = ym
        records.append(
            agg[
                [
                    id_col,
                    "ym",
                    "maturing_notional_share_1m",
                    "maturing_notional_share_3m",
                    "maturing_contract_share_3m",
                    "weighted_avg_remaining_months",
                    "all_positions_mature_within_3m",
                    "ki_live_notional_share",
                ]
            ]
        )

    return pd.concat(records, ignore_index=True)


def _compute_product_mix_12m(
    cleaned: CleanedDataset,
    state_panel: pd.DataFrame,
    id_col: str,
    include_reconstructed_orphans: bool,
) -> pd.DataFrame:
    """计算近 12 个月有效新开仓的产品结构占比（雪球凤凰 / 互换 / 期权，严格后向滚动）。"""
    fx = cleaned.fx_daily_calendar.set_index("date")[["CNYCNY", "USDCNY", "HKDCNY"]]
    fx_lookup = {
        "CNY": fx["CNYCNY"].to_dict(),
        "USD": fx["USDCNY"].to_dict(),
        "HKD": fx["HKDCNY"].to_dict(),
    }

    trades = cleaned.trades_clean[cleaned.trades_clean["is_valid_new_trade"]].copy()
    if not include_reconstructed_orphans:
        trades = trades[~trades["is_reconstructed_orphan"]].copy()
    # 仅使用已知产品类型的成交计算产品集中度
    trades = trades[trades["product_type"].notna()].copy()
    trades["trade_fx"] = [
        float(fx_lookup[ccy][dt]) for dt, ccy in zip(trades["trade_date"], trades["currency"], strict=True)
    ]
    trades["notional_cny"] = trades["notional_corrected"] * trades["trade_fx"]
    trades["ym"] = trades["trade_date"].dt.to_period("M").astype(str)

    trades["notional_structured"] = np.where(
        trades["product_type"].isin(STRUCTURED_PRODUCTS), trades["notional_cny"], 0.0
    )
    trades["notional_swap"] = np.where(
        trades["product_type"].isin(SWAP_PRODUCTS), trades["notional_cny"], 0.0
    )
    trades["notional_option"] = np.where(
        trades["product_type"].isin(OPTION_PRODUCTS), trades["notional_cny"], 0.0
    )

    m_prod = trades.groupby([id_col, "ym"], as_index=False).agg(
        _tot_1m=("notional_cny", "sum"),
        _str_1m=("notional_structured", "sum"),
        _swp_1m=("notional_swap", "sum"),
        _opt_1m=("notional_option", "sum"),
    )

    grid = state_panel[[id_col, "ym", "month_idx"]].sort_values([id_col, "month_idx"]).copy()
    grid = grid.merge(m_prod, on=[id_col, "ym"], how="left")
    for col in ("_tot_1m", "_str_1m", "_swp_1m", "_opt_1m"):
        grid[col] = grid[col].fillna(0.0)

    grp = grid.groupby(id_col, sort=False)
    tot_12m = grp["_tot_1m"].transform(lambda s: s.rolling(12, min_periods=1).sum())
    str_12m = grp["_str_1m"].transform(lambda s: s.rolling(12, min_periods=1).sum())
    swp_12m = grp["_swp_1m"].transform(lambda s: s.rolling(12, min_periods=1).sum())
    opt_12m = grp["_opt_1m"].transform(lambda s: s.rolling(12, min_periods=1).sum())

    grid["structured_product_share_12m"] = np.where(tot_12m > 0, str_12m / tot_12m, 0.0)
    grid["swap_product_share_12m"] = np.where(tot_12m > 0, swp_12m / tot_12m, 0.0)
    grid["option_product_share_12m"] = np.where(tot_12m > 0, opt_12m / tot_12m, 0.0)

    return grid[
        [
            id_col,
            "ym",
            "structured_product_share_12m",
            "swap_product_share_12m",
            "option_product_share_12m",
        ]
    ]


def build_advanced_feature_panel(
    cleaned: CleanedDataset,
    state_panel: pd.DataFrame,
    baseline_cfg: dict[str, Any],
    horizons: tuple[int, ...] = (1, 3),
) -> pd.DataFrame:
    """构建零泄露的客户月度进阶特征宽表与前瞻目标列。

    所有特征严格仅依赖 <= month_end 的历史或合约期初约定信息；
    前瞻目标仅由严格连续月步长 shift(-h) 生成，供滚动验证器按 target_ym 截断。
    """
    data_cfg = baseline_cfg["data"]
    st_cfg = baseline_cfg["states"]
    entity_level = data_cfg["entity_level"]
    id_col = "entity_id" if entity_level == "account" else "manager_id"
    dormant_max = int(st_cfg["dormant_max_months"])
    active_win = int(st_cfg["active_window_months"])
    obs_start = pd.Timestamp(OBSERVATION_START)

    df = state_panel.sort_values([id_col, "month_idx"]).copy()
    df["month_end"] = pd.to_datetime(df["month_end"])
    df["open_date"] = pd.to_datetime(df["open_date"])

    # 1) Block 1: state_clock（严格因果的停留时长与规则时钟）
    spell_age: list[int] = []
    left_cens_flags: list[int] = []
    hist_dormant_cnts: list[int] = []

    for _, g in df.groupby(id_col, sort=False):
        open_before_window = bool(g["open_date"].iloc[0] < obs_start)
        prev_st: str | None = None
        age = 0
        in_first_spell = True
        dorm_entries = 0
        prev_is_sleep = False
        for row in g.itertuples(index=False):
            st = str(row.state)
            if prev_st is None or st != prev_st:
                if prev_st is not None:
                    in_first_spell = False
                age = 1
            else:
                age += 1

            is_sleep = st in ("S3_短期休眠", "S4_深度沉睡", "S4_短期休眠", "S5_深度沉睡")
            if is_sleep and not prev_is_sleep:
                dorm_entries += 1

            is_lc = int(in_first_spell and open_before_window and int(g["month_idx"].iloc[0]) == 0)
            spell_age.append(age)
            left_cens_flags.append(is_lc)
            hist_dormant_cnts.append(dorm_entries)

            prev_st = st
            prev_is_sleep = is_sleep

    df["spell_age_months"] = spell_age
    df["log_spell_age"] = np.log1p(df["spell_age_months"]).round(6)
    df["is_left_censored_spell"] = left_cens_flags
    df["months_since_last_new_trade_filled"] = df["months_since_last_new_trade"].fillna(99.0)
    df["s3_approaching_cap"] = (
        df["state"].isin(("S3_短期休眠", "S4_短期休眠")) & (df["zero_position_streak_months"] >= dormant_max)
    ).astype(int)

    # S1 滚动窗即将到期指示器：最近 (active_win - 1) 个月零新开仓，若下月再无新单将必离活跃状态
    active_states = ("S1_活跃交易", "S1_高频活跃", "S2_常规活跃")
    grp = df.groupby(id_col, sort=False)
    if active_win >= 2:
        recent_sub = grp["new_trade_count_1m"].transform(
            lambda s: s.rolling(active_win - 1, min_periods=1).sum()
        )
        df["s1_expiring_window"] = (df["state"].isin(active_states) & (recent_sub == 0)).astype(int)
    else:
        df["s1_expiring_window"] = df["state"].isin(active_states).astype(int)

    # 2) Block 2 + Block 4 部分: 未来合约到期排期与敲入本金占比
    mat_df = _compute_live_maturity_and_ki_features(
        cleaned=cleaned,
        id_col=id_col,
        fx_mode=data_cfg["fx_mode"],
        include_reconstructed_orphans=bool(data_cfg["include_reconstructed_orphans"]),
    )
    df = df.merge(mat_df, on=[id_col, "ym"], how="left")
    for col in (
        "maturing_notional_share_1m",
        "maturing_notional_share_3m",
        "maturing_contract_share_3m",
        "weighted_avg_remaining_months",
        "all_positions_mature_within_3m",
        "ki_live_notional_share",
    ):
        df[col] = df[col].fillna(0.0)
    df["all_positions_mature_within_3m"] = df["all_positions_mature_within_3m"].astype(int)

    # 3) Block 3: trading_momentum（严格后向滚动与历史峰值比）
    grp = df.groupby(id_col, sort=False)
    df["new_trade_count_prev_3m"] = (
        grp["new_trade_count_3m"].shift(3).fillna(0.0).astype(int)
    )
    df["trade_count_momentum_3m"] = (
        np.log1p(df["new_trade_count_3m"]) - np.log1p(df["new_trade_count_prev_3m"])
    ).round(6)
    df["log_outstanding_notional_cny"] = np.log1p(
        df["outstanding_notional_cny"].clip(lower=0.0) / 1e6
    ).round(6)
    hist_peak = grp["outstanding_notional_cny"].cummax()
    df["notional_vs_hist_peak_ratio"] = np.where(
        hist_peak > 1e-2, df["outstanding_notional_cny"] / hist_peak, 0.0
    ).round(6)
    df["log_new_notional_3m"] = np.log1p(
        df["new_trade_notional_cny_3m"].clip(lower=0.0) / 1e6
    ).round(6)

    # 4) Block 4: lifecycle_stress（近 3 个月平仓、提前终止、敲出、到期与净扩缩仓）
    for src, dst in (
        ("early_term_count_1m", "early_term_count_3m"),
        ("partial_unwind_count_1m", "partial_unwind_count_3m"),
        ("knock_out_count_1m", "knock_out_count_3m"),
        ("maturity_count_1m", "maturity_count_3m"),
    ):
        df[dst] = grp[src].transform(lambda s: s.rolling(3, min_periods=1).sum()).astype(int)
    df["runoff_event_count_3m"] = (
        df["early_term_count_3m"]
        + df["partial_unwind_count_3m"]
        + df["knock_out_count_3m"]
        + df["maturity_count_3m"]
    ).astype(int)
    df["net_trade_minus_runoff_3m"] = (
        df["new_trade_count_3m"]
        - (df["maturity_count_3m"] + df["knock_out_count_3m"] + df["early_term_count_3m"])
    ).astype(int)

    # 5) Block 5: product_and_history（产品集中度、历史休眠次数与开户账龄）
    prod_df = _compute_product_mix_12m(
        cleaned=cleaned,
        state_panel=df,
        id_col=id_col,
        include_reconstructed_orphans=bool(data_cfg["include_reconstructed_orphans"]),
    )
    df = df.merge(prod_df, on=[id_col, "ym"], how="left")
    df["hist_dormant_spells_count"] = hist_dormant_cnts
    df["account_tenure_months"] = (
        np.maximum((df["month_end"] - df["open_date"]).dt.days.to_numpy(dtype=float), 0.0)
        / 30.4375
    ).round(2)

    # 6) 构造严格连续步长的前瞻目标列（target_state_{h}m, target_ym_{h}m, target_month_idx_{h}m）
    df = df.sort_values([id_col, "month_idx"]).reset_index(drop=True)
    grp = df.groupby(id_col, sort=False)
    for h in horizons:
        next_idx = grp["month_idx"].shift(-h)
        next_st = grp["state"].shift(-h)
        next_ym = grp["ym"].shift(-h)
        valid = next_st.notna() & ((next_idx - df["month_idx"]) == h)
        df[f"target_state_{h}m"] = np.where(valid, next_st, pd.NA)
        df[f"target_ym_{h}m"] = np.where(valid, next_ym, pd.NA)
        df[f"target_month_idx_{h}m"] = np.where(valid, next_idx, np.nan)

    return df


def summarize_feature_health(
    feature_panel: pd.DataFrame,
    feature_blocks: dict[str, list[str]],
) -> pd.DataFrame:
    """输出各特征块的覆盖率、缺失值与分位数体检表。"""
    rows: list[dict[str, Any]] = []
    for block_name, cols in feature_blocks.items():
        for col in cols:
            s = pd.to_numeric(feature_panel[col], errors="coerce")
            rows.append(
                {
                    "block": block_name,
                    "feature": col,
                    "n_rows": len(s),
                    "null_count": int(s.isna().sum()),
                    "inf_count": int(np.isinf(s.to_numpy(dtype=float)).sum()),
                    "zero_pct": round(float((s == 0).mean() * 100.0), 2),
                    "mean": round(float(s.mean()), 4),
                    "std": round(float(s.std()), 4),
                    "min": round(float(s.min()), 4),
                    "p50": round(float(s.median()), 4),
                    "p95": round(float(s.quantile(0.95)), 4),
                    "max": round(float(s.max()), 4),
                }
            )
    return pd.DataFrame(rows)
