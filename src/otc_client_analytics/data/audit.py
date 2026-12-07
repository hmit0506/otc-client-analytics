"""原始数据系统化质量审计与事件语义字典构建模块。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from otc_client_analytics.config import DATA_AS_OF_DATE, INTERIM_DATA_DIR, OBSERVATION_START
from otc_client_analytics.data.loader import DATE_COLUMNS, RawDataset, load_raw_dataset

PRIMARY_KEYS: dict[str, list[str]] = {
    "trades": ["trade_id"],
    "lifecycle_events": ["event_id"],
    "opening_positions": ["trade_id"],
    "accounts": ["account_id"],
    "account_profile_quarterly": ["account_id", "as_of_date"],
    "client_rating_changes": ["account_id", "effective_date", "change_reason"],
    "market_daily": ["date"],
    "trading_calendar": ["date"],
}

# 用于同日多事件排序的候选优先顺序（仅用于账实核对尝试，具体排序问题会在审计中显式检出）
EVENT_ORDER_MAP: dict[str, int] = {
    "NEW": 10,
    "TRANSFER_IN": 15,
    "KNOCK_IN": 20,
    "PARTIAL_UNWIND": 30,
    "KNOCK_OUT": 40,
    "MATURITY": 50,
    "EARLY_TERMINATION": 60,
    "TRANSFER_OUT": 70,
    "CANCEL": 80,
}


def _to_builtin(obj: Any) -> Any:
    """将 numpy/pandas 标量递归转为标准 JSON 可序列化对象。"""
    if isinstance(obj, dict):
        return {str(k): _to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_builtin(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        if np.isnan(obj) or np.isinf(obj):
            return None
        return float(obj)
    if isinstance(obj, (pd.Timestamp,)):
        return None if pd.isna(obj) else obj.strftime("%Y-%m-%d")
    if pd.isna(obj) if not isinstance(obj, (str, bytes, bool)) else False:
        return None
    return obj


def audit_table_health(
    raw_parsed: RawDataset,
    raw_unparsed: RawDataset,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """第 1 块：8 张表全量体检（行数、主键、重复、缺失、日期合法性与字段逻辑）。"""
    summary_rows: list[dict[str, Any]] = []
    missing_rows: list[dict[str, Any]] = []

    parsed_map = raw_parsed.as_dict()
    unparsed_map = raw_unparsed.as_dict()

    for name, df in parsed_map.items():
        df_str = unparsed_map[name]
        pk_cols = PRIMARY_KEYS[name]
        pk_dup = int(df.duplicated(subset=pk_cols, keep=False).sum())
        full_dup = int(df.duplicated(keep=False).sum())

        date_min = None
        date_max = None
        invalid_dates = 0
        for dcol in DATE_COLUMNS[name]:
            non_null_raw = df_str[dcol].notna()
            parsed_null = df[dcol].isna()
            invalid_dates += int((non_null_raw & parsed_null).sum())
            if df[dcol].notna().any():
                cmin = df[dcol].min()
                cmax = df[dcol].max()
                date_min = cmin if date_min is None else min(date_min, cmin)
                date_max = cmax if date_max is None else max(date_max, cmax)

        summary_rows.append(
            {
                "table": name,
                "rows": len(df),
                "cols": df.shape[1],
                "primary_key": "+".join(pk_cols),
                "pk_duplicate_rows": pk_dup,
                "full_duplicate_rows": full_dup,
                "invalid_date_values": invalid_dates,
                "min_date": date_min.strftime("%Y-%m-%d") if date_min is not None else "",
                "max_date": date_max.strftime("%Y-%m-%d") if date_max is not None else "",
            }
        )

        for col in df.columns:
            null_cnt = int(df[col].isna().sum())
            missing_rows.append(
                {
                    "table": name,
                    "column": col,
                    "dtype": str(df[col].dtype),
                    "null_count": null_cnt,
                    "null_pct": round(null_cnt / len(df) * 100, 4) if len(df) else 0.0,
                    "nunique": int(df[col].nunique(dropna=True)),
                }
            )

    # 字段级与跨表引用逻辑校验
    trades = raw_parsed.trades
    events = raw_parsed.lifecycle_events
    opening = raw_parsed.opening_positions
    accounts = raw_parsed.accounts
    market = raw_parsed.market_daily
    calendar = raw_parsed.trading_calendar

    as_of = pd.Timestamp(DATA_AS_OF_DATE)
    obs_start = pd.Timestamp(OBSERVATION_START)

    is_sb = trades["product_type"].isin(["雪球", "凤凰"])
    logic_checks: dict[str, Any] = {
        "trades_notional_le_0": int((trades["notional"] <= 0).sum()),
        "trades_tenor_le_0": int((trades["tenor_months"] <= 0).sum()),
        "trades_booking_before_trade": int((trades["booking_date"] < trades["trade_date"]).sum()),
        "trades_start_before_trade": int((trades["start_date"] < trades["trade_date"]).sum()),
        "trades_maturity_before_start": int(
            (trades["scheduled_maturity_date"] < trades["start_date"]).sum()
        ),
        "trades_trade_date_after_as_of": int((trades["trade_date"] > as_of).sum()),
        "trades_booking_date_after_as_of": int((trades["booking_date"] > as_of).sum()),
        "trades_snowball_phoenix_missing_barriers": int(
            trades.loc[is_sb, ["ko_barrier_pct", "ki_barrier_pct", "coupon_rate_pct"]]
            .isna()
            .any(axis=1)
            .sum()
        ),
        "trades_non_sp_with_barriers": int(
            trades.loc[~is_sb, ["ko_barrier_pct", "ki_barrier_pct", "coupon_rate_pct"]]
            .notna()
            .any(axis=1)
            .sum()
        ),
        "trades_orphan_account_id": int((~trades["account_id"].isin(accounts["account_id"])).sum()),
        "events_after_as_of": int((events["event_date"] > as_of).sum()),
        "events_before_obs_start": int((events["event_date"] < obs_start).sum()),
        "events_negative_notional_after": int((events["notional_after"] < 0).sum()),
        "events_orphan_trade_id": int((~events["trade_id"].isin(trades["trade_id"])).sum()),
        "events_orphan_account_id": int((~events["account_id"].isin(accounts["account_id"])).sum()),
        "opening_notional_le_0": int((opening["outstanding_notional_20220104"] <= 0).sum()),
        "opening_orphan_trade_id": int((~opening["trade_id"].isin(trades["trade_id"])).sum()),
        "opening_orphan_account_id": int(
            (~opening["account_id"].isin(accounts["account_id"])).sum()
        ),
        "accounts_open_after_as_of": int((accounts["account_open_date"] > as_of).sum()),
        "accounts_aum_lt_0": int((accounts["aum_current_yi"] < 0).sum()),
        "accounts_aum_eq_0": int((accounts["aum_current_yi"] == 0).sum()),
        "accounts_permission_counts": accounts["business_permission_status"]
        .value_counts(dropna=False)
        .to_dict(),
    }

    # 事件表与交易表的字段一致性（account_id / currency / source_system）
    ev_tr = events.merge(
        trades[["trade_id", "account_id", "currency", "source_system", "trade_date", "start_date"]],
        on="trade_id",
        how="left",
        suffixes=("_event", "_trade"),
    )
    logic_checks["events_account_mismatch_vs_trades"] = int(
        (ev_tr["account_id_event"] != ev_tr["account_id_trade"]).sum()
    )
    logic_checks["events_currency_mismatch_vs_trades"] = int(
        (ev_tr["currency_event"] != ev_tr["currency_trade"]).sum()
    )
    logic_checks["events_system_mismatch_vs_trades"] = int(
        (ev_tr["source_system_event"] != ev_tr["source_system_trade"]).sum()
    )
    logic_checks["events_before_trade_date"] = int(
        (ev_tr["event_date"] < ev_tr["trade_date"]).sum()
    )

    # 期初持仓表与交易表核对
    op_tr = opening.merge(
        trades[
            [
                "trade_id",
                "account_id",
                "currency",
                "notional",
                "trade_date",
                "start_date",
                "scheduled_maturity_date",
                "trade_status",
            ]
        ],
        on="trade_id",
        how="left",
        suffixes=("_open", "_trade"),
    )
    logic_checks["opening_account_mismatch_vs_trades"] = int(
        (op_tr["account_id_open"] != op_tr["account_id_trade"]).sum()
    )
    logic_checks["opening_currency_mismatch_vs_trades"] = int(
        (op_tr["currency_open"] != op_tr["currency_trade"]).sum()
    )
    logic_checks["opening_trade_date_ge_20220104"] = int((op_tr["trade_date"] >= obs_start).sum())
    logic_checks["opening_start_date_gt_20220104"] = int((op_tr["start_date"] > obs_start).sum())
    logic_checks["opening_notional_gt_trade_notional"] = int(
        (op_tr["outstanding_notional_20220104"] > op_tr["notional"] + 1e-6).sum()
    )
    logic_checks["opening_notional_lt_trade_notional"] = int(
        (op_tr["outstanding_notional_20220104"] < op_tr["notional"] - 1e-6).sum()
    )

    # 市场行情与交易日历一致性
    cal_to_asof = calendar[calendar["date"] <= as_of]
    cal_trading_days = set(cal_to_asof.loc[cal_to_asof["is_trading_day"] == 1, "date"])
    mkt_days = set(market["date"])
    logic_checks["calendar_missing_natural_days"] = int(
        (calendar["date"].max() - calendar["date"].min()).days + 1 - len(calendar)
    )
    logic_checks["market_missing_trading_days"] = len(cal_trading_days - mkt_days)
    logic_checks["market_extra_non_trading_days"] = len(mkt_days - cal_trading_days)
    price_cols = ["IDX_A", "IDX_B", "IDX_C", "IDX_H", "CMD_AU", "USDCNY", "HKDCNY"]
    logic_checks["market_non_positive_values"] = int((market[price_cols] <= 0).any(axis=1).sum())

    return pd.DataFrame(summary_rows), pd.DataFrame(missing_rows), logic_checks


def audit_calendar_boundaries(raw: RawDataset) -> tuple[pd.DataFrame, dict[str, Any]]:
    """第 2 块：非交易日四层核查与窗口边界检验。"""
    cal = raw.trading_calendar.set_index("date")["is_trading_day"]
    trades = raw.trades
    events = raw.lifecycle_events
    opening = raw.opening_positions
    obs_start = pd.Timestamp(OBSERVATION_START)

    def non_trading_count(series: pd.Series) -> int:
        mapped = series.map(cal)
        return int((mapped == 0).sum())

    ev_with_cal = events.copy()
    ev_with_cal["is_trading_day"] = ev_with_cal["event_date"].map(cal)
    ev_with_cal["in_opening_positions"] = ev_with_cal["trade_id"].isin(opening["trade_id"])

    ntd_events = ev_with_cal[ev_with_cal["is_trading_day"] == 0]
    ntd_breakdown = (
        ntd_events.groupby(["event_type", "currency"], dropna=False)
        .agg(
            event_count=("event_id", "count"),
            min_date=("event_date", "min"),
            max_date=("event_date", "max"),
            before_obs_start=("event_date", lambda s: int((s < obs_start).sum())),
        )
        .reset_index()
    )

    pre_obs = ev_with_cal[ev_with_cal["event_date"] < obs_start].merge(
        trades[["trade_id", "trade_date", "scheduled_maturity_date", "trade_status"]],
        on="trade_id",
        how="left",
    )

    on_obs = ev_with_cal[ev_with_cal["event_date"] == obs_start]
    on_obs_in_opening = on_obs[on_obs["in_opening_positions"]]

    summary: dict[str, Any] = {
        "non_trading_day_counts": {
            "trades.trade_date": non_trading_count(trades["trade_date"]),
            "trades.booking_date": non_trading_count(trades["booking_date"]),
            "trades.start_date": non_trading_count(trades["start_date"]),
            "trades.scheduled_maturity_date": non_trading_count(trades["scheduled_maturity_date"]),
            "lifecycle_events.event_date": len(ntd_events),
            "client_rating_changes.effective_date": non_trading_count(
                raw.client_rating_changes["effective_date"]
            ),
            "account_profile_quarterly.as_of_date": non_trading_count(
                raw.account_profile_quarterly["as_of_date"]
            ),
        },
        "pre_obs_start_events_total": len(pre_obs),
        "pre_obs_start_events_by_type": pre_obs["event_type"].value_counts().to_dict(),
        "pre_obs_start_in_opening_positions": int(pre_obs["in_opening_positions"].sum()),
        "pre_obs_start_dates": sorted(pre_obs["event_date"].dt.strftime("%Y-%m-%d").unique().tolist()),
        "pre_obs_start_samples": pre_obs[
            [
                "event_id",
                "trade_id",
                "account_id",
                "event_date",
                "event_type",
                "notional_change",
                "in_opening_positions",
                "trade_status",
            ]
        ]
        .head(10)
        .to_dict(orient="records"),
        "on_obs_start_events_total": len(on_obs),
        "on_obs_start_events_by_type": on_obs["event_type"].value_counts().to_dict(),
        "on_obs_start_in_opening_by_type": on_obs_in_opening["event_type"].value_counts().to_dict(),
        "non_trading_fx_events": int(
            ntd_events["currency"].isin(["USD", "HKD"]).sum()
        ),
    }

    return ntd_breakdown, summary


def audit_entity_and_migration(raw: RawDataset) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """第 3 块：客户主体层级（account_id / legacy_account_id / manager_id）与迁户核查。"""
    accounts = raw.accounts.copy()
    trades = raw.trades
    events = raw.lifecycle_events

    # 1) legacy_account_id 迁户链分析
    legacy_links = accounts[accounts["legacy_account_id"].notna()][
        [
            "account_id",
            "legacy_account_id",
            "manager_id",
            "client_type",
            "account_open_date",
            "business_permission_status",
            "client_rating_current",
        ]
    ].copy()

    acc_lookup = accounts.set_index("account_id")
    legacy_links["legacy_exists_in_accounts"] = legacy_links["legacy_account_id"].isin(
        accounts["account_id"]
    )
    legacy_links["legacy_manager_id"] = legacy_links["legacy_account_id"].map(
        acc_lookup["manager_id"]
    )
    legacy_links["same_manager"] = legacy_links["manager_id"] == legacy_links["legacy_manager_id"]
    legacy_links["legacy_open_date"] = legacy_links["legacy_account_id"].map(
        acc_lookup["account_open_date"]
    )
    legacy_links["legacy_permission"] = legacy_links["legacy_account_id"].map(
        acc_lookup["business_permission_status"]
    )
    legacy_links["legacy_client_type"] = legacy_links["legacy_account_id"].map(
        acc_lookup["client_type"]
    )

    # 关联交易/事件时间边界检查旧账户与新账户是否存在时间重叠
    ev_bounds = events.groupby("account_id")["event_date"].agg(
        first_event="min", last_event="max", event_count="count"
    )
    tr_bounds = trades.groupby("account_id")["trade_date"].agg(
        first_trade="min", last_trade="max", trade_count="count"
    )
    legacy_links["new_first_trade"] = legacy_links["account_id"].map(tr_bounds["first_trade"])
    legacy_links["new_last_trade"] = legacy_links["account_id"].map(tr_bounds["last_trade"])
    legacy_links["legacy_first_trade"] = legacy_links["legacy_account_id"].map(
        tr_bounds["first_trade"]
    )
    legacy_links["legacy_last_trade"] = legacy_links["legacy_account_id"].map(
        tr_bounds["last_trade"]
    )
    legacy_links["legacy_last_event"] = legacy_links["legacy_account_id"].map(
        ev_bounds["last_event"]
    )
    legacy_links["new_first_event"] = legacy_links["account_id"].map(ev_bounds["first_event"])

    # 检测多跳链或一对多/多对一
    legacy_id_set = set(legacy_links["legacy_account_id"])
    new_id_set = set(legacy_links["account_id"])
    multi_hop_ids = sorted(legacy_id_set & new_id_set)
    duplicate_legacy_targets = int(legacy_links["legacy_account_id"].duplicated().sum())

    # 2) TRANSFER_OUT / TRANSFER_IN 核查
    tr_out = events[events["event_type"] == "TRANSFER_OUT"].copy()
    tr_in = events[events["event_type"] == "TRANSFER_IN"].copy()

    tr_out["abs_notional"] = tr_out["notional_change"].abs()
    tr_in["abs_notional"] = tr_in["notional_change"].abs()

    # 检查是否共享 trade_id，或按 (event_date, abs_notional, currency) 匹配
    shared_transfer_trade_ids = set(tr_out["trade_id"]) & set(tr_in["trade_id"])

    # 合并 account 的 manager_id / legacy_account_id 看转出转入关系
    tr_out_m = tr_out.merge(
        accounts[["account_id", "manager_id", "legacy_account_id"]], on="account_id", how="left"
    )
    tr_in_m = tr_in.merge(
        accounts[["account_id", "manager_id", "legacy_account_id"]], on="account_id", how="left"
    )
    transfer_pairs = tr_out_m.merge(
        tr_in_m,
        on=["event_date", "currency", "abs_notional"],
        how="outer",
        suffixes=("_out", "_in"),
    )
    transfer_pairs["is_legacy_pair"] = (
        transfer_pairs["legacy_account_id_in"] == transfer_pairs["account_id_out"]
    )
    transfer_pairs["is_same_manager"] = (
        transfer_pairs["manager_id_out"] == transfer_pairs["manager_id_in"]
    )

    # 3) manager_id 聚合结构核查
    mgr_summary = (
        accounts.groupby("manager_id")
        .agg(
            account_count=("account_id", "count"),
            legacy_links_count=("legacy_account_id", lambda s: int(s.notna().sum())),
            distinct_client_types=("client_type", "nunique"),
            distinct_regions=("region", "nunique"),
            distinct_ratings=("client_rating_current", "nunique"),
            distinct_permissions=("business_permission_status", "nunique"),
            total_aum_yi=("aum_current_yi", "sum"),
        )
        .reset_index()
    )

    summary: dict[str, Any] = {
        "total_accounts": len(accounts),
        "unique_managers": int(accounts["manager_id"].nunique()),
        "managers_with_multiple_accounts": int((mgr_summary["account_count"] > 1).sum()),
        "accounts_under_multi_account_managers": int(
            mgr_summary.loc[mgr_summary["account_count"] > 1, "account_count"].sum()
        ),
        "max_accounts_per_manager": int(mgr_summary["account_count"].max()),
        "multi_account_managers_diff_ratings": int(
            ((mgr_summary["account_count"] > 1) & (mgr_summary["distinct_ratings"] > 1)).sum()
        ),
        "multi_account_managers_diff_permissions": int(
            ((mgr_summary["account_count"] > 1) & (mgr_summary["distinct_permissions"] > 1)).sum()
        ),
        "multi_account_managers_diff_client_types": int(
            ((mgr_summary["account_count"] > 1) & (mgr_summary["distinct_client_types"] > 1)).sum()
        ),
        "legacy_account_links_count": len(legacy_links),
        "legacy_exists_in_accounts": int(legacy_links["legacy_exists_in_accounts"].sum()),
        "legacy_same_manager": int(legacy_links["same_manager"].sum()),
        "legacy_multi_hop_ids": multi_hop_ids,
        "legacy_duplicate_targets": duplicate_legacy_targets,
        "transfer_out_count": len(tr_out),
        "transfer_in_count": len(tr_in),
        "trades_status_transferred_count": int((trades["trade_status"] == "TRANSFERRED").sum()),
        "transfer_shared_trade_ids": len(shared_transfer_trade_ids),
        "transfer_out_unique_accounts": int(tr_out["account_id"].nunique()),
        "transfer_in_unique_accounts": int(tr_in["account_id"].nunique()),
        "transfer_pairs_matched_rows": int(
            (transfer_pairs["event_id_out"].notna() & transfer_pairs["event_id_in"].notna()).sum()
        ),
        "transfer_pairs_legacy_matched": int(transfer_pairs["is_legacy_pair"].fillna(False).sum()),
        "transfer_pairs_same_manager": int(transfer_pairs["is_same_manager"].fillna(False).sum()),
        "transfer_unmatched_out": int(transfer_pairs["event_id_in"].isna().sum()),
        "transfer_unmatched_in": int(transfer_pairs["event_id_out"].isna().sum()),
    }

    return legacy_links, mgr_summary, summary


def audit_source_systems(raw: RawDataset) -> dict[str, Any]:
    """第 4 块：双簿记系统 SYS_A vs SYS_B 差异与重复排查。"""
    trades = raw.trades.copy()
    events = raw.lifecycle_events.copy()
    trades["booking_lag_days"] = (trades["booking_date"] - trades["trade_date"]).dt.days

    sys_trade_stats: dict[str, Any] = {}
    for sys_name, grp in trades.groupby("source_system"):
        sys_trade_stats[str(sys_name)] = {
            "trade_count": len(grp),
            "unique_accounts": int(grp["account_id"].nunique()),
            "min_trade_date": grp["trade_date"].min().strftime("%Y-%m-%d"),
            "max_trade_date": grp["trade_date"].max().strftime("%Y-%m-%d"),
            "products": grp["product_type"].value_counts().to_dict(),
            "currencies": grp["currency"].value_counts().to_dict(),
            "statuses": grp["trade_status"].value_counts().to_dict(),
            "booking_lag_days_quantiles": {
                "min": int(grp["booking_lag_days"].min()),
                "p50": float(grp["booking_lag_days"].median()),
                "p90": float(grp["booking_lag_days"].quantile(0.90)),
                "p99": float(grp["booking_lag_days"].quantile(0.99)),
                "max": int(grp["booking_lag_days"].max()),
                "gt_0_pct": round(float((grp["booking_lag_days"] > 0).mean() * 100), 2),
            },
        }

    sys_event_stats: dict[str, Any] = {}
    for sys_name, grp in events.groupby("source_system"):
        sys_event_stats[str(sys_name)] = {
            "event_count": len(grp),
            "min_event_date": grp["event_date"].min().strftime("%Y-%m-%d"),
            "max_event_date": grp["event_date"].max().strftime("%Y-%m-%d"),
            "event_types": grp["event_type"].value_counts().to_dict(),
        }

    # 账户重合与疑似跨系统重复交易核查
    acc_a = set(trades.loc[trades["source_system"] == "SYS_A", "account_id"])
    acc_b = set(trades.loc[trades["source_system"] == "SYS_B", "account_id"])

    dedup_cols = [
        "account_id",
        "trade_date",
        "product_type",
        "underlying",
        "notional",
        "currency",
        "tenor_months",
    ]
    dup_groups = trades.groupby(dedup_cols, dropna=False)["source_system"].nunique()
    cross_sys_exact_matches = int((dup_groups > 1).sum())
    within_sys_exact_matches = int(
        trades.duplicated(subset=dedup_cols + ["source_system"], keep=False).sum()
    )

    # 检查是否存在同 trade_id 跨系统
    trade_multi_sys = int((events.groupby("trade_id")["source_system"].nunique() > 1).sum())

    # 核查 trades.notional 与 NEW 事件 notional_change 的金额单位一致性（10,000 倍万元/元错配）
    new_ev = events[events["event_type"] == "NEW"][["trade_id", "notional_change"]]
    tr_new = trades.merge(new_ev, on="trade_id", how="inner")
    unit_mismatch = tr_new[(tr_new["notional"] - tr_new["notional_change"]).abs() > 1e-2].copy()
    unit_mismatch_ratios: dict[str, int] = {}
    if len(unit_mismatch) > 0:
        unit_mismatch["ratio"] = (
            unit_mismatch["notional_change"] / unit_mismatch["notional"]
        ).round(2)
        unit_mismatch_ratios = unit_mismatch["ratio"].value_counts().to_dict()

    # 核查各系统连续 >=3 个交易日零新单缺口
    cal = raw.trading_calendar
    cal_win = cal[
        (cal["date"] >= pd.Timestamp(OBSERVATION_START))
        & (cal["date"] <= pd.Timestamp(DATA_AS_OF_DATE))
        & (cal["is_trading_day"] == 1)
    ]["date"]
    zero_trade_runs: dict[str, list[dict[str, Any]]] = {}
    for sys_name in sorted(trades["source_system"].dropna().unique()):
        s_days = (
            trades[trades["source_system"] == sys_name]
            .groupby("trade_date")
            .size()
            .reindex(cal_win, fill_value=0)
        )
        zero_mask = s_days == 0
        runs = (zero_mask != zero_mask.shift()).cumsum()
        recs: list[dict[str, Any]] = []
        for _, grp in s_days[zero_mask].groupby(runs[zero_mask]):
            if len(grp) >= 3:
                recs.append(
                    {
                        "trading_days": len(grp),
                        "start_date": grp.index.min().strftime("%Y-%m-%d"),
                        "end_date": grp.index.max().strftime("%Y-%m-%d"),
                    }
                )
        zero_trade_runs[str(sys_name)] = recs

    return {
        "trades_by_system": sys_trade_stats,
        "events_by_system": sys_event_stats,
        "account_overlap": {
            "sys_a_only": len(acc_a - acc_b),
            "sys_b_only": len(acc_b - acc_a),
            "both_systems": len(acc_a & acc_b),
        },
        "cross_system_near_duplicate_trade_groups": cross_sys_exact_matches,
        "within_system_identical_spec_trade_rows": within_sys_exact_matches,
        "events_trade_id_multi_system": trade_multi_sys,
        "notional_unit_mismatch_vs_new_event": {
            "count": len(unit_mismatch),
            "ratios": unit_mismatch_ratios,
            "by_system_currency": (
                {
                    f"{k[0]}_{k[1]}": int(v)
                    for k, v in unit_mismatch.groupby(["source_system", "currency"]).size().items()
                }
                if len(unit_mismatch) > 0
                else {}
            ),
            "min_trade_date": (
                unit_mismatch["trade_date"].min().strftime("%Y-%m-%d")
                if len(unit_mismatch) > 0
                else None
            ),
            "max_trade_date": (
                unit_mismatch["trade_date"].max().strftime("%Y-%m-%d")
                if len(unit_mismatch) > 0
                else None
            ),
        },
        "zero_trade_consecutive_runs_ge_3_days": zero_trade_runs,
    }


def audit_events_and_notional(
    raw: RawDataset,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """第 5 块：构建事件语义字典 + 逐笔存续名义本金账实钩稽。"""
    trades = raw.trades.copy()
    events = raw.lifecycle_events.copy()
    opening = raw.opening_positions.copy()
    obs_start = pd.Timestamp(OBSERVATION_START)
    as_of = pd.Timestamp(DATA_AS_OF_DATE)

    # 1) 实证事件语义字典
    ev_tr = events.merge(
        trades[["trade_id", "trade_status", "notional", "trade_date", "scheduled_maturity_date"]],
        on="trade_id",
        how="left",
    )
    sem_rows: list[dict[str, Any]] = []
    for etype, grp in ev_tr.groupby("event_type"):
        nc = grp["notional_change"]
        na = grp["notional_after"]
        sem_rows.append(
            {
                "event_type": str(etype),
                "count": len(grp),
                "unique_trades": int(grp["trade_id"].nunique()),
                "nc_null": int(nc.isna().sum()),
                "nc_pos": int((nc > 0).sum()),
                "nc_zero": int((nc == 0).sum()),
                "nc_neg": int((nc < 0).sum()),
                "nc_min": float(nc.min()) if nc.notna().any() else np.nan,
                "nc_max": float(nc.max()) if nc.notna().any() else np.nan,
                "na_null": int(na.isna().sum()),
                "na_zero": int((na == 0).sum()),
                "na_pos": int((na > 0).sum()),
                "na_neg": int((na < 0).sum()),
                "top_trade_statuses": json.dumps(
                    grp["trade_status"].value_counts().head(4).to_dict(), ensure_ascii=False
                ),
            }
        )
    event_semantics = pd.DataFrame(sem_rows).sort_values("count", ascending=False).reset_index(drop=True)

    # 2) 逐笔合约账实钩稽（自 2022-01-04 期初存续出发，遍历 >= 2022-01-04 事件）
    opening_map = opening.set_index("trade_id")["outstanding_notional_20220104"].to_dict()

    # 筛选窗口内事件（>= 2022-01-04），并单独核查 < 2022-01-04 事件
    ev_win = events[events["event_date"] >= obs_start].copy()
    ev_win["event_order"] = ev_win["event_type"].map(EVENT_ORDER_MAP).fillna(99)
    ev_win = ev_win.sort_values(["trade_id", "event_date", "event_order", "event_id"]).reset_index(
        drop=True
    )

    # 逐笔累计核算
    running_mismatch_rows: list[dict[str, Any]] = []
    final_balance: dict[str, float] = dict(opening_map)
    event_counts_per_trade: dict[str, int] = {}
    last_event_type_map: dict[str, str] = {}
    last_event_date_map: dict[str, pd.Timestamp] = {}

    for tid, grp in ev_win.groupby("trade_id", sort=False):
        bal = float(opening_map.get(tid, 0.0))
        event_counts_per_trade[tid] = len(grp)
        for row in grp.itertuples(index=False):
            nc = 0.0 if pd.isna(row.notional_change) else float(row.notional_change)
            if row.event_type != "KNOCK_IN":
                bal += nc
            if pd.notna(row.notional_after):
                expected_after = float(row.notional_after)
                if abs(bal - expected_after) > 1e-2:
                    running_mismatch_rows.append(
                        {
                            "issue_type": "running_vs_notional_after",
                            "trade_id": tid,
                            "account_id": row.account_id,
                            "event_id": row.event_id,
                            "event_date": row.event_date.strftime("%Y-%m-%d"),
                            "event_type": row.event_type,
                            "computed_balance": round(bal, 2),
                            "reported_notional_after": round(expected_after, 2),
                            "diff": round(bal - expected_after, 2),
                            "trade_status": "",
                        }
                    )
            last_event_type_map[tid] = str(row.event_type)
            last_event_date_map[tid] = row.event_date
        final_balance[tid] = bal

    # 核查每一笔 trades 记录的终态与还原余额是否一致
    reconcile_df = trades[
        [
            "trade_id",
            "account_id",
            "source_system",
            "product_type",
            "trade_date",
            "start_date",
            "scheduled_maturity_date",
            "notional",
            "currency",
            "trade_status",
        ]
    ].copy()
    reconcile_df["in_opening"] = reconcile_df["trade_id"].isin(opening_map)
    reconcile_df["opening_notional"] = reconcile_df["trade_id"].map(opening_map).fillna(0.0)
    reconcile_df["window_event_count"] = (
        reconcile_df["trade_id"].map(event_counts_per_trade).fillna(0).astype(int)
    )
    reconcile_df["reconstructed_end_notional"] = (
        reconcile_df["trade_id"].map(final_balance).fillna(0.0)
    )
    reconcile_df["last_event_type"] = reconcile_df["trade_id"].map(last_event_type_map).fillna("")
    reconcile_df["last_event_date"] = reconcile_df["trade_id"].map(last_event_date_map)

    # 分类检查异常情况
    pre_2022_trades = reconcile_df["trade_date"] < obs_start
    in_win_trades = reconcile_df["trade_date"] >= obs_start
    new_event_tids = set(events.loc[events["event_type"] == "NEW", "trade_id"])
    tr_in_event_tids = set(events.loc[events["event_type"] == "TRANSFER_IN", "trade_id"])

    reconcile_df["has_new_event"] = reconcile_df["trade_id"].isin(new_event_tids)
    reconcile_df["has_transfer_in_event"] = reconcile_df["trade_id"].isin(tr_in_event_tids)

    live_zero = reconcile_df[
        (reconcile_df["trade_status"] == "LIVE")
        & (reconcile_df["reconstructed_end_notional"].abs() <= 1e-2)
    ]
    non_live_nonzero = reconcile_df[
        (reconcile_df["trade_status"] != "LIVE")
        & (reconcile_df["reconstructed_end_notional"].abs() > 1e-2)
    ]
    negative_end = reconcile_df[reconcile_df["reconstructed_end_notional"] < -1e-2]
    live_past_maturity = reconcile_df[
        (reconcile_df["trade_status"] == "LIVE")
        & (reconcile_df["scheduled_maturity_date"] < as_of)
    ]
    in_win_no_new_or_tr_in = reconcile_df[
        in_win_trades & (~reconcile_df["has_new_event"]) & (~reconcile_df["has_transfer_in_event"])
    ]
    pre_2022_not_opening_but_win_events = reconcile_df[
        pre_2022_trades & (~reconcile_df["in_opening"]) & (reconcile_df["window_event_count"] > 0)
    ]
    pre_2022_not_opening_no_win_events = reconcile_df[
        pre_2022_trades & (~reconcile_df["in_opening"]) & (reconcile_df["window_event_count"] == 0)
    ]

    # 汇总所有终态差异记录
    issue_frames: list[pd.DataFrame] = []
    if running_mismatch_rows:
        issue_frames.append(pd.DataFrame(running_mismatch_rows))

    for label, sub in [
        ("live_but_zero_end_notional", live_zero),
        ("non_live_but_nonzero_end_notional", non_live_nonzero),
        ("negative_end_notional", negative_end),
        ("live_past_scheduled_maturity", live_past_maturity),
        ("in_window_trade_without_new_or_transfer_in", in_win_no_new_or_tr_in),
        ("pre_2022_not_in_opening_with_window_events", pre_2022_not_opening_but_win_events),
    ]:
        if len(sub) > 0:
            tmp = pd.DataFrame(
                {
                    "issue_type": label,
                    "trade_id": sub["trade_id"],
                    "account_id": sub["account_id"],
                    "event_id": "",
                    "event_date": sub["last_event_date"].dt.strftime("%Y-%m-%d").fillna(""),
                    "event_type": sub["last_event_type"],
                    "computed_balance": sub["reconstructed_end_notional"].round(2),
                    "reported_notional_after": np.nan,
                    "diff": np.nan,
                    "trade_status": sub["trade_status"],
                }
            )
            issue_frames.append(tmp)

    issues_df = (
        pd.concat(issue_frames, ignore_index=True)
        if issue_frames
        else pd.DataFrame(
            columns=[
                "issue_type",
                "trade_id",
                "account_id",
                "event_id",
                "event_date",
                "event_type",
                "computed_balance",
                "reported_notional_after",
                "diff",
                "trade_status",
            ]
        )
    )

    # 检查同日多事件笔数
    same_day_multi = events.groupby(["trade_id", "event_date"]).size()
    same_day_multi_patterns = (
        events.groupby(["trade_id", "event_date"])["event_type"]
        .apply(lambda s: " + ".join(sorted(s.astype(str))))
        .loc[lambda s: s.str.contains(r"\+")]
        .value_counts()
        .head(15)
        .to_dict()
    )

    summary: dict[str, Any] = {
        "total_trades": len(reconcile_df),
        "opening_positions_count": len(opening),
        "pre_2022_trades_total": int(pre_2022_trades.sum()),
        "pre_2022_in_opening": int((pre_2022_trades & reconcile_df["in_opening"]).sum()),
        "pre_2022_not_opening_with_window_events": len(pre_2022_not_opening_but_win_events),
        "pre_2022_not_opening_no_window_events": len(pre_2022_not_opening_no_win_events),
        "in_window_trades_total": int(in_win_trades.sum()),
        "in_window_trades_with_new_event": int((in_win_trades & reconcile_df["has_new_event"]).sum()),
        "in_window_trades_with_transfer_in_only": int(
            (in_win_trades & (~reconcile_df["has_new_event"]) & reconcile_df["has_transfer_in_event"]).sum()
        ),
        "in_window_trades_without_new_or_transfer_in": len(in_win_no_new_or_tr_in),
        "running_vs_notional_after_mismatches": len(running_mismatch_rows),
        "live_trades_total": int((reconcile_df["trade_status"] == "LIVE").sum()),
        "live_but_zero_end_notional": len(live_zero),
        "non_live_but_nonzero_end_notional": len(non_live_nonzero),
        "negative_end_notional": len(negative_end),
        "live_past_scheduled_maturity": len(live_past_maturity),
        "same_day_multi_event_trade_days": int((same_day_multi > 1).sum()),
        "same_day_multi_event_top_patterns": same_day_multi_patterns,
        "end_status_reconciliation_exact_match_pct": round(
            (
                1.0
                - (len(live_zero) + len(non_live_nonzero)) / max(len(reconcile_df), 1)
            )
            * 100,
            4,
        ),
    }

    return event_semantics, issues_df, summary


def audit_auxiliary_tables(raw: RawDataset) -> dict[str, Any]:
    """第 6 块：辅助表交叉一致性（评级、AUM、业务权限快照）与前视偏差排查。"""
    accounts = raw.accounts.copy()
    quarterly = raw.account_profile_quarterly.copy()
    ratings = raw.client_rating_changes.copy()
    trades = raw.trades.copy()
    events = raw.lifecycle_events.copy()
    as_of = pd.Timestamp(DATA_AS_OF_DATE)

    # 1) 提取日 2026-09-30 季末画像 vs accounts.csv 当前快照
    q_latest = quarterly[quarterly["as_of_date"] == as_of].copy()
    acc_q = accounts.merge(q_latest, on="account_id", how="left", suffixes=("_acc", "_q"))
    rating_match_acc_q = int(
        (acc_q["client_rating_current"] == acc_q["client_rating"]).sum()
    )
    aum_diff = (acc_q["aum_current_yi"] - acc_q["aum_yi"]).abs()
    aum_match_acc_q = int((aum_diff <= 1e-6).sum())

    # 2) client_rating_changes.csv 最新评级 vs accounts.csv 当前评级
    ratings_sorted = ratings.sort_values(["account_id", "effective_date"]).copy()
    latest_rc = ratings_sorted.groupby("account_id", as_index=False).tail(1)
    acc_rc = accounts.merge(latest_rc, on="account_id", how="left")
    rating_match_acc_rc = int((acc_rc["client_rating_current"] == acc_rc["new_rating"]).sum())
    accounts_without_rc = int(acc_rc["new_rating"].isna().sum())

    # 检查评级变动链条连续性（下一条 old_rating == 上一条 new_rating）
    ratings_sorted["prev_new_rating"] = ratings_sorted.groupby("account_id")["new_rating"].shift(1)
    rc_chain_breaks = ratings_sorted[
        ratings_sorted["prev_new_rating"].notna()
        & (ratings_sorted["old_rating"] != ratings_sorted["prev_new_rating"])
    ]
    # 核对同账户同日多条评级调整
    rc_same_day_multi = int(
        ratings.duplicated(subset=["account_id", "effective_date"], keep=False).sum()
    )

    # 3) 季末评级与 client_rating_changes 回放结果核对
    # 对每条季末记录，取 effective_date <= as_of_date 的最新 new_rating
    q_dates = sorted(quarterly["as_of_date"].unique())
    q_check_matches = 0
    q_check_mismatches = 0
    q_check_no_rc = 0
    for qd in q_dates:
        q_sub = quarterly[quarterly["as_of_date"] == qd][["account_id", "client_rating"]]
        rc_sub = (
            ratings_sorted[ratings_sorted["effective_date"] <= qd]
            .groupby("account_id", as_index=False)
            .tail(1)[["account_id", "new_rating"]]
        )
        m = q_sub.merge(rc_sub, on="account_id", how="left")
        q_check_no_rc += int(m["new_rating"].isna().sum())
        valid = m[m["new_rating"].notna()]
        q_check_matches += int((valid["client_rating"] == valid["new_rating"]).sum())
        q_check_mismatches += int((valid["client_rating"] != valid["new_rating"]).sum())

    # 4) 业务权限关停账户行为特征（核查前视偏差）
    closed_accs = accounts[accounts["business_permission_status"] == "关停"]["account_id"]
    closed_trades = trades[trades["account_id"].isin(closed_accs)]
    closed_events = events[events["account_id"].isin(closed_accs)]
    closed_live_trades = closed_trades[closed_trades["trade_status"] == "LIVE"]

    # 季末画像覆盖统计
    q_counts_by_date = (
        quarterly.groupby("as_of_date")["account_id"]
        .nunique()
        .rename(index=lambda d: d.strftime("%Y-%m-%d"))
        .to_dict()
    )

    # 额外账户差异检查（辅助表 vs accounts.csv）
    acc_ids = set(accounts["account_id"])
    q_ids = set(quarterly["account_id"])
    rc_ids = set(ratings["account_id"])
    extra_q_not_in_acc = sorted(q_ids - acc_ids)
    extra_rc_not_in_acc = sorted(rc_ids - acc_ids)
    acc_not_in_q = sorted(acc_ids - q_ids)

    return {
        "quarterly_dates_count": len(q_dates),
        "quarterly_accounts_by_date": q_counts_by_date,
        "quarterly_unique_accounts": len(q_ids),
        "rating_changes_unique_accounts": len(rc_ids),
        "extra_accounts_in_quarterly_not_in_accounts": len(extra_q_not_in_acc),
        "extra_accounts_in_rc_not_in_accounts": len(extra_rc_not_in_acc),
        "accounts_missing_from_quarterly": acc_not_in_q,
        "extra_accounts_trades_count": int(trades["account_id"].isin(extra_rc_not_in_acc).sum()),
        "extra_accounts_events_count": int(events["account_id"].isin(extra_rc_not_in_acc).sum()),
        "quarterly_aum_lt_0": int((quarterly["aum_yi"] < 0).sum()),
        "quarterly_aum_eq_0": int((quarterly["aum_yi"] == 0).sum()),
        "acc_vs_q_asof_present": int(acc_q["client_rating"].notna().sum()),
        "acc_vs_q_asof_rating_match": rating_match_acc_q,
        "acc_vs_q_asof_rating_mismatch": int(
            (acc_q["client_rating"].notna() & (acc_q["client_rating_current"] != acc_q["client_rating"])).sum()
        ),
        "acc_vs_q_asof_aum_match": aum_match_acc_q,
        "acc_vs_q_asof_aum_mismatch": int(
            (acc_q["aum_yi"].notna() & (aum_diff > 1e-6)).sum()
        ),
        "acc_vs_rc_rating_match": rating_match_acc_rc,
        "acc_vs_rc_rating_mismatch": int(
            (acc_rc["new_rating"].notna() & (acc_rc["client_rating_current"] != acc_rc["new_rating"])).sum()
        ),
        "accounts_without_rating_changes": accounts_without_rc,
        "rating_change_reason_counts": ratings["change_reason"].value_counts(dropna=False).to_dict(),
        "rating_chain_breaks": len(rc_chain_breaks),
        "rating_same_day_multiple_rows": rc_same_day_multi,
        "quarterly_vs_rc_replay_matches": q_check_matches,
        "quarterly_vs_rc_replay_mismatches": q_check_mismatches,
        "quarterly_vs_rc_replay_no_rc": q_check_no_rc,
        "closed_permission_accounts_count": len(closed_accs),
        "closed_permission_with_trades": int(closed_trades["account_id"].nunique()),
        "closed_permission_with_live_trades": int(closed_live_trades["account_id"].nunique()),
        "closed_permission_last_trade_date": (
            closed_trades["trade_date"].max().strftime("%Y-%m-%d")
            if len(closed_trades)
            else None
        ),
        "closed_permission_last_event_date": (
            closed_events["event_date"].max().strftime("%Y-%m-%d")
            if len(closed_events)
            else None
        ),
    }


def audit_business_cadence(raw: RawDataset) -> tuple[pd.DataFrame, dict[str, Any]]:
    """第 7 块：业务节奏、产品结构与状态阈值前置统计。"""
    accounts = raw.accounts
    trades = raw.trades.copy()
    events = raw.lifecycle_events.copy()
    obs_start = pd.Timestamp(OBSERVATION_START)

    # 窗口内有效新开仓（排除 CANCELLED 与窗口前）
    win_valid_trades = trades[
        (trades["trade_date"] >= obs_start) & (trades["trade_status"] != "CANCELLED")
    ].copy()

    # 按账户计算相邻新开仓时间间隔（自然日）
    win_valid_trades_sorted = win_valid_trades.sort_values(["account_id", "trade_date"])
    win_valid_trades_sorted["gap_days"] = (
        win_valid_trades_sorted.groupby("account_id")["trade_date"].diff().dt.days
    )
    gaps = win_valid_trades_sorted["gap_days"].dropna()
    positive_gaps = gaps[gaps > 0]

    # 账户级窗口内交易笔数分布
    tr_cnt = win_valid_trades.groupby("account_id").size().reindex(accounts["account_id"], fill_value=0)

    # 月度有交易账户数趋势
    win_valid_trades["ym"] = win_valid_trades["trade_date"].dt.to_period("M").astype(str)
    monthly_activity = (
        win_valid_trades.groupby("ym")
        .agg(
            active_trading_accounts=("account_id", "nunique"),
            trade_count=("trade_id", "count"),
        )
        .reset_index()
    )

    ev_win = events[events["event_date"] >= obs_start].copy()
    ev_win["ym"] = ev_win["event_date"].dt.to_period("M").astype(str)
    monthly_ev = (
        ev_win.groupby("ym")
        .agg(
            event_accounts=("account_id", "nunique"),
            event_count=("event_id", "count"),
        )
        .reset_index()
    )
    monthly_activity = monthly_activity.merge(monthly_ev, on="ym", how="outer").sort_values("ym")

    def quantiles(s: pd.Series) -> dict[str, float]:
        if len(s) == 0:
            return {}
        return {
            f"p{int(q * 100)}": round(float(s.quantile(q)), 2)
            for q in (0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
        }

    summary: dict[str, Any] = {
        "accounts_total": len(accounts),
        "accounts_with_window_valid_trades": int((tr_cnt > 0).sum()),
        "accounts_zero_window_valid_trades": int((tr_cnt == 0).sum()),
        "accounts_trade_count_quantiles": quantiles(tr_cnt[tr_cnt > 0]),
        "inter_trade_gap_all_days_quantiles": quantiles(gaps),
        "inter_trade_gap_positive_days_quantiles": quantiles(positive_gaps),
        "same_day_repeat_trade_pct": round(float((gaps == 0).mean() * 100), 2) if len(gaps) else 0.0,
        "client_type_counts": accounts["client_type"].value_counts(dropna=False).to_dict(),
        "product_type_counts_window": win_valid_trades["product_type"].value_counts().to_dict(),
        "currency_counts_window": win_valid_trades["currency"].value_counts().to_dict(),
        "tenor_months_counts_window": win_valid_trades["tenor_months"]
        .value_counts()
        .sort_index()
        .to_dict(),
        "trade_status_counts_all": trades["trade_status"].value_counts().to_dict(),
        "monthly_active_trading_accounts_range": {
            "min": int(monthly_activity["active_trading_accounts"].min()),
            "median": float(monthly_activity["active_trading_accounts"].median()),
            "max": int(monthly_activity["active_trading_accounts"].max()),
        },
    }

    return monthly_activity, summary


def run_full_audit(output_dir: Path | None = None) -> dict[str, Any]:
    """执行完整 7 块数据质量审计并写出结构化中间产物。"""
    out_dir = output_dir or (INTERIM_DATA_DIR / "audit")
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_parsed = load_raw_dataset(parse_dates=True)
    raw_unparsed = load_raw_dataset(parse_dates=False)

    table_summary, missing_df, logic_checks = audit_table_health(raw_parsed, raw_unparsed)
    ntd_breakdown, cal_summary = audit_calendar_boundaries(raw_parsed)
    legacy_links, mgr_summary, entity_summary = audit_entity_and_migration(raw_parsed)
    system_summary = audit_source_systems(raw_parsed)
    event_semantics, recon_issues, recon_summary = audit_events_and_notional(raw_parsed)
    aux_summary = audit_auxiliary_tables(raw_parsed)
    monthly_activity, cadence_summary = audit_business_cadence(raw_parsed)

    # 额外导出三份高危异常明细表供核验追溯
    tr_new_m = raw_parsed.trades.merge(
        raw_parsed.lifecycle_events[raw_parsed.lifecycle_events["event_type"] == "NEW"][
            ["trade_id", "notional_change"]
        ],
        on="trade_id",
        how="inner",
    )
    unit_bug_df = tr_new_m[(tr_new_m["notional"] - tr_new_m["notional_change"]).abs() > 1e-2]
    unit_bug_df.to_csv(out_dir / "sys_b_unit_mismatch_trades.csv", index=False)

    dup_cols_no_id = [
        "trade_id",
        "account_id",
        "event_date",
        "event_type",
        "notional_change",
        "notional_after",
        "currency",
        "source_system",
    ]
    dup_events_df = raw_parsed.lifecycle_events[
        raw_parsed.lifecycle_events.duplicated(subset=dup_cols_no_id, keep=False)
    ].sort_values(["trade_id", "event_date", "event_id"])
    dup_events_df.to_csv(out_dir / "duplicate_lifecycle_events.csv", index=False)

    orphan_events_df = raw_parsed.lifecycle_events[
        ~raw_parsed.lifecycle_events["trade_id"].isin(raw_parsed.trades["trade_id"])
    ].sort_values(["event_date", "trade_id"])
    orphan_events_df.to_csv(out_dir / "orphan_lifecycle_events.csv", index=False)

    # 写出可核查的 CSV 审计附表
    table_summary.to_csv(out_dir / "table_health_summary.csv", index=False)
    missing_df.to_csv(out_dir / "column_missing_profile.csv", index=False)
    ntd_breakdown.to_csv(out_dir / "non_trading_day_events.csv", index=False)
    legacy_links.to_csv(out_dir / "legacy_account_links.csv", index=False)
    mgr_summary.to_csv(out_dir / "manager_account_summary.csv", index=False)
    event_semantics.to_csv(out_dir / "event_semantics_dictionary.csv", index=False)
    recon_issues.to_csv(out_dir / "notional_reconciliation_issues.csv", index=False)
    monthly_activity.to_csv(out_dir / "monthly_activity_cadence.csv", index=False)

    report: dict[str, Any] = _to_builtin(
        {
            "table_logic_checks": logic_checks,
            "calendar_boundaries": cal_summary,
            "entity_and_migration": entity_summary,
            "source_systems": system_summary,
            "events_and_notional": recon_summary,
            "auxiliary_tables": aux_summary,
            "business_cadence": cadence_summary,
        }
    )

    with open(out_dir / "audit_summary.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    return report
