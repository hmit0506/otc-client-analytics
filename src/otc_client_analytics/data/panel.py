"""客观月度客户行为与存续面板构建模块（不含状态标签，供状态定义与建模共用）。"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

from otc_client_analytics.config import DATA_AS_OF_DATE, OBSERVATION_START
from otc_client_analytics.data.cleaning import CleanedDataset

EntityLevel = Literal["account", "manager"]
FxMode = Literal["valuation_date", "trade_date"]


def build_monthly_behavior_panel(
    cleaned: CleanedDataset,
    entity_level: EntityLevel = "account",
    fx_mode: FxMode = "valuation_date",
    include_reconstructed_orphans: bool = True,
) -> pd.DataFrame:
    """构建 2022-01 至 2026-09 共 57 个月末截面的客观客户行为与存续面板。

    参数说明：
    - entity_level: "account"（迁户合并后 265 个实体账户）或 "manager"（171 个管理人）
    - fx_mode: "valuation_date"（月末估值日汇率重估，非交易日 ffill）或 "trade_date"（交易日固定汇率）
    - include_reconstructed_orphans: 是否纳入 DQ-03 反推的 39 笔 SYS_A 缺失新单合约
    """
    id_col = "entity_id" if entity_level == "account" else "manager_id"
    obs_start = pd.Timestamp(OBSERVATION_START)
    as_of = pd.Timestamp(DATA_AS_OF_DATE)

    month_ends = pd.date_range(start="2022-01-31", end=as_of, freq="ME")
    ym_labels = [d.strftime("%Y-%m") for d in month_ends]

    # 1) 实体基础信息与最早开户日
    if entity_level == "account":
        entities = cleaned.accounts_clean[
            ["entity_id", "manager_id", "client_type", "region", "strategy_tag", "entity_open_date"]
        ].copy()
        entities = entities.rename(columns={"entity_open_date": "open_date"})
    else:
        entities = (
            cleaned.accounts_clean.groupby("manager_id", as_index=False)
            .agg(
                client_type=("client_type", "first"),
                region=("region", "first"),
                open_date=("entity_open_date", "min"),
                account_count=("entity_id", "count"),
            )
        )

    # 2) 汇率查找表
    fx = cleaned.fx_daily_calendar.set_index("date")[["CNYCNY", "USDCNY", "HKDCNY"]]
    fx_lookup = {
        "CNY": fx["CNYCNY"].to_dict(),
        "USD": fx["USDCNY"].to_dict(),
        "HKD": fx["HKDCNY"].to_dict(),
    }

    def get_fx(dt: pd.Timestamp, ccy: str) -> float:
        return float(fx_lookup[ccy][dt])

    # 3) 过滤交易与事件（排除撤销单；按开关决定是否纳入 DQ-03 反推合约）
    trades = cleaned.trades_clean[~cleaned.trades_clean["is_cancelled"]].copy()
    events = cleaned.lifecycle_events_clean[~cleaned.lifecycle_events_clean["is_cancelled_trade"]].copy()
    opening = cleaned.opening_positions_clean.copy()

    if not include_reconstructed_orphans:
        trades = trades[~trades["is_reconstructed_orphan"]].copy()
        events = events[~events["is_reconstructed_orphan_trade"]].copy()

    # 逐笔合约计算交易日汇率（用于新开仓成交额折算与 trade_date 估值模式）
    trades["trade_fx"] = [
        get_fx(dt, ccy) for dt, ccy in zip(trades["trade_date"], trades["currency"], strict=True)
    ]
    trades["notional_cny_trade_fx"] = trades["notional_corrected"] * trades["trade_fx"]
    trade_fx_map = trades.set_index("trade_id")["trade_fx"].to_dict()
    trade_ccy_map = trades.set_index("trade_id")["currency"].to_dict()
    trade_id_col_map = trades.set_index("trade_id")[id_col].to_dict()

    # 4) 逐月末重构逐笔存续余额（先按原币种精确累加，再折人民币）
    # 期初余额矩阵（2022-01-04 日初）
    op_bal = opening.set_index("trade_id")["outstanding_notional_20220104"].astype(float)

    # 仅保留改变本金的事件（排除 KNOCK_IN）并映射到月份
    notional_ev = events[events["event_type"] != "KNOCK_IN"].copy()
    notional_ev["ym"] = notional_ev["event_date"].dt.to_period("M").astype(str)

    # 透视表：(trade_id × ym) 的当月净本金变动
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
    ev_pivot = ev_pivot.reindex(all_tids, fill_value=0.0)
    op_vec = op_bal.reindex(all_tids, fill_value=0.0)

    # 逐月累计得到各月末原币种存续名义本金
    cum_bal = ev_pivot.cumsum(axis=1).add(op_vec, axis=0)
    # 消除浮点微小残差
    cum_bal = cum_bal.where(cum_bal.abs() > 1e-2, 0.0)

    # 敲入状态追踪（若某笔合约在某月末之前发生过 KNOCK_IN 且月末仍存续，则视为处于敲入存续态）
    ki_ev = events[events["event_type"] == "KNOCK_IN"].copy()
    ki_first_ym = ki_ev.groupby("trade_id")["event_date"].min().dt.to_period("M").astype(str)

    # 按月末折算人民币并汇总至实体层级
    meta_tid = pd.DataFrame({"trade_id": all_tids})
    meta_tid[id_col] = meta_tid["trade_id"].map(trade_id_col_map)
    meta_tid["currency"] = meta_tid["trade_id"].map(trade_ccy_map)
    meta_tid["trade_fx"] = meta_tid["trade_id"].map(trade_fx_map)
    meta_tid["ki_ym"] = meta_tid["trade_id"].map(ki_first_ym)

    pos_records: list[pd.DataFrame] = []
    for me, ym in zip(month_ends, ym_labels, strict=True):
        bal_s = cum_bal[ym].values
        live_mask = bal_s > 1e-2
        if not live_mask.any():
            continue
        sub = meta_tid.loc[live_mask].copy()
        sub["orig_bal"] = bal_s[live_mask]
        if fx_mode == "valuation_date":
            me_fx = {ccy: get_fx(me, ccy) for ccy in ("CNY", "USD", "HKD")}
            sub["fx_rate"] = sub["currency"].map(me_fx)
        else:
            sub["fx_rate"] = sub["trade_fx"]
        sub["bal_cny"] = sub["orig_bal"] * sub["fx_rate"]
        sub["is_ki_live"] = sub["ki_ym"].notna() & (sub["ki_ym"] <= ym)

        agg = (
            sub.groupby(id_col, as_index=False)
            .agg(
                live_contract_count=("trade_id", "count"),
                outstanding_notional_cny=("bal_cny", "sum"),
                ki_live_contract_count=("is_ki_live", "sum"),
            )
        )
        agg["ym"] = ym
        pos_records.append(agg)

    pos_monthly = pd.concat(pos_records, ignore_index=True)

    # 5) 统计各月主动新开仓行为（排除 CANCELLED 与 TRANSFER_IN）
    valid_new = trades[trades["is_valid_new_trade"]].copy()
    valid_new["ym"] = valid_new["trade_date"].dt.to_period("M").astype(str)
    new_monthly = (
        valid_new.groupby([id_col, "ym"], as_index=False)
        .agg(
            new_trade_count_1m=("trade_id", "count"),
            new_trade_notional_cny_1m=("notional_cny_trade_fx", "sum"),
            last_new_trade_date_in_month=("trade_date", "max"),
        )
    )

    # 统计各月非新开仓的生命周期事件（到期/敲出/提前终止/部分平仓/敲入）
    ev_m = events[events["event_date"] >= obs_start].copy()
    ev_m["ym"] = ev_m["event_date"].dt.to_period("M").astype(str)
    ev_counts = (
        ev_m.pivot_table(
            index=[id_col, "ym"],
            columns="event_type",
            values="event_id",
            aggfunc="count",
            fill_value=0,
        )
        .reset_index()
    )
    for col in ("MATURITY", "KNOCK_OUT", "EARLY_TERMINATION", "PARTIAL_UNWIND", "KNOCK_IN"):
        if col not in ev_counts.columns:
            ev_counts[col] = 0
    ev_counts = ev_counts[
        [id_col, "ym", "MATURITY", "KNOCK_OUT", "EARLY_TERMINATION", "PARTIAL_UNWIND", "KNOCK_IN"]
    ].rename(
        columns={
            "MATURITY": "maturity_count_1m",
            "KNOCK_OUT": "knock_out_count_1m",
            "EARLY_TERMINATION": "early_term_count_1m",
            "PARTIAL_UNWIND": "partial_unwind_count_1m",
            "KNOCK_IN": "knock_in_count_1m",
        }
    )

    # 6) 笛卡尔积构建实体 × 57 月面板，仅保留已开户月份（month_end >= open_date）
    cal_df = pd.DataFrame({"month_end": month_ends, "ym": ym_labels, "month_idx": range(len(ym_labels))})
    panel = entities.merge(cal_df, how="cross")
    panel = panel[panel["month_end"] >= panel["open_date"]].copy()

    panel = panel.merge(pos_monthly, on=[id_col, "ym"], how="left")
    panel = panel.merge(new_monthly, on=[id_col, "ym"], how="left")
    panel = panel.merge(ev_counts, on=[id_col, "ym"], how="left")

    fill_zero_cols = [
        "live_contract_count",
        "outstanding_notional_cny",
        "ki_live_contract_count",
        "new_trade_count_1m",
        "new_trade_notional_cny_1m",
        "maturity_count_1m",
        "knock_out_count_1m",
        "early_term_count_1m",
        "partial_unwind_count_1m",
        "knock_in_count_1m",
    ]
    for col in fill_zero_cols:
        panel[col] = panel[col].fillna(0)
    int_cols = [c for c in fill_zero_cols if "notional" not in c]
    for col in int_cols:
        panel[col] = panel[col].astype(int)

    panel = panel.sort_values([id_col, "month_end"]).reset_index(drop=True)

    # 7) 计算历史累计与滚动客观行为特征（严格使用 <= 当月信息，零前视偏差）
    # 含期初前历史交易以判断"是否曾经成交过"及期初距上次开仓月数
    pre_trades = trades[trades["trade_date"] < obs_start].groupby(id_col)["trade_date"].max().to_dict()
    has_opening_set = set(opening[id_col].unique())

    # 按实体计算滚动窗口指标与连续空仓/无交易月数
    grp = panel.groupby(id_col, sort=False)
    panel["has_open_position"] = panel["live_contract_count"] > 0
    panel["has_new_trade_1m"] = panel["new_trade_count_1m"] > 0
    panel["new_trade_count_3m"] = grp["new_trade_count_1m"].transform(
        lambda s: s.rolling(3, min_periods=1).sum()
    ).astype(int)
    panel["new_trade_count_6m"] = grp["new_trade_count_1m"].transform(
        lambda s: s.rolling(6, min_periods=1).sum()
    ).astype(int)
    panel["new_trade_notional_cny_3m"] = grp["new_trade_notional_cny_1m"].transform(
        lambda s: s.rolling(3, min_periods=1).sum()
    )

    # 逐实体计算：ever_traded、months_since_last_new_trade、zero_position_streak_months
    ever_traded_list: list[bool] = []
    months_since_trade_list: list[float] = []
    zero_pos_streak_list: list[int] = []
    in_window_start_flag: list[bool] = []

    for ent_id, g in panel.groupby(id_col, sort=False):
        had_pre = ent_id in pre_trades or ent_id in has_opening_set
        last_trade_dt: pd.Timestamp | None = pre_trades.get(ent_id, None)
        ever = had_pre
        zero_streak = 0
        for row in g.itertuples(index=False):
            if row.has_new_trade_1m:
                ever = True
                last_trade_dt = row.last_new_trade_date_in_month
            if row.has_open_position or row.has_new_trade_1m:
                zero_streak = 0
            else:
                zero_streak += 1

            ever_traded_list.append(ever)
            zero_pos_streak_list.append(zero_streak)
            in_window_start_flag.append(row.ym == "2022-01")
            if last_trade_dt is None or pd.isna(last_trade_dt):
                months_since_trade_list.append(np.nan)
            else:
                diff_days = (row.month_end - last_trade_dt).days
                months_since_trade_list.append(round(max(diff_days, 0) / 30.4375, 2))

    panel["ever_traded"] = ever_traded_list
    panel["months_since_last_new_trade"] = months_since_trade_list
    panel["zero_position_streak_months"] = zero_pos_streak_list
    panel["is_window_start_month"] = in_window_start_flag

    # 8) 挂载历史无泄露的时点评级（仅账户级精确回放 effective_date <= month_end；同日取终值）
    if entity_level == "account":
        rc = (
            cleaned.rating_history_clean[["entity_id", "effective_date", "new_rating"]]
            .drop_duplicates(subset=["entity_id", "effective_date"], keep="last")
            .copy()
        )
        rc["entity_id"] = rc["entity_id"].astype("string")
        rc["effective_date"] = pd.to_datetime(rc["effective_date"]).astype("datetime64[ns]")
        rc = rc.sort_values(["effective_date", "entity_id"])

        panel_sorted = panel.copy()
        panel_sorted["entity_id"] = panel_sorted["entity_id"].astype("string")
        panel_sorted["month_end"] = pd.to_datetime(panel_sorted["month_end"]).astype("datetime64[ns]")
        panel_sorted = panel_sorted.sort_values(["month_end", "entity_id"])

        merged_rc = pd.merge_asof(
            panel_sorted,
            rc,
            left_on="month_end",
            right_on="effective_date",
            by="entity_id",
            direction="backward",
        )
        panel = (
            merged_rc.rename(columns={"new_rating": "rating_as_of_month"})
            .drop(columns=["effective_date"])
            .sort_values([id_col, "month_end"])
            .reset_index(drop=True)
        )

    return panel
