"""原始数据标准化清洗模块（保持 data/raw 只读，生成独立的清洗副本至 data/interim/cleaned）。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from otc_client_analytics.config import DATA_AS_OF_DATE, INTERIM_DATA_DIR, OBSERVATION_START
from otc_client_analytics.data.audit import EVENT_ORDER_MAP
from otc_client_analytics.data.loader import RawDataset, load_raw_dataset

# DQ-03: SYS_A 2025-03-10 至 2025-03-14 缺失新单窗口的月内代表日（用于月度聚合与存续追踪）
DQ03_IMPUTED_TRADE_DATE: str = "2025-03-12"
DQ04_PRE_WINDOW_MATURED_TRADE_ID: str = "T1001854"


@dataclass(frozen=True)
class CleanedDataset:
    """标准化清洗后的独立数据副本集合。"""

    account_entity_map: pd.DataFrame
    accounts_clean: pd.DataFrame
    trades_clean: pd.DataFrame
    lifecycle_events_clean: pd.DataFrame
    opening_positions_clean: pd.DataFrame
    rating_history_clean: pd.DataFrame
    quarterly_profile_clean: pd.DataFrame
    fx_daily_calendar: pd.DataFrame
    manifest: dict[str, Any]


def _build_entity_map(accounts: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """根据 DQ-05 的 5 组 1 对 1 legacy_account_id 映射，构建 270 -> 265 实体表。"""
    acc = accounts.copy()
    legacy_to_new: dict[str, str] = (
        acc.loc[acc["legacy_account_id"].notna(), ["legacy_account_id", "account_id"]]
        .set_index("legacy_account_id")["account_id"]
        .to_dict()
    )

    acc["entity_id"] = acc["account_id"].map(lambda x: legacy_to_new.get(x, x))
    acc["is_legacy_account"] = acc["account_id"].isin(legacy_to_new)

    # 实体级最早开户日（取新旧账户较早者）
    entity_open = acc.groupby("entity_id")["account_open_date"].min()
    acc["entity_open_date"] = acc["entity_id"].map(entity_open)

    entity_map = acc[
        ["account_id", "entity_id", "manager_id", "is_legacy_account", "account_open_date", "entity_open_date"]
    ].sort_values(["entity_id", "is_legacy_account"], ascending=[True, False]).reset_index(drop=True)

    # 实体主表（每个规范 entity_id 一行；快照字段显式标注 _snapshot_20260930 以防前视偏差）
    canonical = acc[~acc["is_legacy_account"]].copy()
    canonical["migration_date"] = np.where(
        canonical["legacy_account_id"].notna(), canonical["account_open_date"], pd.NaT
    )
    canonical["migration_date"] = pd.to_datetime(canonical["migration_date"])

    accounts_clean = (
        canonical[
            [
                "entity_id",
                "manager_id",
                "client_type",
                "region",
                "strategy_tag",
                "entity_open_date",
                "legacy_account_id",
                "migration_date",
                "business_permission_status",
                "aum_current_yi",
                "client_rating_current",
            ]
        ]
        .rename(
            columns={
                "business_permission_status": "permission_status_snapshot_20260930",
                "aum_current_yi": "aum_yi_snapshot_20260930",
                "client_rating_current": "rating_snapshot_20260930",
            }
        )
        .sort_values("entity_id")
        .reset_index(drop=True)
    )
    return entity_map, accounts_clean


def _build_fx_daily_calendar(
    trading_calendar: pd.DataFrame,
    market_daily: pd.DataFrame,
) -> pd.DataFrame:
    """构建自然日汇率表：非交易日按最近前一个交易日（ffill）对齐 USDCNY / HKDCNY。"""
    as_of = pd.Timestamp(DATA_AS_OF_DATE)
    cal = trading_calendar[trading_calendar["date"] <= as_of].sort_values("date").copy()
    mkt = market_daily[["date", "USDCNY", "HKDCNY"]].sort_values("date").copy()
    mkt["fx_source_date"] = mkt["date"]

    fx = cal.merge(mkt, on="date", how="left")
    fx["USDCNY"] = fx["USDCNY"].ffill()
    fx["HKDCNY"] = fx["HKDCNY"].ffill()
    fx["fx_source_date"] = fx["fx_source_date"].ffill()
    fx["CNYCNY"] = 1.0
    return fx.reset_index(drop=True)


def clean_raw_dataset(
    raw: RawDataset | None = None,
    output_dir: Path | None = None,
) -> CleanedDataset:
    """执行全部已确认的数据清洗规则，校验 100% 钩稽，并写出独立清洗副本。"""
    if raw is None:
        raw = load_raw_dataset(parse_dates=True)

    manifest: dict[str, Any] = {
        "source_as_of_date": DATA_AS_OF_DATE,
        "observation_start": OBSERVATION_START,
        "rules_applied": {},
    }

    # 1) DQ-05: 构建 270 -> 265 迁户合并映射
    entity_map, accounts_clean = _build_entity_map(raw.accounts)
    acc_to_entity = entity_map.set_index("account_id")["entity_id"].to_dict()
    acc_to_mgr = entity_map.set_index("account_id")["manager_id"].to_dict()
    manifest["rules_applied"]["DQ-05_legacy_merges"] = {
        "raw_accounts": len(raw.accounts),
        "merged_entities": len(accounts_clean),
        "legacy_links": int(entity_map["is_legacy_account"].sum()),
    }

    # 2) DQ-09: 自然日汇率日历（ffill 对齐非交易日）
    fx_cal = _build_fx_daily_calendar(raw.trading_calendar, raw.market_daily)

    # 3) DQ-02: 生命周期事件精确去重（除 event_id 外全部 8 列一致）
    dup_cols = [
        "trade_id",
        "account_id",
        "event_date",
        "event_type",
        "notional_change",
        "notional_after",
        "currency",
        "source_system",
    ]
    ev_sorted_raw = raw.lifecycle_events.sort_values(["event_date", "trade_id", "event_id"]).copy()
    ev_dedup = ev_sorted_raw.drop_duplicates(subset=dup_cols, keep="first").copy()
    removed_dup_events = len(raw.lifecycle_events) - len(ev_dedup)
    manifest["rules_applied"]["DQ-02_duplicate_events_removed"] = removed_dup_events

    # 4) DQ-01: 校正 trades.csv 中 SYS_B 2023-03-02..2023-08-31 人民币交易万元单位错配
    trades = raw.trades.copy()
    new_ev_map = (
        ev_dedup[ev_dedup["event_type"] == "NEW"]
        .set_index("trade_id")["notional_change"]
        .to_dict()
    )
    trades["notional_raw"] = trades["notional"].astype(float)
    new_ref = trades["trade_id"].map(new_ev_map)
    unit_bug_mask = (
        new_ref.notna()
        & ((new_ref / trades["notional_raw"] - 10000.0).abs() < 1e-4)
    )
    trades["notional_unit_corrected"] = unit_bug_mask
    trades["notional_corrected"] = np.where(
        unit_bug_mask, trades["notional_raw"] * 10000.0, trades["notional_raw"]
    )
    trades["is_reconstructed_orphan"] = False
    trades["is_cancelled"] = trades["trade_status"] == "CANCELLED"
    transfer_in_tids = set(ev_dedup.loc[ev_dedup["event_type"] == "TRANSFER_IN", "trade_id"])
    trades["is_transfer_in"] = trades["trade_id"].isin(transfer_in_tids)
    trades["is_valid_new_trade"] = (
        (trades["trade_date"] >= pd.Timestamp(OBSERVATION_START))
        & (~trades["is_cancelled"])
        & (~trades["is_transfer_in"])
    )
    trades["entity_id"] = trades["account_id"].map(acc_to_entity)
    trades["manager_id"] = trades["account_id"].map(acc_to_mgr)

    manifest["rules_applied"]["DQ-01_sys_b_unit_corrections"] = int(unit_bug_mask.sum())
    manifest["rules_applied"]["DQ-07_cancelled_trades_flagged"] = int(trades["is_cancelled"].sum())

    # 5) DQ-03: 识别 39 笔 SYS_A 缺失新单的孤立事件并反推初始名义本金（保留显式标记供敏感性开关）
    known_tids = set(raw.trades["trade_id"])
    orphan_mask = ~ev_dedup["trade_id"].isin(known_tids)
    orphan_ev = ev_dedup[orphan_mask].sort_values(["trade_id", "event_date", "event_id"]).copy()

    reconstructed_trade_rows: list[dict[str, Any]] = []
    reconstructed_new_events: list[dict[str, Any]] = []
    imputed_dt = pd.Timestamp(DQ03_IMPUTED_TRADE_DATE)

    for tid, grp in orphan_ev.groupby("trade_id", sort=True):
        first = grp.iloc[0]
        last = grp.iloc[-1]
        init_notional = float(first["notional_after"]) - float(first["notional_change"])
        sum_neg = float((-grp["notional_change"]).sum())
        assert abs(init_notional - sum_neg) < 1e-2, f"孤立交易 {tid} 初始本金反推不一致"
        assert abs(float(last["notional_after"])) < 1e-2, f"孤立交易 {tid} 期末余额未归零"

        status_map = {
            "MATURITY": "MATURED",
            "KNOCK_OUT": "KNOCKED_OUT",
            "EARLY_TERMINATION": "TERMINATED",
        }
        inferred_status = status_map.get(str(last["event_type"]), "MATURED")
        acc_id = str(first["account_id"])
        ent_id = acc_to_entity[acc_id]
        mgr_id = acc_to_mgr[acc_id]

        reconstructed_trade_rows.append(
            {
                "trade_id": tid,
                "account_id": acc_id,
                "trade_date": imputed_dt,
                "booking_date": imputed_dt,
                "source_system": str(first["source_system"]),
                "product_type": pd.NA,
                "structure_detail": pd.NA,
                "underlying": pd.NA,
                "notional": init_notional,
                "currency": str(first["currency"]),
                "tenor_months": pd.NA,
                "start_date": imputed_dt,
                "scheduled_maturity_date": pd.NaT,
                "ko_barrier_pct": np.nan,
                "ki_barrier_pct": np.nan,
                "coupon_rate_pct": np.nan,
                "trade_status": inferred_status,
                "notional_raw": np.nan,
                "notional_unit_corrected": False,
                "notional_corrected": init_notional,
                "is_reconstructed_orphan": True,
                "is_cancelled": False,
                "is_transfer_in": False,
                "is_valid_new_trade": True,
                "entity_id": ent_id,
                "manager_id": mgr_id,
            }
        )
        reconstructed_new_events.append(
            {
                "event_id": f"SYN_NEW_{tid}",
                "trade_id": tid,
                "account_id": acc_id,
                "event_date": imputed_dt,
                "event_type": "NEW",
                "notional_change": init_notional,
                "notional_after": init_notional,
                "currency": str(first["currency"]),
                "source_system": str(first["source_system"]),
            }
        )

    reconstructed_trades_df = pd.DataFrame(reconstructed_trade_rows)
    trades_clean = pd.concat([trades, reconstructed_trades_df], ignore_index=True)

    # 6) DQ-04: 期初存续表剔除 2022-01-02 已到期的 T1001854，并同步标记事件表中的对应事件
    opening_clean = raw.opening_positions.copy()
    dq04_open_mask = opening_clean["trade_id"] == DQ04_PRE_WINDOW_MATURED_TRADE_ID
    assert int(dq04_open_mask.sum()) == 1, "未找到预期 DQ-04 期初边界合约 T1001854"
    opening_clean = opening_clean[~dq04_open_mask].copy()
    opening_clean["entity_id"] = opening_clean["account_id"].map(acc_to_entity)
    opening_clean["manager_id"] = opening_clean["account_id"].map(acc_to_mgr)
    opening_clean = opening_clean.reset_index(drop=True)

    dq04_ev_mask = (ev_dedup["trade_id"] == DQ04_PRE_WINDOW_MATURED_TRADE_ID) & (
        ev_dedup["event_date"] < pd.Timestamp(OBSERVATION_START)
    )
    assert int(dq04_ev_mask.sum()) == 1, "未找到预期 DQ-04 窗口前到期事件"
    ev_clean_base = ev_dedup[~dq04_ev_mask].copy()

    reconstructed_ev_df = pd.DataFrame(reconstructed_new_events)
    ev_clean = pd.concat([ev_clean_base, reconstructed_ev_df], ignore_index=True)

    orphan_tids = set(orphan_ev["trade_id"])
    cancelled_tids = set(trades.loc[trades["is_cancelled"], "trade_id"])
    ev_clean["is_reconstructed_orphan_trade"] = ev_clean["trade_id"].isin(orphan_tids)
    ev_clean["is_synthetic_event"] = ev_clean["event_id"].astype(str).str.startswith("SYN_NEW_")
    ev_clean["is_cancelled_trade"] = ev_clean["trade_id"].isin(cancelled_tids)
    ev_clean["entity_id"] = ev_clean["account_id"].map(acc_to_entity)
    ev_clean["manager_id"] = ev_clean["account_id"].map(acc_to_mgr)
    ev_clean["event_order"] = ev_clean["event_type"].map(EVENT_ORDER_MAP).fillna(99).astype(int)
    ev_clean = ev_clean.sort_values(
        ["event_date", "trade_id", "event_order", "event_id"]
    ).reset_index(drop=True)

    manifest["rules_applied"]["DQ-03_reconstructed_orphan_trades"] = len(reconstructed_trades_df)
    manifest["rules_applied"]["DQ-04_pre_window_matured_removed"] = 1

    # 7) 强制后验校验：100% 合约逐事件余额与期末状态精确钩稽（含原表 10,568 笔 + 39 笔反推合约）
    op_map = opening_clean.set_index("trade_id")["outstanding_notional_20220104"].to_dict()
    step_mismatches = 0
    end_bal: dict[str, float] = dict(op_map)
    for tid, grp in ev_clean.groupby("trade_id", sort=False):
        bal = float(op_map.get(tid, 0.0))
        for row in grp.itertuples(index=False):
            if row.event_type != "KNOCK_IN":
                bal += float(row.notional_change)
            if pd.notna(row.notional_after) and abs(bal - float(row.notional_after)) > 1e-2:
                step_mismatches += 1
        end_bal[tid] = bal

    chk = trades_clean[["trade_id", "trade_status"]].copy()
    chk["end_bal"] = chk["trade_id"].map(end_bal).fillna(0.0)
    live_err = int(((chk["trade_status"] == "LIVE") & (chk["end_bal"] <= 1e-2)).sum())
    nonlive_err = int(((chk["trade_status"] != "LIVE") & (chk["end_bal"].abs() > 1e-2)).sum())
    assert step_mismatches == 0, f"清洗后仍存在逐事件余额误差: {step_mismatches}"
    assert live_err == 0 and nonlive_err == 0, f"清洗后终态钩稽失败: live={live_err}, nonlive={nonlive_err}"
    manifest["post_clean_verification"] = {
        "total_trades_verified": len(chk),
        "step_mismatches": step_mismatches,
        "live_status_errors": live_err,
        "non_live_status_errors": nonlive_err,
    }

    # 8) DQ-08: 清洗辅助表（仅保留 accounts.csv 270 户并合并至 265 实体；规范同日双评级顺序）
    valid_raw_accs = set(raw.accounts["account_id"])
    rc_clean = raw.client_rating_changes[
        raw.client_rating_changes["account_id"].isin(valid_raw_accs)
    ].copy()
    rc_clean["entity_id"] = rc_clean["account_id"].map(acc_to_entity)
    rc_clean["manager_id"] = rc_clean["account_id"].map(acc_to_mgr)
    rc_clean["is_initial_row"] = rc_clean["change_reason"] == "期初"
    rc_clean["reason_order"] = np.where(rc_clean["is_initial_row"], 0, 1)
    rc_clean = rc_clean.sort_values(
        ["entity_id", "effective_date", "reason_order"]
    ).reset_index(drop=True)
    # 标记迁户后新户的重复“期初”行（此前已有旧户评级记录）
    rc_clean["is_migration_reinit"] = (
        rc_clean["is_initial_row"] & (rc_clean.groupby("entity_id").cumcount() > 0)
    )

    q_clean = raw.account_profile_quarterly[
        raw.account_profile_quarterly["account_id"].isin(valid_raw_accs)
    ].copy()
    q_clean["entity_id"] = q_clean["account_id"].map(acc_to_entity)
    q_clean["manager_id"] = q_clean["account_id"].map(acc_to_mgr)
    assert not q_clean.duplicated(subset=["entity_id", "as_of_date"]).any(), "迁户合并后季末画像出现重叠"
    q_clean = q_clean.sort_values(["entity_id", "as_of_date"]).reset_index(drop=True)

    manifest["rules_applied"]["DQ-08_extra_aux_accounts_excluded"] = (
        raw.client_rating_changes["account_id"].nunique() - len(valid_raw_accs)
    )

    # 9) 写出独立的清洗数据副本
    out_dir = output_dir or (INTERIM_DATA_DIR / "cleaned")
    out_dir.mkdir(parents=True, exist_ok=True)
    entity_map.to_csv(out_dir / "account_entity_map.csv", index=False)
    accounts_clean.to_csv(out_dir / "accounts_clean.csv", index=False)
    trades_clean.to_csv(out_dir / "trades_clean.csv", index=False)
    ev_clean.to_csv(out_dir / "lifecycle_events_clean.csv", index=False)
    opening_clean.to_csv(out_dir / "opening_positions_clean.csv", index=False)
    rc_clean.to_csv(out_dir / "rating_history_clean.csv", index=False)
    q_clean.to_csv(out_dir / "quarterly_profile_clean.csv", index=False)
    fx_cal.to_csv(out_dir / "fx_daily_calendar.csv", index=False)

    with open(out_dir / "cleaning_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    return CleanedDataset(
        account_entity_map=entity_map,
        accounts_clean=accounts_clean,
        trades_clean=trades_clean,
        lifecycle_events_clean=ev_clean,
        opening_positions_clean=opening_clean,
        rating_history_clean=rc_clean,
        quarterly_profile_clean=q_clean,
        fx_daily_calendar=fx_cal,
        manifest=manifest,
    )
