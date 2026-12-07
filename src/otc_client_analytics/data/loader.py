"""原始数据只读加载模块。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from otc_client_analytics.config import RAW_FILES

DATE_COLUMNS: dict[str, tuple[str, ...]] = {
    "trades": ("trade_date", "booking_date", "start_date", "scheduled_maturity_date"),
    "lifecycle_events": ("event_date",),
    "opening_positions": (),
    "accounts": ("account_open_date",),
    "account_profile_quarterly": ("as_of_date",),
    "client_rating_changes": ("effective_date",),
    "market_daily": ("date",),
    "trading_calendar": ("date",),
}

STRING_COLUMNS: dict[str, tuple[str, ...]] = {
    "trades": (
        "trade_id",
        "account_id",
        "source_system",
        "product_type",
        "structure_detail",
        "underlying",
        "currency",
        "trade_status",
    ),
    "lifecycle_events": (
        "event_id",
        "trade_id",
        "account_id",
        "event_type",
        "currency",
        "source_system",
    ),
    "opening_positions": ("trade_id", "account_id", "currency"),
    "accounts": (
        "account_id",
        "manager_id",
        "client_type",
        "business_permission_status",
        "region",
        "strategy_tag",
        "legacy_account_id",
        "client_rating_current",
    ),
    "account_profile_quarterly": ("account_id", "client_rating"),
    "client_rating_changes": ("account_id", "old_rating", "new_rating", "change_reason"),
    "market_daily": (),
    "trading_calendar": (),
}

RAW_CSV_TABLES: tuple[str, ...] = (
    "trades",
    "lifecycle_events",
    "opening_positions",
    "accounts",
    "account_profile_quarterly",
    "client_rating_changes",
    "market_daily",
    "trading_calendar",
)


@dataclass(frozen=True)
class RawDataset:
    """封装全部 8 张原始 CSV 表。"""

    trades: pd.DataFrame
    lifecycle_events: pd.DataFrame
    opening_positions: pd.DataFrame
    accounts: pd.DataFrame
    account_profile_quarterly: pd.DataFrame
    client_rating_changes: pd.DataFrame
    market_daily: pd.DataFrame
    trading_calendar: pd.DataFrame

    def as_dict(self) -> dict[str, pd.DataFrame]:
        return {name: getattr(self, name) for name in RAW_CSV_TABLES}


def load_raw_csv(
    table_name: str,
    raw_files: Mapping[str, Path] = RAW_FILES,
    parse_dates: bool = True,
) -> pd.DataFrame:
    """以只读方式加载单张原始 CSV 表（处理 UTF-8 BOM 并保留明确缺失语义）。"""
    if table_name not in RAW_CSV_TABLES:
        raise ValueError(f"未知的原始表名: {table_name}")

    path = Path(raw_files[table_name])
    dtype_map = {col: "string" for col in STRING_COLUMNS[table_name]}
    for col in DATE_COLUMNS[table_name]:
        dtype_map[col] = "string"

    df = pd.read_csv(
        path,
        encoding="utf-8-sig",
        dtype=dtype_map,
        na_values=[""],
        keep_default_na=False,
    )

    if parse_dates:
        for col in DATE_COLUMNS[table_name]:
            df[col] = pd.to_datetime(df[col], format="%Y-%m-%d", errors="coerce")

    return df


def load_raw_dataset(
    raw_files: Mapping[str, Path] = RAW_FILES,
    parse_dates: bool = True,
) -> RawDataset:
    """加载全部 8 张原始数据表。"""
    tables = {
        name: load_raw_csv(name, raw_files=raw_files, parse_dates=parse_dates)
        for name in RAW_CSV_TABLES
    }
    return RawDataset(**tables)
