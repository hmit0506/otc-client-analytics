"""项目路径与基础配置。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
INTERIM_DATA_DIR: Path = DATA_DIR / "interim"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
CONFIGS_DIR: Path = PROJECT_ROOT / "configs"
DOCS_DIR: Path = PROJECT_ROOT / "docs"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
TABLES_DIR: Path = REPORTS_DIR / "tables"

RAW_FILES: dict[str, Path] = {
    "trades": RAW_DATA_DIR / "trades.csv",
    "lifecycle_events": RAW_DATA_DIR / "lifecycle_events.csv",
    "opening_positions": RAW_DATA_DIR / "opening_positions_20220104.csv",
    "accounts": RAW_DATA_DIR / "accounts.csv",
    "account_profile_quarterly": RAW_DATA_DIR / "account_profile_quarterly.csv",
    "client_rating_changes": RAW_DATA_DIR / "client_rating_changes.csv",
    "market_daily": RAW_DATA_DIR / "market_daily.csv",
    "trading_calendar": RAW_DATA_DIR / "trading_calendar.csv",
    "data_dictionary": RAW_DATA_DIR / "数据说明.xlsx",
}

OBSERVATION_START: str = "2022-01-04"
DATA_AS_OF_DATE: str = "2026-09-30"
DEFAULT_BASELINE_CONFIG: Path = CONFIGS_DIR / "baseline.yaml"


def load_yaml_config(config_path: Path | str = DEFAULT_BASELINE_CONFIG) -> dict[str, Any]:
    """加载 YAML 口径配置文件。"""
    path = Path(config_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise TypeError(f"配置文件格式非法: {path}")
    return cfg


def resolve_project_dir(path_str: str | Path) -> Path:
    """将配置中的相对路径解析为项目根目录下的绝对路径。"""
    p = Path(path_str)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def expand_feature_blocks(
    blocks_map: dict[str, list[str]],
    block_names: list[str],
) -> list[str]:
    """按配置顺序展开指定特征组对应的列名列表。"""
    cols: list[str] = []
    for name in block_names:
        cols.extend(blocks_map[name])
    return cols
