"""第 3 周深化版入口脚本（阶段 A：外生特征构建与体检，后续扩展 compare / rollover / plot / full）。"""

from __future__ import annotations

import os

# 避免 macOS 下 BLAS/OpenMP 多线程锁死，确保稳定可复现
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from otc_client_analytics.config import (
    CONFIGS_DIR,
    INTERIM_DATA_DIR,
    PROJECT_ROOT,
    load_yaml_config,
)
from otc_client_analytics.data.cleaning import clean_raw_dataset
from otc_client_analytics.data.loader import load_raw_csv
from otc_client_analytics.data.panel import build_monthly_behavior_panel
from otc_client_analytics.models.exogenous_features import build_deepening_feature_panel
from otc_client_analytics.models.features import (
    build_advanced_feature_panel,
    summarize_feature_health,
)
from otc_client_analytics.states.definitions import assign_states

DEFAULT_DEEPENING_CONFIG: Path = CONFIGS_DIR / "deepening.yaml"


def _resolve_dir(path_str: str) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def _prepare_deepening_panel(
    deep_cfg: dict[str, Any],
    adv_cfg: dict[str, Any],
    base_cfg: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    data_cfg = base_cfg["data"]
    st_cfg = base_cfg["states"]
    tgt_cfg = adv_cfg["targets"]
    out_cfg = deep_cfg["outputs"]

    processed_dir = _resolve_dir(out_cfg["processed_dir"])
    tables_dir = _resolve_dir(out_cfg["tables_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    entity_level = data_cfg["entity_level"]
    horizons = tuple(int(h) for h in tgt_cfg["horizons_months"])

    cleaned = clean_raw_dataset(output_dir=INTERIM_DATA_DIR / "cleaned")
    market_daily = load_raw_csv("market_daily")
    behavior_panel = build_monthly_behavior_panel(
        cleaned,
        entity_level=entity_level,
        fx_mode=data_cfg["fx_mode"],
        include_reconstructed_orphans=bool(data_cfg["include_reconstructed_orphans"]),
    )
    state_panel = assign_states(behavior_panel, st_cfg)
    adv_feature_panel = build_advanced_feature_panel(
        cleaned=cleaned,
        state_panel=state_panel,
        baseline_cfg=base_cfg,
        horizons=horizons,
    )
    deep_feature_panel = build_deepening_feature_panel(
        cleaned=cleaned,
        base_feature_panel=adv_feature_panel,
        market_daily=market_daily,
        baseline_cfg=base_cfg,
    )

    exo_blocks: dict[str, list[str]] = deep_cfg["exogenous_feature_blocks"]
    all_blocks: dict[str, list[str]] = {**adv_cfg["feature_blocks"], **exo_blocks}

    exo_health = summarize_feature_health(deep_feature_panel, exo_blocks)
    full_health = summarize_feature_health(deep_feature_panel, all_blocks)

    deep_feature_panel.to_csv(processed_dir / "client_monthly_deepening_features.csv", index=False)
    exo_health.to_csv(tables_dir / "deepening_exogenous_feature_health.csv", index=False)
    return deep_feature_panel, exo_health, full_health


def run_deepening_prep(config_path: Path | str = DEFAULT_DEEPENING_CONFIG) -> dict[str, Any]:
    """阶段 A：构造零泄露 62 维深化特征宽表（34 内生 + 28 外生）并输出外生特征体检汇总。"""
    deep_cfg = load_yaml_config(config_path)
    adv_cfg = load_yaml_config(deep_cfg["advanced_config"])
    base_cfg = load_yaml_config(deep_cfg["baseline_config"])
    out_cfg = deep_cfg["outputs"]
    processed_dir = _resolve_dir(out_cfg["processed_dir"])

    deep_panel, exo_health, full_health = _prepare_deepening_panel(deep_cfg, adv_cfg, base_cfg)

    aum_active = deep_panel[deep_panel["aum_window_active"] == 1.0]
    summary = {
        "config_name": deep_cfg["name"],
        "panel_rows": len(deep_panel),
        "panel_cols": int(deep_panel.shape[1]),
        "endogenous_feature_count": int(sum(len(v) for v in adv_cfg["feature_blocks"].values())),
        "exogenous_feature_count": int(sum(len(v) for v in deep_cfg["exogenous_feature_blocks"].values())),
        "total_feature_count": len(full_health),
        "total_nulls": int(full_health["null_count"].sum()),
        "total_infs": int(full_health["inf_count"].sum()),
        "aum_window_rows": len(aum_active),
        "aum_missing_rows": int((aum_active["aum_is_missing"] == 1.0).sum()),
        "aum_zero_rows": int((aum_active["aum_is_zero"] == 1.0).sum()),
        "aum_positive_rows": int(
            ((aum_active["aum_is_missing"] == 0.0) & (aum_active["aum_is_zero"] == 0.0)).sum()
        ),
        "rating_downgrade_risk_6m_rows": int((deep_panel["rating_downgrade_risk_6m"] == 1.0).sum()),
        "rating_upgrade_sales_6m_rows": int((deep_panel["rating_upgrade_sales_6m"] == 1.0).sum()),
        "client_mkt_deep_drawdown_rows": int((deep_panel["client_mkt_deep_drawdown_flag"] == 1.0).sum()),
    }
    (processed_dir / "deepening_prep_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("\n外生特征体检汇总（28 维）：")
    print(
        exo_health[["block", "feature", "null_count", "inf_count", "mean", "p50", "min", "max"]].to_string(
            index=False
        )
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="运行第 3 周深化版分析流水线")
    parser.add_argument(
        "--config",
        type=str,
        default=str(DEFAULT_DEEPENING_CONFIG),
        help="深化版 YAML 配置文件路径（默认 configs/deepening.yaml）",
    )
    parser.add_argument(
        "--stage",
        type=str,
        default="prep",
        choices=["prep"],
        help="执行阶段：prep=外生特征构建与健康体检",
    )
    args = parser.parse_args()
    if args.stage == "prep":
        run_deepening_prep(args.config)


if __name__ == "__main__":
    main()
