"""一键生成独立清洗数据副本及客观月度客户行为面板。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from otc_client_analytics.config import INTERIM_DATA_DIR
from otc_client_analytics.data.cleaning import clean_raw_dataset
from otc_client_analytics.data.panel import build_monthly_behavior_panel


def main() -> None:
    parser = argparse.ArgumentParser(description="生成标准化清洗数据副本与客观月度行为面板")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=INTERIM_DATA_DIR / "cleaned",
        help="清洗数据副本输出目录（默认 data/interim/cleaned）",
    )
    args = parser.parse_args()

    cleaned = clean_raw_dataset(output_dir=args.output_dir)
    panel = build_monthly_behavior_panel(
        cleaned,
        entity_level="account",
        fx_mode="valuation_date",
        include_reconstructed_orphans=True,
    )
    panel.to_csv(args.output_dir / "entity_monthly_metrics.csv", index=False)

    print(f"清洗完成，独立副本已输出至: {args.output_dir}")
    print(f"月度行为面板维度: {panel.shape[0]} 行 × {panel.shape[1]} 列（实体数: {panel['entity_id'].nunique()}）")
    print(json.dumps(cleaned.manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
