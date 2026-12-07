"""一键运行全量原始数据质量审计并输出结构化结果。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from otc_client_analytics.config import INTERIM_DATA_DIR
from otc_client_analytics.data.audit import run_full_audit


def main() -> None:
    parser = argparse.ArgumentParser(description="运行场外衍生品原始数据全量质量审计")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=INTERIM_DATA_DIR / "audit",
        help="审计中间结果输出目录（默认 data/interim/audit）",
    )
    args = parser.parse_args()

    report = run_full_audit(output_dir=args.output_dir)
    print(f"审计完成，结果已输出至: {args.output_dir}")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
