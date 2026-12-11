"""第 2 周进阶版入口脚本（支持 --stage prep 先构建零泄露特征表与 M0 样本外基准）。"""

from __future__ import annotations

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
from otc_client_analytics.data.panel import build_monthly_behavior_panel
from otc_client_analytics.models.evaluation import (
    MarkovTransitionBaseline,
    compute_binary_alert_metrics,
    evaluate_walk_forward_model,
)
from otc_client_analytics.models.features import (
    build_advanced_feature_panel,
    summarize_feature_health,
)
from otc_client_analytics.states.definitions import assign_states, get_state_order

DEFAULT_ADVANCED_CONFIG: Path = CONFIGS_DIR / "advanced.yaml"


def _resolve_dir(path_str: str) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def run_advanced_prep(config_path: Path | str = DEFAULT_ADVANCED_CONFIG) -> dict[str, Any]:
    """阶段 A：构建零泄露特征宽表并跑通 M0（静态马尔可夫）扩展窗口滚动样本外基准。"""
    adv_cfg = load_yaml_config(config_path)
    base_cfg = load_yaml_config(adv_cfg["baseline_config"])

    data_cfg = base_cfg["data"]
    st_cfg = base_cfg["states"]
    out_cfg = adv_cfg["outputs"]
    val_cfg = adv_cfg["validation"]
    tgt_cfg = adv_cfg["targets"]

    processed_dir = _resolve_dir(out_cfg["processed_dir"])
    tables_dir = _resolve_dir(out_cfg["tables_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    entity_level = data_cfg["entity_level"]
    id_col = "entity_id" if entity_level == "account" else "manager_id"
    state_order = get_state_order(st_cfg["scheme"])
    horizons = tuple(int(h) for h in tgt_cfg["horizons_months"])

    # 1) 从原始只读数据重建标准化清洗副本与状态面板（确保完全可复现）
    cleaned = clean_raw_dataset(output_dir=INTERIM_DATA_DIR / "cleaned")
    behavior_panel = build_monthly_behavior_panel(
        cleaned,
        entity_level=entity_level,
        fx_mode=data_cfg["fx_mode"],
        include_reconstructed_orphans=bool(data_cfg["include_reconstructed_orphans"]),
    )
    state_panel = assign_states(behavior_panel, st_cfg)

    # 2) 构建零泄露特征宽表与特征体检表
    feature_panel = build_advanced_feature_panel(
        cleaned=cleaned,
        state_panel=state_panel,
        baseline_cfg=base_cfg,
        horizons=horizons,
    )
    feature_health = summarize_feature_health(feature_panel, adv_cfg["feature_blocks"])

    feature_panel.to_csv(processed_dir / "client_monthly_features.csv", index=False)
    feature_health.to_csv(tables_dir / "advanced_feature_health.csv", index=False)

    # 3) 跑通 M0（基础版静态马尔可夫）在全部滚动折上的样本外基准成绩
    alpha = float(adv_cfg["models"]["m0_markov"]["smoothing_alpha"])
    folds_cfg = val_cfg["folds"]
    n_boot = int(val_cfg["bootstrap_resamples"])
    seed = int(val_cfg["bootstrap_seed"])
    ci_level = float(val_cfg["ci_level"])

    overall_rows: list[dict[str, Any]] = []
    fold_frames: list[pd.DataFrame] = []
    origin_frames: list[pd.DataFrame] = []
    alert_rows: list[dict[str, Any]] = []

    for h in horizons:
        def _m0_fit_predict(
            train_df: pd.DataFrame,
            test_df: pd.DataFrame,
            target_col: str,
        ) -> Any:
            model = MarkovTransitionBaseline(state_order=state_order, smoothing_alpha=alpha)
            model.fit(train_df, target_col=target_col)
            return model.predict_proba(test_df)

        res = evaluate_walk_forward_model(
            model_name="M0_markov_baseline",
            feature_panel=feature_panel,
            folds_cfg=folds_cfg,
            state_order=state_order,
            horizon=h,
            fit_predict_fn=_m0_fit_predict,
            n_bootstrap=n_boot,
            bootstrap_seed=seed,
            ci_level=ci_level,
            id_col=id_col,
        )
        overall_rows.append(res["overall"])
        fold_frames.append(res["by_fold"])
        origin_frames.append(res["by_origin_state"])
        res["oof_predictions"].to_csv(
            processed_dir / f"oof_m0_markov_{h}m.csv", index=False
        )

        # 业务二分类预警指标（在 business_horizon = 3m 上评估）
        if h == int(tgt_cfg["business_horizon"]):
            for alert_name, key in (
                ("downgrade_to_empty_3m", "downgrade_alert"),
                ("reactivate_to_active_3m", "reactivation_alert"),
            ):
                acfg = tgt_cfg[key]
                m = compute_binary_alert_metrics(
                    oof_df=res["oof_predictions"],
                    origin_states=acfg["origin_states"],
                    positive_dest_states=acfg["positive_dest_states"],
                    target_col=f"target_state_{h}m",
                    id_col=id_col,
                )
                alert_rows.append({"model": "M0_markov_baseline", "task": alert_name, **m})

    overall_df = pd.DataFrame(overall_rows)
    by_fold_df = pd.concat(fold_frames, ignore_index=True)
    by_origin_df = pd.concat(origin_frames, ignore_index=True)
    alert_df = pd.DataFrame(alert_rows)

    overall_df.to_csv(tables_dir / "advanced_m0_benchmark_overall.csv", index=False)
    by_fold_df.to_csv(tables_dir / "advanced_m0_benchmark_by_fold.csv", index=False)
    by_origin_df.to_csv(tables_dir / "advanced_m0_benchmark_by_origin.csv", index=False)
    alert_df.to_csv(tables_dir / "advanced_m0_benchmark_alerts.csv", index=False)

    summary = {
        "config_name": adv_cfg["name"],
        "feature_panel_shape": [len(feature_panel), feature_panel.shape[1]],
        "total_features": len(feature_health),
        "any_feature_nulls": int(feature_health["null_count"].sum()),
        "any_feature_infs": int(feature_health["inf_count"].sum()),
        "m0_overall": overall_rows,
        "m0_alerts_3m": alert_rows,
    }
    with open(processed_dir / "advanced_prep_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="运行第 2 周进阶版特征与验证流水线")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_ADVANCED_CONFIG,
        help="进阶版口径配置文件路径（默认 configs/advanced.yaml）",
    )
    parser.add_argument(
        "--stage",
        choices=["prep"],
        default="prep",
        help="运行阶段：prep（阶段 A：零泄露特征宽表 + 滚动切分 + M0 样本外基准）",
    )
    args = parser.parse_args()

    if args.stage == "prep":
        summary = run_advanced_prep(config_path=args.config)
        print("第 2 周阶段 A 执行完毕：")
        print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
