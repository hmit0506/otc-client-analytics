"""第 2 周进阶版入口脚本（支持 --stage prep 与 --stage compare 一键复现）。"""

from __future__ import annotations

import os

# 避免 macOS 下 BLAS/OpenMP 多线程锁死，确保稳定可复现
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from otc_client_analytics.config import (
    CONFIGS_DIR,
    INTERIM_DATA_DIR,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    load_yaml_config,
)
from otc_client_analytics.data.cleaning import clean_raw_dataset
from otc_client_analytics.data.panel import build_monthly_behavior_panel
from otc_client_analytics.models.classifiers import (
    CalibratedGBDTTransitionModel,
    OriginConditionedLogitModel,
)
from otc_client_analytics.models.evaluation import (
    MarkovTransitionBaseline,
    compute_binary_alert_metrics,
    evaluate_walk_forward_model,
    paired_cluster_bootstrap_diff,
)
from otc_client_analytics.models.features import (
    build_advanced_feature_panel,
    summarize_feature_health,
)
from otc_client_analytics.states.definitions import assign_states, get_state_order
from otc_client_analytics.visualization.advanced_plots import (
    plot_anonymized_early_warning_cases,
    plot_downgrade_alert_diagnostics,
    plot_model_comparison_and_incremental_blocks,
    plot_origin_state_gain_breakdown,
    select_early_warning_cases,
)

DEFAULT_ADVANCED_CONFIG: Path = CONFIGS_DIR / "advanced.yaml"


def _resolve_dir(path_str: str) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def _expand_feature_blocks(
    feature_blocks: dict[str, list[str]],
    block_names: list[str],
) -> list[str]:
    cols: list[str] = []
    for b in block_names:
        cols.extend(feature_blocks[b])
    return cols


def _prepare_feature_panel(
    adv_cfg: dict[str, Any],
    base_cfg: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], str]:
    data_cfg = base_cfg["data"]
    st_cfg = base_cfg["states"]
    tgt_cfg = adv_cfg["targets"]
    out_cfg = adv_cfg["outputs"]

    processed_dir = _resolve_dir(out_cfg["processed_dir"])
    tables_dir = _resolve_dir(out_cfg["tables_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    entity_level = data_cfg["entity_level"]
    id_col = "entity_id" if entity_level == "account" else "manager_id"
    state_order = get_state_order(st_cfg["scheme"])
    horizons = tuple(int(h) for h in tgt_cfg["horizons_months"])

    clean_out = (
        INTERIM_DATA_DIR / "cleaned"
        if processed_dir.resolve() == PROCESSED_DATA_DIR.resolve()
        else None
    )
    cleaned = clean_raw_dataset(output_dir=clean_out)
    behavior_panel = build_monthly_behavior_panel(
        cleaned,
        entity_level=entity_level,
        fx_mode=data_cfg["fx_mode"],
        include_reconstructed_orphans=bool(data_cfg["include_reconstructed_orphans"]),
    )
    state_panel = assign_states(behavior_panel, st_cfg)

    feature_panel = build_advanced_feature_panel(
        cleaned=cleaned,
        state_panel=state_panel,
        baseline_cfg=base_cfg,
        horizons=horizons,
    )
    feature_health = summarize_feature_health(feature_panel, adv_cfg["feature_blocks"])

    feature_panel.to_csv(processed_dir / "client_monthly_features.csv", index=False)
    feature_health.to_csv(tables_dir / "advanced_feature_health.csv", index=False)
    return feature_panel, feature_health, state_order, id_col


def run_advanced_prep(config_path: Path | str = DEFAULT_ADVANCED_CONFIG) -> dict[str, Any]:
    """阶段 A：构建零泄露特征宽表并跑通 M0（静态马尔可夫）扩展窗口滚动样本外基准。"""
    adv_cfg = load_yaml_config(config_path)
    base_cfg = load_yaml_config(adv_cfg["baseline_config"])
    out_cfg = adv_cfg["outputs"]
    val_cfg = adv_cfg["validation"]
    tgt_cfg = adv_cfg["targets"]

    processed_dir = _resolve_dir(out_cfg["processed_dir"])
    tables_dir = _resolve_dir(out_cfg["tables_dir"])
    feature_panel, feature_health, state_order, id_col = _prepare_feature_panel(adv_cfg, base_cfg)

    horizons = tuple(int(h) for h in tgt_cfg["horizons_months"])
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
        res["oof_predictions"].to_csv(processed_dir / f"oof_m0_markov_{h}m.csv", index=False)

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

    pd.DataFrame(overall_rows).to_csv(tables_dir / "advanced_m0_benchmark_overall.csv", index=False)
    pd.concat(fold_frames, ignore_index=True).to_csv(
        tables_dir / "advanced_m0_benchmark_by_fold.csv", index=False
    )
    pd.concat(origin_frames, ignore_index=True).to_csv(
        tables_dir / "advanced_m0_benchmark_by_origin.csv", index=False
    )
    pd.DataFrame(alert_rows).to_csv(tables_dir / "advanced_m0_benchmark_alerts.csv", index=False)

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


def run_advanced_compare(config_path: Path | str = DEFAULT_ADVANCED_CONFIG) -> dict[str, Any]:
    """阶段 B：在锁定验证集上完成 M0/M1/M2/M3 四级嵌套对比、配对 Bootstrap 检验与特征块前向增量对照。"""
    adv_cfg = load_yaml_config(config_path)
    base_cfg = load_yaml_config(adv_cfg["baseline_config"])
    out_cfg = adv_cfg["outputs"]
    val_cfg = adv_cfg["validation"]
    tgt_cfg = adv_cfg["targets"]
    mod_cfg = adv_cfg["models"]
    blocks_cfg = adv_cfg["feature_blocks"]

    processed_dir = _resolve_dir(out_cfg["processed_dir"])
    tables_dir = _resolve_dir(out_cfg["tables_dir"])
    feature_panel, _, state_order, id_col = _prepare_feature_panel(adv_cfg, base_cfg)

    horizons = tuple(int(h) for h in tgt_cfg["horizons_months"])
    folds_cfg = val_cfg["folds"]
    n_boot = int(val_cfg["bootstrap_resamples"])
    seed = int(val_cfg["bootstrap_seed"])
    ci_level = float(val_cfg["ci_level"])
    alpha = float(mod_cfg["m0_markov"]["smoothing_alpha"])

    m1_cols = _expand_feature_blocks(blocks_cfg, mod_cfg["m1_semi_markov"]["feature_blocks"])
    m2_cols = _expand_feature_blocks(blocks_cfg, mod_cfg["m2_behavioral_logit"]["feature_blocks"])
    m3_cols = _expand_feature_blocks(blocks_cfg, mod_cfg["m3_gbdt_calibrated"]["feature_blocks"])

    overall_rows: list[dict[str, Any]] = []
    fold_frames: list[pd.DataFrame] = []
    origin_frames: list[pd.DataFrame] = []
    alert_rows: list[dict[str, Any]] = []
    incremental_rows: list[dict[str, Any]] = []
    coef_frames: list[pd.DataFrame] = []

    for h in horizons:
        target_ym_col = f"target_ym_{h}m"

        def _make_m0() -> Any:
            def _fn(tr: pd.DataFrame, te: pd.DataFrame, tc: str) -> np.ndarray:
                m = MarkovTransitionBaseline(state_order=state_order, smoothing_alpha=alpha)
                m.fit(tr, target_col=tc)
                return m.predict_proba(te)
            return _fn

        def _make_logit(cols: list[str], c_grid: list[float], ym_col: str = target_ym_col) -> Any:
            def _fn(tr: pd.DataFrame, te: pd.DataFrame, tc: str) -> np.ndarray:
                m = OriginConditionedLogitModel(
                    state_order=state_order,
                    feature_cols=cols,
                    c_grid=c_grid,
                    smoothing_alpha=alpha,
                    random_state=seed,
                )
                m.fit(tr, target_col=tc, target_ym_col=ym_col)
                return m.predict_proba(te)
            return _fn

        def _make_gbdt(cols: list[str], ym_col: str = target_ym_col) -> Any:
            gcfg = mod_cfg["m3_gbdt_calibrated"]
            def _fn(tr: pd.DataFrame, te: pd.DataFrame, tc: str) -> np.ndarray:
                m = CalibratedGBDTTransitionModel(
                    state_order=state_order,
                    feature_cols=cols,
                    max_depth=int(gcfg["max_depth"]),
                    learning_rate=float(gcfg["learning_rate"]),
                    max_iter=int(gcfg["max_iter"]),
                    min_samples_leaf=int(gcfg["min_samples_leaf"]),
                    l2_regularization=float(gcfg["l2_regularization"]),
                    random_state=seed,
                )
                m.fit(tr, target_col=tc, target_ym_col=ym_col)
                return m.predict_proba(te)
            return _fn

        model_specs = [
            ("M0_markov_baseline", _make_m0()),
            ("M1_semi_markov_clock", _make_logit(m1_cols, mod_cfg["m1_semi_markov"]["c_grid"])),
            ("M2_behavioral_logit", _make_logit(m2_cols, mod_cfg["m2_behavioral_logit"]["c_grid"])),
            ("M3_gbdt_calibrated", _make_gbdt(m3_cols)),
        ]

        oof_by_model: dict[str, pd.DataFrame] = {}
        res_by_model: dict[str, dict[str, Any]] = {}

        for m_name, fit_fn in model_specs:
            res = evaluate_walk_forward_model(
                model_name=m_name,
                feature_panel=feature_panel,
                folds_cfg=folds_cfg,
                state_order=state_order,
                horizon=h,
                fit_predict_fn=fit_fn,
                n_bootstrap=n_boot,
                bootstrap_seed=seed,
                ci_level=ci_level,
                id_col=id_col,
            )
            res_by_model[m_name] = res
            oof_by_model[m_name] = res["oof_predictions"]
            res["oof_predictions"].to_csv(processed_dir / f"oof_{m_name}_{h}m.csv", index=False)
            fold_frames.append(res["by_fold"])

        oof_m0 = oof_by_model["M0_markov_baseline"]
        oof_m1 = oof_by_model["M1_semi_markov_clock"]
        ent_arr = oof_m0[id_col].to_numpy()

        # 汇总全局对比 + 配对 Bootstrap 显著性（vs M0 与 vs M1）
        for m_name, _ in model_specs:
            oof = oof_by_model[m_name]
            ov = dict(res_by_model[m_name]["overall"])

            d_m0 = paired_cluster_bootstrap_diff(
                oof["log_loss_i"].to_numpy(),
                oof_m0["log_loss_i"].to_numpy(),
                ent_arr,
                n_resamples=n_boot,
                ci_level=ci_level,
                seed=seed,
            )
            d_m1 = paired_cluster_bootstrap_diff(
                oof["log_loss_i"].to_numpy(),
                oof_m1["log_loss_i"].to_numpy(),
                ent_arr,
                n_resamples=n_boot,
                ci_level=ci_level,
                seed=seed,
            )
            ov.update(
                {
                    "delta_ll_vs_m0": d_m0["delta_mean"],
                    "delta_ll_vs_m0_ci_low": d_m0["ci_low"],
                    "delta_ll_vs_m0_ci_high": d_m0["ci_high"],
                    "sig_better_than_m0": d_m0["significantly_better"],
                    "delta_ll_vs_m1": d_m1["delta_mean"],
                    "delta_ll_vs_m1_ci_low": d_m1["ci_low"],
                    "delta_ll_vs_m1_ci_high": d_m1["ci_high"],
                    "sig_better_than_m1": d_m1["significantly_better"],
                }
            )
            overall_rows.append(ov)

            # 分起点状态配对差异（vs M0 与 vs M1）
            orig_df = res_by_model[m_name]["by_origin_state"].copy()
            d0_list, d0_sig_list, d1_list, d1_sig_list = [], [], [], []
            for o_st in orig_df["origin_state"]:
                mask = (oof["origin_state"] == o_st).to_numpy()
                r0 = paired_cluster_bootstrap_diff(
                    oof.loc[mask, "log_loss_i"].to_numpy(),
                    oof_m0.loc[mask, "log_loss_i"].to_numpy(),
                    oof.loc[mask, id_col].to_numpy(),
                    n_resamples=n_boot,
                    ci_level=ci_level,
                    seed=seed,
                )
                r1 = paired_cluster_bootstrap_diff(
                    oof.loc[mask, "log_loss_i"].to_numpy(),
                    oof_m1.loc[mask, "log_loss_i"].to_numpy(),
                    oof.loc[mask, id_col].to_numpy(),
                    n_resamples=n_boot,
                    ci_level=ci_level,
                    seed=seed,
                )
                d0_list.append(r0["delta_mean"])
                d0_sig_list.append(r0["significantly_better"])
                d1_list.append(r1["delta_mean"])
                d1_sig_list.append(r1["significantly_better"])
            orig_df["delta_ll_vs_m0"] = d0_list
            orig_df["sig_better_than_m0"] = d0_sig_list
            orig_df["delta_ll_vs_m1"] = d1_list
            orig_df["sig_better_than_m1"] = d1_sig_list
            origin_frames.append(orig_df)

            # 3 个月业务预警对比（附二分类 Brier 配对检验 vs M0 与 vs M1）
            if h == int(tgt_cfg["business_horizon"]):
                for alert_name, key in (
                    ("downgrade_to_empty_3m", "downgrade_alert"),
                    ("reactivate_to_active_3m", "reactivation_alert"),
                ):
                    acfg = tgt_cfg[key]
                    m = compute_binary_alert_metrics(
                        oof_df=oof,
                        origin_states=acfg["origin_states"],
                        positive_dest_states=acfg["positive_dest_states"],
                        target_col=f"target_state_{h}m",
                        id_col=id_col,
                    )
                    # 配对检验二分类 Brier Score 差异
                    sub_mask = oof["origin_state"].isin(acfg["origin_states"]).to_numpy()
                    y_bin = oof.loc[sub_mask, f"target_state_{h}m"].isin(acfg["positive_dest_states"]).astype(float).to_numpy()
                    p_cols = [f"prob_{st}" for st in acfg["positive_dest_states"]]
                    b_cur = (oof.loc[sub_mask, p_cols].sum(axis=1).to_numpy() - y_bin) ** 2
                    b_m0 = (oof_m0.loc[sub_mask, p_cols].sum(axis=1).to_numpy() - y_bin) ** 2
                    b_m1 = (oof_m1.loc[sub_mask, p_cols].sum(axis=1).to_numpy() - y_bin) ** 2
                    sub_ent = oof.loc[sub_mask, id_col].to_numpy()
                    db0 = paired_cluster_bootstrap_diff(b_cur, b_m0, sub_ent, n_resamples=n_boot, ci_level=ci_level, seed=seed)
                    db1 = paired_cluster_bootstrap_diff(b_cur, b_m1, sub_ent, n_resamples=n_boot, ci_level=ci_level, seed=seed)
                    alert_rows.append(
                        {
                            "model": m_name,
                            "task": alert_name,
                            **m,
                            "delta_brier_vs_m0": db0["delta_mean"],
                            "sig_brier_better_m0": db0["significantly_better"],
                            "delta_brier_vs_m1": db1["delta_mean"],
                            "sig_brier_better_m1": db1["significantly_better"],
                        }
                    )

        # 特征块前向增量对照（在 M1 基础上逐块单独加入单一业务特征块，检验独立边际贡献）
        for b_name in ("maturity_schedule", "trading_momentum", "lifecycle_stress", "product_and_history"):
            cols_inc = _expand_feature_blocks(blocks_cfg, ["state_clock", b_name])
            res_inc = evaluate_walk_forward_model(
                model_name=f"M1_plus_{b_name}",
                feature_panel=feature_panel,
                folds_cfg=folds_cfg,
                state_order=state_order,
                horizon=h,
                fit_predict_fn=_make_logit(cols_inc, mod_cfg["m2_behavioral_logit"]["c_grid"]),
                n_bootstrap=n_boot,
                bootstrap_seed=seed,
                ci_level=ci_level,
                id_col=id_col,
            )
            oof_inc = res_inc["oof_predictions"]
            d_vs_m1 = paired_cluster_bootstrap_diff(
                oof_inc["log_loss_i"].to_numpy(),
                oof_m1["log_loss_i"].to_numpy(),
                ent_arr,
                n_resamples=n_boot,
                ci_level=ci_level,
                seed=seed,
            )
            # 重点追踪业务最难状态 S2 上的增量
            s2_mask = (oof_inc["origin_state"] == "S2_存续观望").to_numpy()
            d_s2 = paired_cluster_bootstrap_diff(
                oof_inc.loc[s2_mask, "log_loss_i"].to_numpy(),
                oof_m1.loc[s2_mask, "log_loss_i"].to_numpy(),
                oof_inc.loc[s2_mask, id_col].to_numpy(),
                n_resamples=n_boot,
                ci_level=ci_level,
                seed=seed,
            )
            incremental_rows.append(
                {
                    "horizon_m": h,
                    "block_combo": f"M1 + {b_name}",
                    "n_features": len(cols_inc),
                    "log_loss": res_inc["overall"]["log_loss"],
                    "brier_score": res_inc["overall"]["brier_score"],
                    "delta_ll_vs_m1": d_vs_m1["delta_mean"],
                    "delta_ll_vs_m1_ci_low": d_vs_m1["ci_low"],
                    "delta_ll_vs_m1_ci_high": d_vs_m1["ci_high"],
                    "sig_better_than_m1": d_vs_m1["significantly_better"],
                    "s2_delta_ll_vs_m1": d_s2["delta_mean"],
                    "s2_sig_better_than_m1": d_s2["significantly_better"],
                }
            )

        # 全量样本拟合 M2 以导出可解释的标准化系数（仅用于业务解释，不参与样本外评分）
        valid_full = feature_panel[
            feature_panel[f"target_state_{h}m"].notna() & feature_panel[target_ym_col].notna()
        ].copy()
        m2_full = OriginConditionedLogitModel(
            state_order=state_order,
            feature_cols=m2_cols,
            c_grid=mod_cfg["m2_behavioral_logit"]["c_grid"],
            smoothing_alpha=alpha,
            random_state=seed,
        )
        m2_full.fit(valid_full, target_col=f"target_state_{h}m", target_ym_col=target_ym_col)
        c_df = m2_full.extract_coefficients()
        c_df.insert(0, "horizon_m", h)
        coef_frames.append(c_df)

    overall_df = pd.DataFrame(overall_rows)
    by_fold_df = pd.concat(fold_frames, ignore_index=True)
    by_origin_df = pd.concat(origin_frames, ignore_index=True)
    alert_df = pd.DataFrame(alert_rows)
    incremental_df = pd.DataFrame(incremental_rows)
    coef_df = pd.concat(coef_frames, ignore_index=True)

    overall_df.to_csv(tables_dir / "advanced_model_comparison_overall.csv", index=False)
    by_fold_df.to_csv(tables_dir / "advanced_model_comparison_by_fold.csv", index=False)
    by_origin_df.to_csv(tables_dir / "advanced_model_comparison_by_origin.csv", index=False)
    alert_df.to_csv(tables_dir / "advanced_model_comparison_alerts.csv", index=False)
    incremental_df.to_csv(tables_dir / "advanced_feature_block_incremental.csv", index=False)
    coef_df.to_csv(tables_dir / "advanced_m2_top_coefficients.csv", index=False)

    summary = {
        "config_name": adv_cfg["name"],
        "overall_comparison": overall_rows,
        "alerts_3m": alert_rows,
        "feature_block_incremental": incremental_rows,
    }
    with open(processed_dir / "advanced_compare_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


def run_advanced_plots(config_path: Path | str = DEFAULT_ADVANCED_CONFIG) -> dict[str, Any]:
    """阶段 C：基于已生成的样本外 OOF 与对比结果表绘制 4 张第 2 周核心图表。"""
    adv_cfg = load_yaml_config(config_path)
    base_cfg = load_yaml_config(adv_cfg["baseline_config"])
    out_cfg = adv_cfg["outputs"]
    tgt_cfg = adv_cfg["targets"]

    processed_dir = _resolve_dir(out_cfg["processed_dir"])
    tables_dir = _resolve_dir(out_cfg["tables_dir"])
    figures_dir = _resolve_dir(out_cfg["figures_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)

    id_col = "entity_id" if base_cfg["data"]["entity_level"] == "account" else "manager_id"
    state_order = get_state_order(base_cfg["states"]["scheme"])

    overall_df = pd.read_csv(tables_dir / "advanced_model_comparison_overall.csv")
    by_origin_df = pd.read_csv(tables_dir / "advanced_model_comparison_by_origin.csv")
    incremental_df = pd.read_csv(tables_dir / "advanced_feature_block_incremental.csv")
    feature_panel = pd.read_csv(processed_dir / "client_monthly_features.csv")

    oof_3m_map = {
        m: pd.read_csv(processed_dir / f"oof_{m}_3m.csv")
        for m in (
            "M0_markov_baseline",
            "M1_semi_markov_clock",
            "M2_behavioral_logit",
            "M3_gbdt_calibrated",
        )
    }

    plot_model_comparison_and_incremental_blocks(
        overall_df, incremental_df, figures_dir / "fig06_advanced_model_comparison.png"
    )
    plot_origin_state_gain_breakdown(
        by_origin_df, state_order, figures_dir / "fig07_origin_state_gain_breakdown.png"
    )
    plot_downgrade_alert_diagnostics(
        oof_3m_map,
        origin_states=tgt_cfg["downgrade_alert"]["origin_states"],
        positive_dest_states=tgt_cfg["downgrade_alert"]["positive_dest_states"],
        output_path=figures_dir / "fig08_downgrade_alert_pr_lift_calibration.png",
    )

    cases = select_early_warning_cases(
        feature_panel=feature_panel,
        oof_m0_3m=oof_3m_map["M0_markov_baseline"],
        oof_m2_3m=oof_3m_map["M2_behavioral_logit"],
        id_col=id_col,
    )
    pd.DataFrame(cases).to_csv(processed_dir / "advanced_early_warning_cases.csv", index=False)
    plot_anonymized_early_warning_cases(
        feature_panel=feature_panel,
        oof_m0_3m=oof_3m_map["M0_markov_baseline"],
        oof_m2_3m=oof_3m_map["M2_behavioral_logit"],
        cases=cases,
        state_order=state_order,
        output_path=figures_dir / "fig09_anonymized_early_warning_cases.png",
        id_col=id_col,
    )

    return {
        "figures_generated": [
            "fig06_advanced_model_comparison.png",
            "fig07_origin_state_gain_breakdown.png",
            "fig08_downgrade_alert_pr_lift_calibration.png",
            "fig09_anonymized_early_warning_cases.png",
        ],
        "early_warning_cases": cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="运行第 2 周进阶版特征、验证、对比与图表流水线")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_ADVANCED_CONFIG,
        help="进阶版口径配置文件路径（默认 configs/advanced.yaml）",
    )
    parser.add_argument(
        "--stage",
        choices=["prep", "compare", "plot", "full"],
        default="full",
        help="运行阶段：prep（特征+M0）| compare（四级嵌套对比）| plot（重绘4图）| full（端到端全流程）",
    )
    args = parser.parse_args()

    if args.stage == "prep":
        summary = run_advanced_prep(config_path=args.config)
        print("第 2 周阶段 A 执行完毕：")
    elif args.stage == "compare":
        summary = run_advanced_compare(config_path=args.config)
        print("第 2 周阶段 B 执行完毕：")
    elif args.stage == "plot":
        summary = run_advanced_plots(config_path=args.config)
        print("第 2 周阶段 C 图表生成完毕：")
    else:
        cmp_summary = run_advanced_compare(config_path=args.config)
        plot_summary = run_advanced_plots(config_path=args.config)
        summary = {"compare": cmp_summary, "plots": plot_summary}
        print("第 2 周全流程执行完毕：")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
