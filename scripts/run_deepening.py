"""第 3 周深化版入口脚本（支持 --stage prep / compare / rollover / plot / full 一键复现）。"""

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
from otc_client_analytics.data.loader import load_raw_csv
from otc_client_analytics.data.panel import build_monthly_behavior_panel
from otc_client_analytics.models.classifiers import (
    CalibratedGBDTTransitionModel,
    OriginConditionedLogitModel,
)
from otc_client_analytics.models.evaluation import (
    compute_binary_alert_metrics,
    evaluate_walk_forward_model,
    paired_cluster_bootstrap_diff,
)
from otc_client_analytics.models.exogenous_features import build_deepening_feature_panel
from otc_client_analytics.models.features import (
    build_advanced_feature_panel,
    summarize_feature_health,
)
from otc_client_analytics.models.rollover import (
    analyze_s2_yearly_drift,
    build_rollover_event_panel,
    summarize_rollover_tables,
)
from otc_client_analytics.states.definitions import assign_states, get_state_order
from otc_client_analytics.visualization.deepening_plots import (
    plot_deepening_exogenous_cases,
    plot_deepening_model_and_blocks,
    plot_deepening_reactivation_and_drivers,
    plot_rollover_and_s2_drift,
    select_deepening_exogenous_cases,
)

DEFAULT_DEEPENING_CONFIG: Path = CONFIGS_DIR / "deepening.yaml"


def _resolve_dir(path_str: str) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def _expand_blocks(blocks_map: dict[str, list[str]], block_names: list[str]) -> list[str]:
    cols: list[str] = []
    for name in block_names:
        cols.extend(blocks_map[name])
    return cols


def _prepare_deepening_panel(
    deep_cfg: dict[str, Any],
    adv_cfg: dict[str, Any],
    base_cfg: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str], str]:
    data_cfg = base_cfg["data"]
    st_cfg = base_cfg["states"]
    tgt_cfg = adv_cfg["targets"]
    out_cfg = deep_cfg["outputs"]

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
    return deep_feature_panel, exo_health, full_health, state_order, id_col


def run_deepening_prep(config_path: Path | str = DEFAULT_DEEPENING_CONFIG) -> dict[str, Any]:
    """阶段 A：构造零泄露 62 维深化特征宽表（34 内生 + 28 外生）并输出外生特征体检汇总。"""
    deep_cfg = load_yaml_config(config_path)
    adv_cfg = load_yaml_config(deep_cfg["advanced_config"])
    base_cfg = load_yaml_config(deep_cfg["baseline_config"])
    out_cfg = deep_cfg["outputs"]
    processed_dir = _resolve_dir(out_cfg["processed_dir"])

    deep_panel, exo_health, full_health, _, _ = _prepare_deepening_panel(deep_cfg, adv_cfg, base_cfg)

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


def run_deepening_compare(
    config_path: Path | str = DEFAULT_DEEPENING_CONFIG,
    reuse_prepared_panel: bool = False,
) -> dict[str, Any]:
    """阶段 B：外生协变量模型对比（M2/M3 vs M4/M5）、前向增量对照（M2+单块）与留一剔除式消融（M4-单块）。"""
    deep_cfg = load_yaml_config(config_path)
    adv_cfg = load_yaml_config(deep_cfg["advanced_config"])
    base_cfg = load_yaml_config(deep_cfg["baseline_config"])

    out_cfg = deep_cfg["outputs"]
    val_cfg = adv_cfg["validation"]
    tgt_cfg = adv_cfg["targets"]
    adv_mod_cfg = adv_cfg["models"]
    deep_mod_cfg = deep_cfg["models"]
    blk_exp_cfg = deep_cfg["block_experiments"]

    processed_dir = _resolve_dir(out_cfg["processed_dir"])
    tables_dir = _resolve_dir(out_cfg["tables_dir"])

    panel_path = processed_dir / "client_monthly_deepening_features.csv"
    if reuse_prepared_panel and panel_path.exists():
        deep_panel = pd.read_csv(panel_path)
        state_order = get_state_order(base_cfg["states"]["scheme"])
        id_col = "entity_id" if base_cfg["data"]["entity_level"] == "account" else "manager_id"
    else:
        deep_panel, _, _, state_order, id_col = _prepare_deepening_panel(deep_cfg, adv_cfg, base_cfg)

    endo_blocks: dict[str, list[str]] = adv_cfg["feature_blocks"]
    exo_blocks: dict[str, list[str]] = deep_cfg["exogenous_feature_blocks"]
    all_blocks: dict[str, list[str]] = {**endo_blocks, **exo_blocks}
    feat_to_block = {feat: b for b, feats in all_blocks.items() for feat in feats}

    endo_block_names = list(endo_blocks.keys())
    all_block_names = list(all_blocks.keys())
    m2_cols = _expand_blocks(all_blocks, endo_block_names)
    m4_cols = _expand_blocks(all_blocks, all_block_names)

    horizons = tuple(int(h) for h in tgt_cfg["horizons_months"])
    folds_cfg = val_cfg["folds"]
    n_boot = int(val_cfg["bootstrap_resamples"])
    seed = int(val_cfg["bootstrap_seed"])
    ci_level = float(val_cfg["ci_level"])
    alpha = float(adv_mod_cfg["m0_markov"]["smoothing_alpha"])

    overall_rows: list[dict[str, Any]] = []
    fold_frames: list[pd.DataFrame] = []
    origin_frames: list[pd.DataFrame] = []
    alert_rows: list[dict[str, Any]] = []
    forward_inc_rows: list[dict[str, Any]] = []
    ablation_rows: list[dict[str, Any]] = []
    coef_frames: list[pd.DataFrame] = []

    for h in horizons:
        target_ym_col = f"target_ym_{h}m"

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

        def _make_gbdt(cols: list[str], gcfg: dict[str, Any], ym_col: str = target_ym_col) -> Any:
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
            (
                "M2_endogenous_logit",
                _make_logit(m2_cols, deep_mod_cfg["m2_endogenous"]["c_grid"]),
                len(m2_cols),
            ),
            (
                "M3_endogenous_gbdt",
                _make_gbdt(m2_cols, adv_mod_cfg["m3_gbdt_calibrated"]),
                len(m2_cols),
            ),
            (
                "M4_deepening_logit",
                _make_logit(m4_cols, deep_mod_cfg["m4_deepening_logit"]["c_grid"]),
                len(m4_cols),
            ),
            (
                "M5_deepening_gbdt",
                _make_gbdt(m4_cols, deep_mod_cfg["m5_deepening_gbdt"]),
                len(m4_cols),
            ),
        ]

        oof_by_model: dict[str, pd.DataFrame] = {}
        res_by_model: dict[str, dict[str, Any]] = {}

        for m_name, fit_fn, _ in model_specs:
            res = evaluate_walk_forward_model(
                model_name=m_name,
                feature_panel=deep_panel,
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
            # 若同目录已有进阶版对应的同名纯内生 OOF，则避免冗余写出重复文件；独立临时目录仍完整写出
            alias_map = {
                "M2_endogenous_logit": f"oof_M2_behavioral_logit_{h}m.csv",
                "M3_endogenous_gbdt": f"oof_M3_gbdt_calibrated_{h}m.csv",
            }
            alias_file = alias_map.get(m_name)
            if alias_file is None or not (processed_dir / alias_file).exists():
                res["oof_predictions"].to_csv(processed_dir / f"oof_{m_name}_{h}m.csv", index=False)
            fold_frames.append(res["by_fold"])

        oof_m2 = oof_by_model["M2_endogenous_logit"]
        oof_m3 = oof_by_model["M3_endogenous_gbdt"]
        oof_m4 = oof_by_model["M4_deepening_logit"]
        ent_arr = oof_m2[id_col].to_numpy()

        # 1) 主模型对比：全局、分起点与 3m 预警（配对 Cluster Bootstrap vs M2 与 vs M3）
        for m_name, _, n_feats in model_specs:
            oof = oof_by_model[m_name]
            ov = dict(res_by_model[m_name]["overall"])
            ov["n_features"] = n_feats

            d_m2 = paired_cluster_bootstrap_diff(
                oof["log_loss_i"].to_numpy(),
                oof_m2["log_loss_i"].to_numpy(),
                ent_arr,
                n_resamples=n_boot,
                ci_level=ci_level,
                seed=seed,
            )
            d_m3 = paired_cluster_bootstrap_diff(
                oof["log_loss_i"].to_numpy(),
                oof_m3["log_loss_i"].to_numpy(),
                ent_arr,
                n_resamples=n_boot,
                ci_level=ci_level,
                seed=seed,
            )
            ov.update(
                {
                    "delta_ll_vs_m2": d_m2["delta_mean"],
                    "delta_ll_vs_m2_ci_low": d_m2["ci_low"],
                    "delta_ll_vs_m2_ci_high": d_m2["ci_high"],
                    "sig_better_than_m2": d_m2["significantly_better"],
                    "delta_ll_vs_m3": d_m3["delta_mean"],
                    "delta_ll_vs_m3_ci_low": d_m3["ci_low"],
                    "delta_ll_vs_m3_ci_high": d_m3["ci_high"],
                    "sig_better_than_m3": d_m3["significantly_better"],
                }
            )
            overall_rows.append(ov)

            orig_df = res_by_model[m_name]["by_origin_state"].copy()
            d2_list, d2_lo_list, d2_hi_list, d2_sig_list = [], [], [], []
            d3_list, d3_sig_list = [], []
            for o_st in orig_df["origin_state"]:
                mask = (oof["origin_state"] == o_st).to_numpy()
                r2 = paired_cluster_bootstrap_diff(
                    oof.loc[mask, "log_loss_i"].to_numpy(),
                    oof_m2.loc[mask, "log_loss_i"].to_numpy(),
                    oof.loc[mask, id_col].to_numpy(),
                    n_resamples=n_boot,
                    ci_level=ci_level,
                    seed=seed,
                )
                r3 = paired_cluster_bootstrap_diff(
                    oof.loc[mask, "log_loss_i"].to_numpy(),
                    oof_m3.loc[mask, "log_loss_i"].to_numpy(),
                    oof.loc[mask, id_col].to_numpy(),
                    n_resamples=n_boot,
                    ci_level=ci_level,
                    seed=seed,
                )
                d2_list.append(r2["delta_mean"])
                d2_lo_list.append(r2["ci_low"])
                d2_hi_list.append(r2["ci_high"])
                d2_sig_list.append(r2["significantly_better"])
                d3_list.append(r3["delta_mean"])
                d3_sig_list.append(r3["significantly_better"])
            orig_df["delta_ll_vs_m2"] = d2_list
            orig_df["delta_ll_vs_m2_ci_low"] = d2_lo_list
            orig_df["delta_ll_vs_m2_ci_high"] = d2_hi_list
            orig_df["sig_better_than_m2"] = d2_sig_list
            orig_df["delta_ll_vs_m3"] = d3_list
            orig_df["sig_better_than_m3"] = d3_sig_list
            origin_frames.append(orig_df)

            if h == int(tgt_cfg["business_horizon"]):
                for alert_name, key in (
                    ("downgrade_to_empty_3m", "downgrade_alert"),
                    ("reactivate_to_active_3m", "reactivation_alert"),
                ):
                    acfg = tgt_cfg[key]
                    m_bin = compute_binary_alert_metrics(
                        oof_df=oof,
                        origin_states=acfg["origin_states"],
                        positive_dest_states=acfg["positive_dest_states"],
                        target_col=f"target_state_{h}m",
                        id_col=id_col,
                    )
                    sub_mask = oof["origin_state"].isin(acfg["origin_states"]).to_numpy()
                    y_bin = (
                        oof.loc[sub_mask, f"target_state_{h}m"]
                        .isin(acfg["positive_dest_states"])
                        .astype(float)
                        .to_numpy()
                    )
                    p_cols = [f"prob_{st}" for st in acfg["positive_dest_states"]]
                    b_cur = (oof.loc[sub_mask, p_cols].sum(axis=1).to_numpy() - y_bin) ** 2
                    b_m2 = (oof_m2.loc[sub_mask, p_cols].sum(axis=1).to_numpy() - y_bin) ** 2
                    b_m3 = (oof_m3.loc[sub_mask, p_cols].sum(axis=1).to_numpy() - y_bin) ** 2
                    sub_ent = oof.loc[sub_mask, id_col].to_numpy()
                    db2 = paired_cluster_bootstrap_diff(
                        b_cur, b_m2, sub_ent, n_resamples=n_boot, ci_level=ci_level, seed=seed
                    )
                    db3 = paired_cluster_bootstrap_diff(
                        b_cur, b_m3, sub_ent, n_resamples=n_boot, ci_level=ci_level, seed=seed
                    )
                    alert_rows.append(
                        {
                            "model": m_name,
                            "task": alert_name,
                            **m_bin,
                            "delta_brier_vs_m2": db2["delta_mean"],
                            "delta_brier_vs_m2_ci_low": db2["ci_low"],
                            "delta_brier_vs_m2_ci_high": db2["ci_high"],
                            "sig_brier_better_m2": db2["significantly_better"],
                            "delta_brier_vs_m3": db3["delta_mean"],
                            "sig_brier_better_m3": db3["significantly_better"],
                        }
                    )

        # 2) 实验一：前向增量对照（以 M2 纯内生为基准，逐块单独加入 1 个外生特征块）
        for exo_name in blk_exp_cfg["forward_incremental_blocks"]:
            cols_inc = _expand_blocks(all_blocks, [*endo_block_names, exo_name])
            res_inc = evaluate_walk_forward_model(
                model_name=f"M2_plus_{exo_name}",
                feature_panel=deep_panel,
                folds_cfg=folds_cfg,
                state_order=state_order,
                horizon=h,
                fit_predict_fn=_make_logit(cols_inc, deep_mod_cfg["m4_deepening_logit"]["c_grid"]),
                n_bootstrap=n_boot,
                bootstrap_seed=seed,
                ci_level=ci_level,
                id_col=id_col,
            )
            oof_inc = res_inc["oof_predictions"]
            d_all = paired_cluster_bootstrap_diff(
                oof_inc["log_loss_i"].to_numpy(),
                oof_m2["log_loss_i"].to_numpy(),
                ent_arr,
                n_resamples=n_boot,
                ci_level=ci_level,
                seed=seed,
            )
            s2_mask = (oof_inc["origin_state"] == "S2_存续观望").to_numpy()
            s4_mask = (oof_inc["origin_state"] == "S4_深度沉睡").to_numpy()
            d_s2 = paired_cluster_bootstrap_diff(
                oof_inc.loc[s2_mask, "log_loss_i"].to_numpy(),
                oof_m2.loc[s2_mask, "log_loss_i"].to_numpy(),
                oof_inc.loc[s2_mask, id_col].to_numpy(),
                n_resamples=n_boot,
                ci_level=ci_level,
                seed=seed,
            )
            d_s4 = paired_cluster_bootstrap_diff(
                oof_inc.loc[s4_mask, "log_loss_i"].to_numpy(),
                oof_m2.loc[s4_mask, "log_loss_i"].to_numpy(),
                oof_inc.loc[s4_mask, id_col].to_numpy(),
                n_resamples=n_boot,
                ci_level=ci_level,
                seed=seed,
            )

            row_inc: dict[str, Any] = {
                "horizon_m": h,
                "block_combo": f"M2 + {exo_name}",
                "added_block": exo_name,
                "n_features": len(cols_inc),
                "log_loss": res_inc["overall"]["log_loss"],
                "brier_score": res_inc["overall"]["brier_score"],
                "delta_ll_vs_m2": d_all["delta_mean"],
                "delta_ll_vs_m2_ci_low": d_all["ci_low"],
                "delta_ll_vs_m2_ci_high": d_all["ci_high"],
                "sig_better_than_m2": d_all["significantly_better"],
                "s2_delta_ll_vs_m2": d_s2["delta_mean"],
                "s2_sig_better_than_m2": d_s2["significantly_better"],
                "s4_delta_ll_vs_m2": d_s4["delta_mean"],
                "s4_sig_better_than_m2": d_s4["significantly_better"],
                "downgrade_pr_auc_3m": np.nan,
                "reactivation_pr_auc_3m": np.nan,
            }
            if h == int(tgt_cfg["business_horizon"]):
                dg = compute_binary_alert_metrics(
                    oof_df=oof_inc,
                    origin_states=tgt_cfg["downgrade_alert"]["origin_states"],
                    positive_dest_states=tgt_cfg["downgrade_alert"]["positive_dest_states"],
                    target_col=f"target_state_{h}m",
                    id_col=id_col,
                )
                rc = compute_binary_alert_metrics(
                    oof_df=oof_inc,
                    origin_states=tgt_cfg["reactivation_alert"]["origin_states"],
                    positive_dest_states=tgt_cfg["reactivation_alert"]["positive_dest_states"],
                    target_col=f"target_state_{h}m",
                    id_col=id_col,
                )
                row_inc["downgrade_pr_auc_3m"] = dg["pr_auc"]
                row_inc["reactivation_pr_auc_3m"] = rc["pr_auc"]
            forward_inc_rows.append(row_inc)

        # 3) 实验二：真正意义的留一剔除式消融（以 M4 全 62 维为基准，逐块移除单个特征块）
        #    注意符号定义：delta_ll_vs_full = LL(Full - block) - LL(Full)
        #    > 0 表示剔除该块导致损失显著恶化（不可替代）；< 0 表示剔除后反而变好（冗余/增噪）
        for drop_name in blk_exp_cfg["ablation_drop_blocks"]:
            keep_blocks = [b for b in all_block_names if b != drop_name]
            cols_abl = _expand_blocks(all_blocks, keep_blocks)
            res_abl = evaluate_walk_forward_model(
                model_name=f"M4_minus_{drop_name}",
                feature_panel=deep_panel,
                folds_cfg=folds_cfg,
                state_order=state_order,
                horizon=h,
                fit_predict_fn=_make_logit(cols_abl, deep_mod_cfg["m4_deepening_logit"]["c_grid"]),
                n_bootstrap=n_boot,
                bootstrap_seed=seed,
                ci_level=ci_level,
                id_col=id_col,
            )
            oof_abl = res_abl["oof_predictions"]
            d_full = paired_cluster_bootstrap_diff(
                oof_abl["log_loss_i"].to_numpy(),
                oof_m4["log_loss_i"].to_numpy(),
                ent_arr,
                n_resamples=n_boot,
                ci_level=ci_level,
                seed=seed,
            )
            s2_mask = (oof_abl["origin_state"] == "S2_存续观望").to_numpy()
            s4_mask = (oof_abl["origin_state"] == "S4_深度沉睡").to_numpy()
            d_s2 = paired_cluster_bootstrap_diff(
                oof_abl.loc[s2_mask, "log_loss_i"].to_numpy(),
                oof_m4.loc[s2_mask, "log_loss_i"].to_numpy(),
                oof_abl.loc[s2_mask, id_col].to_numpy(),
                n_resamples=n_boot,
                ci_level=ci_level,
                seed=seed,
            )
            d_s4 = paired_cluster_bootstrap_diff(
                oof_abl.loc[s4_mask, "log_loss_i"].to_numpy(),
                oof_m4.loc[s4_mask, "log_loss_i"].to_numpy(),
                oof_abl.loc[s4_mask, id_col].to_numpy(),
                n_resamples=n_boot,
                ci_level=ci_level,
                seed=seed,
            )
            ablation_rows.append(
                {
                    "horizon_m": h,
                    "ablation_combo": f"M4 Full - {drop_name}",
                    "dropped_block": drop_name,
                    "is_exogenous_block": drop_name in exo_blocks,
                    "n_features": len(cols_abl),
                    "log_loss": res_abl["overall"]["log_loss"],
                    "brier_score": res_abl["overall"]["brier_score"],
                    "delta_ll_vs_full": d_full["delta_mean"],
                    "delta_ll_vs_full_ci_low": d_full["ci_low"],
                    "delta_ll_vs_full_ci_high": d_full["ci_high"],
                    "sig_hurts_when_dropped": bool(d_full["ci_low"] > 0.0),
                    "sig_helps_when_dropped": bool(d_full["ci_high"] < 0.0),
                    "s2_delta_ll_vs_full": d_s2["delta_mean"],
                    "s4_delta_ll_vs_full": d_s4["delta_mean"],
                }
            )

        # 4) 全量样本拟合 M4 导出标准化回归系数（仅用于驱动归因解释，不参与样本外评分）
        valid_full = deep_panel[
            deep_panel[f"target_state_{h}m"].notna() & deep_panel[target_ym_col].notna()
        ].copy()
        m4_full = OriginConditionedLogitModel(
            state_order=state_order,
            feature_cols=m4_cols,
            c_grid=deep_mod_cfg["m4_deepening_logit"]["c_grid"],
            smoothing_alpha=alpha,
            random_state=seed,
        ).fit(valid_full, target_col=f"target_state_{h}m", target_ym_col=target_ym_col)
        cdf = m4_full.extract_coefficients()
        cdf["horizon_m"] = h
        cdf["feature_block"] = cdf["feature"].map(feat_to_block)
        cdf["is_exogenous"] = cdf["feature_block"].isin(exo_blocks)
        coef_frames.append(cdf)

    overall_df = pd.DataFrame(overall_rows)
    fold_df = pd.concat(fold_frames, ignore_index=True)
    origin_df = pd.concat(origin_frames, ignore_index=True)
    alerts_df = pd.DataFrame(alert_rows)
    forward_df = pd.DataFrame(forward_inc_rows)
    ablation_df = pd.DataFrame(ablation_rows)
    coef_df = pd.concat(coef_frames, ignore_index=True)

    overall_df.to_csv(tables_dir / "deepening_model_comparison_overall.csv", index=False)
    fold_df.to_csv(tables_dir / "deepening_model_comparison_by_fold.csv", index=False)
    origin_df.to_csv(tables_dir / "deepening_model_comparison_by_origin.csv", index=False)
    alerts_df.to_csv(tables_dir / "deepening_model_comparison_alerts.csv", index=False)
    forward_df.to_csv(tables_dir / "deepening_forward_incremental.csv", index=False)
    ablation_df.to_csv(tables_dir / "deepening_leave_one_block_out_ablation.csv", index=False)
    coef_df.to_csv(tables_dir / "deepening_m4_top_coefficients.csv", index=False)

    summary = {
        "config_name": deep_cfg["name"],
        "overall_comparison": overall_rows,
        "alerts_3m": alert_rows,
        "forward_incremental": forward_inc_rows,
        "leave_one_block_out_ablation": ablation_rows,
    }
    (processed_dir / "deepening_compare_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )

    print("=== 1. 主模型对比（M2/M3 纯内生 vs M4/M5 全 62 维）===")
    print(
        overall_df[
            [
                "horizon_m",
                "model",
                "n_features",
                "log_loss",
                "brier_score",
                "ece",
                "delta_ll_vs_m2",
                "sig_better_than_m2",
                "delta_ll_vs_m3",
                "sig_better_than_m3",
            ]
        ].to_string(index=False)
    )
    print("\n=== 2. 3 个月业务预警对比 ===")
    print(
        alerts_df[
            [
                "task",
                "model",
                "pr_auc",
                "auroc",
                "top20_capture_pct",
                "top20_lift",
                "brier_binary",
                "delta_brier_vs_m2",
                "sig_brier_better_m2",
            ]
        ].to_string(index=False)
    )
    print("\n=== 3. 前向增量对照（M2 + 单外生块）===")
    print(
        forward_df[
            [
                "horizon_m",
                "block_combo",
                "log_loss",
                "delta_ll_vs_m2",
                "sig_better_than_m2",
                "s2_delta_ll_vs_m2",
                "s4_delta_ll_vs_m2",
                "downgrade_pr_auc_3m",
                "reactivation_pr_auc_3m",
            ]
        ].to_string(index=False)
    )
    print("\n=== 4. 留一剔除式消融（M4 Full - 单块；正值=不可替代，负值=冗余增噪）===")
    print(
        ablation_df[
            [
                "horizon_m",
                "ablation_combo",
                "log_loss",
                "delta_ll_vs_full",
                "sig_hurts_when_dropped",
                "sig_helps_when_dropped",
                "s2_delta_ll_vs_full",
                "s4_delta_ll_vs_full",
            ]
        ].to_string(index=False)
    )
    return summary


def run_deepening_rollover(config_path: Path | str = DEFAULT_DEEPENING_CONFIG) -> dict[str, Any]:
    """阶段 C：合约到期/敲出 30/60/90 天续作机制专项分析与 2025–2026 年 S2 加速退出归因。"""
    deep_cfg = load_yaml_config(config_path)
    adv_cfg = load_yaml_config(deep_cfg["advanced_config"])
    base_cfg = load_yaml_config(deep_cfg["baseline_config"])

    out_cfg = deep_cfg["outputs"]
    val_cfg = adv_cfg["validation"]
    roll_cfg = deep_cfg["rollover"]
    processed_dir = _resolve_dir(out_cfg["processed_dir"])
    tables_dir = _resolve_dir(out_cfg["tables_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    entity_level = base_cfg["data"]["entity_level"]
    id_col = "entity_id" if entity_level == "account" else "manager_id"
    horizons = sorted(int(h) for h in roll_cfg["horizons_days"])
    n_boot = int(val_cfg["bootstrap_resamples"])
    seed = int(val_cfg["bootstrap_seed"])
    ci_level = float(val_cfg["ci_level"])

    clean_out = (
        INTERIM_DATA_DIR / "cleaned"
        if processed_dir.resolve() == PROCESSED_DATA_DIR.resolve()
        else None
    )
    cleaned = clean_raw_dataset(output_dir=clean_out)
    market_daily = load_raw_csv("market_daily")

    # 1) 合约了结事件续作宽表与两张分层汇总表
    event_panel = build_rollover_event_panel(
        cleaned=cleaned,
        market_daily=market_daily,
        deep_cfg=deep_cfg,
        baseline_cfg=base_cfg,
    )
    mech_df, seg_df = summarize_rollover_tables(
        event_panel=event_panel,
        horizons=horizons,
        id_col=id_col,
        n_bootstrap=n_boot,
        ci_level=ci_level,
        seed=seed,
    )

    # 2) 2025–2026 年 S2 加速退出归因与 Kitagawa 精确结构分解
    deep_panel_path = processed_dir / "client_monthly_deepening_features.csv"
    if deep_panel_path.exists():
        deep_panel = pd.read_csv(deep_panel_path)
    else:
        deep_panel, _, _, _, _ = _prepare_deepening_panel(deep_cfg, adv_cfg, base_cfg)

    s2_yearly_df, s2_kitagawa_df = analyze_s2_yearly_drift(
        deep_feature_panel=deep_panel,
        id_col=id_col,
        n_bootstrap=n_boot,
        ci_level=ci_level,
        seed=seed,
    )

    event_panel.to_csv(processed_dir / "rollover_event_panel.csv", index=False)
    mech_df.to_csv(tables_dir / "deepening_rollover_by_mechanism.csv", index=False)
    seg_df.to_csv(tables_dir / "deepening_rollover_by_exogenous_and_segment.csv", index=False)
    s2_yearly_df.to_csv(tables_dir / "deepening_s2_drift_attribution.csv", index=False)
    s2_kitagawa_df.to_csv(tables_dir / "deepening_s2_kitagawa_decomposition.csv", index=False)

    summary = {
        "config_name": deep_cfg["name"],
        "total_exit_events": len(event_panel),
        "unique_exit_entities": int(event_panel[id_col].nunique()),
        "obs_end_date": str(pd.to_datetime(event_panel["obs_end_date"].iloc[0]).date()),
        "valid_events_by_horizon": {
            f"{h}d": int(event_panel[f"valid_window_{h}d"].sum()) for h in horizons
        },
        "overall_rollover": mech_df[mech_df["dimension"] == "overall"].to_dict(orient="records"),
        "s2_yearly_drift": s2_yearly_df.to_dict(orient="records"),
        "s2_kitagawa_totals": s2_kitagawa_df[s2_kitagawa_df["stratum"] == "合计(TOTAL)"].to_dict(
            orient="records"
        ),
    }
    (processed_dir / "deepening_rollover_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )

    print("=== 1. 合约了结后 30/60/90 天续作率（全样本 / 了结机制 / 清仓口径）===")
    print(
        mech_df[
            [
                "dimension",
                "stratum",
                "horizon_days",
                "n_events",
                "n_entities",
                "rollover_any_rate",
                "rollover_any_ci_low",
                "rollover_any_ci_high",
                "rollover_same_product_rate",
                "t0_same_day_rate",
                "median_days_to_rollover_max_h",
            ]
        ].to_string(index=False)
    )
    print("\n=== 2. 90 天续作率按外生冲击 / 产品 / 客户类型 / 年度分层 ===")
    seg90 = seg_df[seg_df["horizon_days"] == max(horizons)]
    print(
        seg90[
            [
                "dimension",
                "stratum",
                "n_events",
                "n_entities",
                "rollover_any_rate",
                "rollover_any_ci_low",
                "rollover_any_ci_high",
                "rollover_same_product_rate",
                "median_days_to_rollover_max_h",
            ]
        ].to_string(index=False)
    )
    print("\n=== 3. S2 逐年退出动态与退出通道拆分 ===")
    print(
        s2_yearly_df[
            [
                "period",
                "n_rows",
                "n_entities",
                "s2_to_s1_rate",
                "s2_to_s2_rate",
                "s2_to_s3_rate",
                "exit_share_pure_ko",
                "exit_share_pure_mat",
                "exit_share_pure_et",
                "share_single_contract",
                "share_has_ki_live",
                "share_all_mature_3m",
            ]
        ].to_string(index=False)
    )
    print("\n=== 4. Kitagawa 精确结构分解（2025/2026 vs 2022–2024 均值基准）===")
    print(
        s2_kitagawa_df[s2_kitagawa_df["stratum"] == "合计(TOTAL)"][
            [
                "comparison",
                "decomposition_scheme",
                "rate_base",
                "rate_comp",
                "rate_delta",
                "composition_effect",
                "rate_effect",
                "total_effect",
            ]
        ].to_string(index=False)
    )
    return summary


def _load_oof_3m(processed_dir: Path, primary_name: str, fallback_name: str | None = None) -> pd.DataFrame:
    p1 = processed_dir / f"oof_{primary_name}_3m.csv"
    if p1.exists():
        return pd.read_csv(p1)
    if fallback_name is not None:
        p2 = processed_dir / f"oof_{fallback_name}_3m.csv"
        if p2.exists():
            return pd.read_csv(p2)
    raise FileNotFoundError(f"未找到样本外预测文件：{p1}（请先运行 --stage compare）")


def run_deepening_plot(config_path: Path | str = DEFAULT_DEEPENING_CONFIG) -> dict[str, Any]:
    """阶段 D：绘制 4 张高可解释性深化主图（fig10～fig13）并导出匿名外生案例溯源表。"""
    deep_cfg = load_yaml_config(config_path)
    base_cfg = load_yaml_config(deep_cfg["baseline_config"])
    out_cfg = deep_cfg["outputs"]

    processed_dir = _resolve_dir(out_cfg["processed_dir"])
    tables_dir = _resolve_dir(out_cfg["tables_dir"])
    figures_dir = _resolve_dir(out_cfg["figures_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)

    id_col = "entity_id" if base_cfg["data"]["entity_level"] == "account" else "manager_id"

    overall_df = pd.read_csv(tables_dir / "deepening_model_comparison_overall.csv")
    origin_df = pd.read_csv(tables_dir / "deepening_model_comparison_by_origin.csv")
    alerts_df = pd.read_csv(tables_dir / "deepening_model_comparison_alerts.csv")
    forward_df = pd.read_csv(tables_dir / "deepening_forward_incremental.csv")
    ablation_df = pd.read_csv(tables_dir / "deepening_leave_one_block_out_ablation.csv")
    mech_df = pd.read_csv(tables_dir / "deepening_rollover_by_mechanism.csv")
    seg_df = pd.read_csv(tables_dir / "deepening_rollover_by_exogenous_and_segment.csv")
    s2_yearly_df = pd.read_csv(tables_dir / "deepening_s2_drift_attribution.csv")
    s2_kitagawa_df = pd.read_csv(tables_dir / "deepening_s2_kitagawa_decomposition.csv")
    deep_panel = pd.read_csv(processed_dir / "client_monthly_deepening_features.csv")

    oof_m2 = _load_oof_3m(processed_dir, "M2_endogenous_logit", "M2_behavioral_logit")
    oof_m3 = _load_oof_3m(processed_dir, "M3_endogenous_gbdt", "M3_gbdt_calibrated")
    oof_m4 = _load_oof_3m(processed_dir, "M4_deepening_logit")
    oof_m5 = _load_oof_3m(processed_dir, "M5_deepening_gbdt")

    fig10 = figures_dir / "fig10_deepening_model_and_blocks.png"
    fig11 = figures_dir / "fig11_deepening_reactivation_and_drivers.png"
    fig12 = figures_dir / "fig12_deepening_rollover_and_s2_drift.png"
    fig13 = figures_dir / "fig13_deepening_exogenous_cases.png"

    plot_deepening_model_and_blocks(overall_df, origin_df, forward_df, ablation_df, fig10)
    plot_deepening_reactivation_and_drivers(
        oof_by_model_3m={
            "M2_endogenous_logit": oof_m2,
            "M3_endogenous_gbdt": oof_m3,
            "M4_deepening_logit": oof_m4,
            "M5_deepening_gbdt": oof_m5,
        },
        deep_feature_panel=deep_panel,
        alerts_df=alerts_df,
        output_path=fig11,
        id_col=id_col,
    )
    plot_rollover_and_s2_drift(mech_df, seg_df, s2_yearly_df, s2_kitagawa_df, fig12)

    cases = select_deepening_exogenous_cases(oof_m2, oof_m4, oof_m5, deep_panel, id_col=id_col)
    case_audit_df = plot_deepening_exogenous_cases(cases, fig13)
    case_audit_path = processed_dir / "deepening_exogenous_cases.csv"
    case_audit_df.to_csv(case_audit_path, index=False)

    summary = {
        "figures": [str(fig10), str(fig11), str(fig12), str(fig13)],
        "cases": [
            {"case_code": c["case_code"], "role": c["role"], "entity_id": c["entity_id"], "trigger_ym": c["trigger_ym"]}
            for c in cases
        ],
        "case_audit_csv": str(case_audit_path),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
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
        choices=["prep", "compare", "rollover", "plot", "full"],
        help="执行阶段：prep/compare/rollover/plot/full",
    )
    args = parser.parse_args()
    if args.stage == "prep":
        run_deepening_prep(args.config)
    elif args.stage == "compare":
        run_deepening_compare(args.config)
    elif args.stage == "rollover":
        run_deepening_rollover(args.config)
    elif args.stage == "plot":
        run_deepening_plot(args.config)
    elif args.stage == "full":
        run_deepening_prep(args.config)
        run_deepening_compare(args.config, reuse_prepared_panel=True)
        run_deepening_rollover(args.config)
        run_deepening_plot(args.config)


if __name__ == "__main__":
    main()
