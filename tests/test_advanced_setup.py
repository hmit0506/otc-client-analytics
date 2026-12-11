"""第 2 周特征工程零泄露、滚动时间切分边界与 M0 基准不变量单元测试。"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from otc_client_analytics.config import CONFIGS_DIR, DEFAULT_BASELINE_CONFIG, load_yaml_config
from otc_client_analytics.data.cleaning import clean_raw_dataset
from otc_client_analytics.data.panel import build_monthly_behavior_panel
from otc_client_analytics.models.evaluation import (
    MarkovTransitionBaseline,
    evaluate_walk_forward_model,
    generate_walk_forward_splits,
    paired_cluster_bootstrap_diff,
)
from otc_client_analytics.models.features import (
    build_advanced_feature_panel,
    summarize_feature_health,
)
from otc_client_analytics.states.definitions import assign_states, get_state_order


def test_advanced_features_health_and_bounds(tmp_path) -> None:
    adv_cfg = load_yaml_config(CONFIGS_DIR / "advanced.yaml")
    base_cfg = load_yaml_config(DEFAULT_BASELINE_CONFIG)
    cleaned = clean_raw_dataset(output_dir=tmp_path / "cleaned")
    panel = build_monthly_behavior_panel(cleaned, entity_level="account", fx_mode="valuation_date")
    st_panel = assign_states(panel, base_cfg["states"])

    feat = build_advanced_feature_panel(cleaned, st_panel, base_cfg, horizons=(1, 3))
    health = summarize_feature_health(feat, adv_cfg["feature_blocks"])

    assert int(health["null_count"].sum()) == 0
    assert int(health["inf_count"].sum()) == 0
    assert not any("snapshot" in c or "business_permission" in c for c in feat.columns)

    for share_col in (
        "maturing_notional_share_1m",
        "maturing_notional_share_3m",
        "maturing_contract_share_3m",
        "ki_live_notional_share",
        "notional_vs_hist_peak_ratio",
        "structured_product_share_12m",
        "swap_product_share_12m",
        "option_product_share_12m",
    ):
        assert (feat[share_col] >= -1e-9).all()
        assert (feat[share_col] <= 1.0 + 1e-9).all()

    assert (feat["maturing_notional_share_1m"] <= feat["maturing_notional_share_3m"] + 1e-9).all()


def test_strict_causality_under_future_truncation(tmp_path) -> None:
    """核心防泄露测试：截断 2024-06-30 之后全部未来交易与事件，历史特征必须逐行完全一致。"""
    adv_cfg = load_yaml_config(CONFIGS_DIR / "advanced.yaml")
    base_cfg = load_yaml_config(DEFAULT_BASELINE_CONFIG)
    cleaned = clean_raw_dataset(output_dir=tmp_path / "cleaned")

    panel_full = build_monthly_behavior_panel(cleaned, entity_level="account", fx_mode="valuation_date")
    st_full = assign_states(panel_full, base_cfg["states"])
    feat_full = build_advanced_feature_panel(cleaned, st_full, base_cfg, horizons=(1, 3))

    cutoff = pd.Timestamp("2024-06-30")
    cleaned_trunc = replace(
        cleaned,
        trades_clean=cleaned.trades_clean[cleaned.trades_clean["trade_date"] <= cutoff].copy(),
        lifecycle_events_clean=cleaned.lifecycle_events_clean[
            cleaned.lifecycle_events_clean["event_date"] <= cutoff
        ].copy(),
    )
    panel_tr = build_monthly_behavior_panel(cleaned_trunc, entity_level="account", fx_mode="valuation_date")
    st_tr = assign_states(panel_tr, base_cfg["states"])
    feat_tr = build_advanced_feature_panel(cleaned_trunc, st_tr, base_cfg, horizons=(1, 3))

    a = feat_full[feat_full["ym"] <= "2024-06"].sort_values(["entity_id", "ym"]).reset_index(drop=True)
    b = feat_tr[feat_tr["ym"] <= "2024-06"].sort_values(["entity_id", "ym"]).reset_index(drop=True)
    assert len(a) == len(b)

    all_feature_cols = [c for cols in adv_cfg["feature_blocks"].values() for c in cols]
    for col in all_feature_cols:
        np.testing.assert_allclose(
            a[col].to_numpy(dtype=float),
            b[col].to_numpy(dtype=float),
            rtol=1e-7,
            atol=1e-7,
            err_msg=f"特征 {col} 存在未来信息泄露！",
        )


def test_walk_forward_splits_and_m0_invariants(tmp_path) -> None:
    adv_cfg = load_yaml_config(CONFIGS_DIR / "advanced.yaml")
    base_cfg = load_yaml_config(DEFAULT_BASELINE_CONFIG)
    cleaned = clean_raw_dataset(output_dir=tmp_path / "cleaned")
    panel = build_monthly_behavior_panel(cleaned, entity_level="account", fx_mode="valuation_date")
    st_panel = assign_states(panel, base_cfg["states"])
    feat = build_advanced_feature_panel(cleaned, st_panel, base_cfg, horizons=(1, 3))

    state_order = get_state_order(base_cfg["states"]["scheme"])
    folds_cfg = adv_cfg["validation"]["folds"]

    for h in (1, 3):
        splits = generate_walk_forward_splits(feat, folds_cfg, horizon=h)
        assert len(splits) == 5
        all_test_yms: set[str] = set()
        for f in splits:
            t_col = f"target_ym_{h}m"
            assert f.train_df[t_col].max() <= f.train_target_end_ym
            assert f.test_df[t_col].min() >= f.test_target_start_ym
            assert f.test_df[t_col].max() <= f.test_target_end_ym
            assert f.train_df[t_col].max() < f.test_df[t_col].min()
            all_test_yms.update(f.test_df[t_col].unique())
        # 2024-07 至 2026-09 共 27 个样本外目标月全部覆盖
        assert len(all_test_yms) == 27

        def _m0_fn(tr: pd.DataFrame, te: pd.DataFrame, target_col: str) -> np.ndarray:
            m = MarkovTransitionBaseline(state_order=state_order, smoothing_alpha=0.001)
            m.fit(tr, target_col=target_col)
            return m.predict_proba(te)

        res = evaluate_walk_forward_model(
            model_name="M0",
            feature_panel=feat,
            folds_cfg=folds_cfg,
            state_order=state_order,
            horizon=h,
            fit_predict_fn=_m0_fn,
            n_bootstrap=200,
        )
        oof = res["oof_predictions"]
        prob_cols = [f"prob_{s}" for s in state_order]
        p_mat = oof[prob_cols].to_numpy(dtype=float)
        np.testing.assert_allclose(p_mat.sum(axis=1), 1.0, atol=1e-9)
        assert (p_mat > 0.0).all() and (p_mat <= 1.0).all()

        self_diff = paired_cluster_bootstrap_diff(
            oof["log_loss_i"].to_numpy(),
            oof["log_loss_i"].to_numpy(),
            oof["entity_id"].to_numpy(),
            n_resamples=100,
        )
        assert self_diff["delta_mean"] == 0.0
        assert not self_diff["significantly_better"]
