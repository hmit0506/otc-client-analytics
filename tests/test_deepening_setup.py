"""第 3 周深化版：外生协变量健康性、AUM 缺失与零值隔离及未来截断因果防泄露单元测试。"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from otc_client_analytics.config import (
    CONFIGS_DIR,
    DEFAULT_BASELINE_CONFIG,
    REPORTS_DIR,
    load_yaml_config,
)
from otc_client_analytics.data.cleaning import clean_raw_dataset
from otc_client_analytics.data.loader import load_raw_csv
from otc_client_analytics.data.panel import build_monthly_behavior_panel
from otc_client_analytics.models.classifiers import (
    CalibratedGBDTTransitionModel,
    OriginConditionedLogitModel,
)
from otc_client_analytics.models.evaluation import generate_walk_forward_splits
from otc_client_analytics.models.exogenous_features import build_deepening_feature_panel
from otc_client_analytics.models.features import (
    build_advanced_feature_panel,
    summarize_feature_health,
)
from otc_client_analytics.models.rollover import (
    analyze_s2_yearly_drift,
    build_rollover_event_panel,
)
from otc_client_analytics.states.definitions import assign_states, get_state_order


def test_deepening_exogenous_health_and_bounds(tmp_path) -> None:
    deep_cfg = load_yaml_config(CONFIGS_DIR / "deepening.yaml")
    adv_cfg = load_yaml_config(CONFIGS_DIR / "advanced.yaml")
    base_cfg = load_yaml_config(DEFAULT_BASELINE_CONFIG)

    cleaned = clean_raw_dataset(output_dir=tmp_path / "cleaned")
    market_daily = load_raw_csv("market_daily")
    panel = build_monthly_behavior_panel(cleaned, entity_level="account", fx_mode="valuation_date")
    st_panel = assign_states(panel, base_cfg["states"])
    adv_feat = build_advanced_feature_panel(cleaned, st_panel, base_cfg, horizons=(1, 3))
    deep_feat = build_deepening_feature_panel(cleaned, adv_feat, market_daily, base_cfg)

    all_blocks = {**adv_cfg["feature_blocks"], **deep_cfg["exogenous_feature_blocks"]}
    health = summarize_feature_health(deep_feat, all_blocks)

    assert len(health) == 62
    assert int(health["null_count"].sum()) == 0
    assert int(health["inf_count"].sum()) == 0
    assert not any("snapshot" in c or "business_permission" in c for c in deep_feat.columns)

    # 严格核查季末 AUM 的窗口边界与 NaN（缺失）vs 0.0（归零）互斥性
    pre_win = deep_feat[deep_feat["aum_window_active"] == 0.0]
    in_win = deep_feat[deep_feat["aum_window_active"] == 1.0]
    assert (pre_win["aum_is_missing"] == 0.0).all()
    assert (pre_win["aum_is_zero"] == 0.0).all()
    assert (pre_win["log_aum_yi_filled"] == 0.0).all()
    assert (pre_win["aum_qoq_log_change"] == 0.0).all()

    assert ((in_win["aum_is_missing"] == 1.0) & (in_win["aum_is_zero"] == 1.0)).sum() == 0
    assert (in_win["aum_is_missing"] == 1.0).sum() > 0
    assert (in_win["aum_is_zero"] == 1.0).sum() > 0
    zero_rows = in_win[in_win["aum_is_zero"] == 1.0]
    assert (zero_rows["log_aum_yi_filled"] == 0.0).all()
    pos_rows = in_win[(in_win["aum_is_missing"] == 0.0) & (in_win["aum_is_zero"] == 0.0)]
    assert (pos_rows["log_aum_yi_filled"] > 0.0).all()

    # 数值边界与逻辑一致性核查
    assert deep_feat["rating_score_t"].between(1.0, 4.0).all()
    assert (deep_feat["manager_open_accounts_t"] >= 1.0).all()
    assert (deep_feat["mkt_eq_drawdown_12m"] <= 1e-9).all()
    assert (deep_feat["client_mkt_drawdown_12m"] <= 1e-9).all()
    assert (deep_feat["mkt_eq_vol_3m"] > 0.0).all()
    assert (deep_feat["client_mkt_vol_3m"] > 0.0).all()

    strat_sum = (
        deep_feat["is_quant_or_neutral_strategy"]
        + deep_feat["is_cta_or_multi_strategy"]
        + deep_feat["is_discretionary_long_strategy"]
    )
    assert (strat_sum <= deep_feat["is_private_fund"]).all()


def test_deepening_strict_causality_under_future_truncation(tmp_path) -> None:
    """核心防泄露测试：截断 2024-06-30 之后全部交易、事件、评级、季末 AUM、开户与行情数据，历史 62 维特征须逐行一致。"""
    deep_cfg = load_yaml_config(CONFIGS_DIR / "deepening.yaml")
    adv_cfg = load_yaml_config(CONFIGS_DIR / "advanced.yaml")
    base_cfg = load_yaml_config(DEFAULT_BASELINE_CONFIG)

    cleaned = clean_raw_dataset(output_dir=tmp_path / "cleaned")
    market_daily = load_raw_csv("market_daily")

    panel_full = build_monthly_behavior_panel(cleaned, entity_level="account", fx_mode="valuation_date")
    st_full = assign_states(panel_full, base_cfg["states"])
    adv_full = build_advanced_feature_panel(cleaned, st_full, base_cfg, horizons=(1, 3))
    deep_full = build_deepening_feature_panel(cleaned, adv_full, market_daily, base_cfg)

    cutoff = pd.Timestamp("2024-06-30")
    acc_trunc = cleaned.accounts_clean[
        pd.to_datetime(cleaned.accounts_clean["entity_open_date"]) <= cutoff
    ].copy()
    valid_entities = set(acc_trunc["entity_id"].astype(str))
    cleaned_trunc = replace(
        cleaned,
        accounts_clean=acc_trunc,
        trades_clean=cleaned.trades_clean[
            (cleaned.trades_clean["trade_date"] <= cutoff)
            & (cleaned.trades_clean["entity_id"].astype(str).isin(valid_entities))
        ].copy(),
        lifecycle_events_clean=cleaned.lifecycle_events_clean[
            (cleaned.lifecycle_events_clean["event_date"] <= cutoff)
            & (cleaned.lifecycle_events_clean["entity_id"].astype(str).isin(valid_entities))
        ].copy(),
        rating_history_clean=cleaned.rating_history_clean[
            (pd.to_datetime(cleaned.rating_history_clean["effective_date"]) <= cutoff)
            & (cleaned.rating_history_clean["entity_id"].astype(str).isin(valid_entities))
        ].copy(),
        quarterly_profile_clean=cleaned.quarterly_profile_clean[
            (pd.to_datetime(cleaned.quarterly_profile_clean["as_of_date"]) <= cutoff)
            & (cleaned.quarterly_profile_clean["entity_id"].astype(str).isin(valid_entities))
        ].copy(),
    )
    market_trunc = market_daily[market_daily["date"] <= cutoff].copy()

    panel_tr = build_monthly_behavior_panel(cleaned_trunc, entity_level="account", fx_mode="valuation_date")
    st_tr = assign_states(panel_tr, base_cfg["states"])
    adv_tr = build_advanced_feature_panel(cleaned_trunc, st_tr, base_cfg, horizons=(1, 3))
    deep_tr = build_deepening_feature_panel(cleaned_trunc, adv_tr, market_trunc, base_cfg)

    a = deep_full[deep_full["ym"] <= "2024-06"].sort_values(["entity_id", "ym"]).reset_index(drop=True)
    b = deep_tr[deep_tr["ym"] <= "2024-06"].sort_values(["entity_id", "ym"]).reset_index(drop=True)
    assert len(a) == len(b)

    all_cols = [
        c
        for cols in (*adv_cfg["feature_blocks"].values(), *deep_cfg["exogenous_feature_blocks"].values())
        for c in cols
    ]
    assert len(all_cols) == 62
    for col in all_cols:
        np.testing.assert_allclose(
            a[col].to_numpy(dtype=float),
            b[col].to_numpy(dtype=float),
            rtol=1e-7,
            atol=1e-7,
            err_msg=f"深化版特征 {col} 存在未来信息泄露！",
        )


def test_deepening_m4_m5_reproducibility_and_compare_invariants(tmp_path) -> None:
    """验证 M4/M5 固定种子可复现性，以及深化版与进阶版 M2 基准的严格一致性和双视角实验表结构。"""
    deep_cfg = load_yaml_config(CONFIGS_DIR / "deepening.yaml")
    adv_cfg = load_yaml_config(CONFIGS_DIR / "advanced.yaml")
    base_cfg = load_yaml_config(DEFAULT_BASELINE_CONFIG)

    cleaned = clean_raw_dataset(output_dir=tmp_path / "cleaned")
    market_daily = load_raw_csv("market_daily")
    panel = build_monthly_behavior_panel(cleaned, entity_level="account", fx_mode="valuation_date")
    st_panel = assign_states(panel, base_cfg["states"])
    adv_feat = build_advanced_feature_panel(cleaned, st_panel, base_cfg, horizons=(1, 3))
    deep_feat = build_deepening_feature_panel(cleaned, adv_feat, market_daily, base_cfg)

    state_order = get_state_order(base_cfg["states"]["scheme"])
    splits = generate_walk_forward_splits(deep_feat, adv_cfg["validation"]["folds"], horizon=3)
    fold = splits[0]
    all_cols = [
        c
        for cols in (*adv_cfg["feature_blocks"].values(), *deep_cfg["exogenous_feature_blocks"].values())
        for c in cols
    ]

    m4_a = OriginConditionedLogitModel(
        state_order=state_order, feature_cols=all_cols, c_grid=[0.05, 0.5], random_state=42
    ).fit(fold.train_df, target_col="target_state_3m", target_ym_col="target_ym_3m")
    m4_b = OriginConditionedLogitModel(
        state_order=state_order, feature_cols=all_cols, c_grid=[0.05, 0.5], random_state=42
    ).fit(fold.train_df, target_col="target_state_3m", target_ym_col="target_ym_3m")
    p4_a = m4_a.predict_proba(fold.test_df)
    p4_b = m4_b.predict_proba(fold.test_df)
    np.testing.assert_allclose(p4_a, p4_b, atol=1e-12)
    np.testing.assert_allclose(p4_a.sum(axis=1), 1.0, atol=1e-9)

    m5_a = CalibratedGBDTTransitionModel(
        state_order=state_order, feature_cols=all_cols, max_iter=30, random_state=42
    ).fit(fold.train_df, target_col="target_state_3m", target_ym_col="target_ym_3m")
    m5_b = CalibratedGBDTTransitionModel(
        state_order=state_order, feature_cols=all_cols, max_iter=30, random_state=42
    ).fit(fold.train_df, target_col="target_state_3m", target_ym_col="target_ym_3m")
    p5_a = m5_a.predict_proba(fold.test_df)
    p5_b = m5_b.predict_proba(fold.test_df)
    np.testing.assert_allclose(p5_a, p5_b, atol=1e-12)
    np.testing.assert_allclose(p5_a.sum(axis=1), 1.0, atol=1e-9)

    # 校验深化版阶段 B 产物与第 2 周 M2 基准同口径严格一致
    tables_dir = REPORTS_DIR / "tables"
    deep_ov = pd.read_csv(tables_dir / "deepening_model_comparison_overall.csv")
    adv_ov = pd.read_csv(tables_dir / "advanced_model_comparison_overall.csv")
    for h in (1, 3):
        ll_deep_m2 = float(
            deep_ov[(deep_ov["model"] == "M2_endogenous_logit") & (deep_ov["horizon_m"] == h)]["log_loss"].iloc[0]
        )
        ll_adv_m2 = float(
            adv_ov[(adv_ov["model"] == "M2_behavioral_logit") & (adv_ov["horizon_m"] == h)]["log_loss"].iloc[0]
        )
        np.testing.assert_allclose(ll_deep_m2, ll_adv_m2, atol=1e-6)

    fwd = pd.read_csv(tables_dir / "deepening_forward_incremental.csv")
    abl = pd.read_csv(tables_dir / "deepening_leave_one_block_out_ablation.csv")
    assert len(fwd) == 6  # 3 exogenous blocks x 2 horizons
    assert len(abl) == 14  # 7 dropped blocks x 2 horizons
    assert set(fwd["added_block"]) == {"client_profile", "rating_and_aum", "market_regime"}
    assert "maturity_schedule" in set(abl["dropped_block"])


def test_deepening_rollover_censoring_and_causality(tmp_path) -> None:
    """验证阶段 C 续作分析的右删失过滤、单调性约束及 2024-06-30 未来截断零泄露因果性。"""
    deep_cfg = load_yaml_config(CONFIGS_DIR / "deepening.yaml")
    base_cfg = load_yaml_config(DEFAULT_BASELINE_CONFIG)

    cleaned = clean_raw_dataset(output_dir=tmp_path / "cleaned")
    market_daily = load_raw_csv("market_daily")

    ev_full = build_rollover_event_panel(cleaned, market_daily, deep_cfg, base_cfg)
    assert len(ev_full) == 7691
    assert ev_full["trade_id"].nunique() == len(ev_full)

    obs_end = pd.to_datetime(ev_full["obs_end_date"].iloc[0])
    for h in (30, 60, 90):
        expected_valid = (pd.to_datetime(ev_full["exit_date"]) + pd.Timedelta(days=h)) <= obs_end
        assert (ev_full[f"valid_window_{h}d"] == expected_valid).all()
        assert ev_full.loc[expected_valid, f"rollover_any_{h}d"].notna().all()
        assert ev_full.loc[~expected_valid, f"rollover_any_{h}d"].isna().all()
        # 严格子集单调性：T+1..h <= T+0..h，同产品 <= 全口径
        v_mask = expected_valid
        assert (ev_full.loc[v_mask, f"rollover_strict_after_{h}d"] <= ev_full.loc[v_mask, f"rollover_any_{h}d"]).all()
        p_mask = v_mask & ev_full[f"rollover_same_product_{h}d"].notna()
        assert (ev_full.loc[p_mask, f"rollover_same_product_{h}d"] <= ev_full.loc[p_mask, f"rollover_any_{h}d"]).all()

    v90 = ev_full["valid_window_90d"]
    assert (ev_full.loc[v90, "rollover_any_30d"] <= ev_full.loc[v90, "rollover_any_60d"]).all()
    assert (ev_full.loc[v90, "rollover_any_60d"] <= ev_full.loc[v90, "rollover_any_90d"]).all()

    # 未来截断防泄露测试：截断 2024-06-30 之后全部原始清洗表与行情
    cutoff = pd.Timestamp("2024-06-30")
    acc_trunc = cleaned.accounts_clean[
        pd.to_datetime(cleaned.accounts_clean["entity_open_date"]) <= cutoff
    ].copy()
    valid_entities = set(acc_trunc["entity_id"].astype(str))
    cleaned_trunc = replace(
        cleaned,
        accounts_clean=acc_trunc,
        trades_clean=cleaned.trades_clean[
            (cleaned.trades_clean["trade_date"] <= cutoff)
            & (cleaned.trades_clean["entity_id"].astype(str).isin(valid_entities))
        ].copy(),
        lifecycle_events_clean=cleaned.lifecycle_events_clean[
            (cleaned.lifecycle_events_clean["event_date"] <= cutoff)
            & (cleaned.lifecycle_events_clean["entity_id"].astype(str).isin(valid_entities))
        ].copy(),
        rating_history_clean=cleaned.rating_history_clean[
            (pd.to_datetime(cleaned.rating_history_clean["effective_date"]) <= cutoff)
            & (cleaned.rating_history_clean["entity_id"].astype(str).isin(valid_entities))
        ].copy(),
        quarterly_profile_clean=cleaned.quarterly_profile_clean[
            (pd.to_datetime(cleaned.quarterly_profile_clean["as_of_date"]) <= cutoff)
            & (cleaned.quarterly_profile_clean["entity_id"].astype(str).isin(valid_entities))
        ].copy(),
    )
    market_trunc = market_daily[market_daily["date"] <= cutoff].copy()
    ev_trunc = build_rollover_event_panel(cleaned_trunc, market_trunc, deep_cfg, base_cfg)

    a = ev_full[pd.to_datetime(ev_full["exit_date"]) <= cutoff].sort_values("trade_id").reset_index(drop=True)
    b = ev_trunc.sort_values("trade_id").reset_index(drop=True)
    assert len(a) == len(b)
    for col in (
        "exit_mechanism",
        "is_book_emptying_exit",
        "aum_regime_at_exit",
        "rating_regime_at_exit",
        "market_drawdown_at_exit",
    ):
        assert (a[col].astype(str) == b[col].astype(str)).all(), f"续作背景列 {col} 存在未来信息泄露！"

    for h in (30, 60, 90):
        m_valid = b[f"valid_window_{h}d"].to_numpy()
        np.testing.assert_allclose(
            a.loc[m_valid, f"rollover_any_{h}d"].to_numpy(),
            b.loc[m_valid, f"rollover_any_{h}d"].to_numpy(),
            atol=1e-12,
        )


def test_deepening_s2_drift_and_kitagawa_identity(tmp_path) -> None:
    """验证 S2 退出通道加和恒等与 Kitagawa 精确结构分解零残差及空单元格处理。"""
    base_cfg = load_yaml_config(DEFAULT_BASELINE_CONFIG)
    cleaned = clean_raw_dataset(output_dir=tmp_path / "cleaned")
    market_daily = load_raw_csv("market_daily")
    panel = build_monthly_behavior_panel(cleaned, entity_level="account", fx_mode="valuation_date")
    st_panel = assign_states(panel, base_cfg["states"])
    adv_feat = build_advanced_feature_panel(cleaned, st_panel, base_cfg, horizons=(1, 3))
    deep_feat = build_deepening_feature_panel(cleaned, adv_feat, market_daily, base_cfg)

    yearly_df, kitagawa_df = analyze_s2_yearly_drift(deep_feat, id_col="entity_id", n_bootstrap=200, seed=42)
    # 退出通道严格互斥且加和等于 s2_to_s3_rate
    ch_sum = (
        yearly_df["exit_share_pure_ko"]
        + yearly_df["exit_share_pure_mat"]
        + yearly_df["exit_share_pure_et"]
        + yearly_df["exit_share_mixed"]
    )
    np.testing.assert_allclose(ch_sum.to_numpy(), yearly_df["s2_to_s3_rate"].to_numpy(), atol=1e-12)

    # Kitagawa 恒等式零残差校验
    totals = kitagawa_df[kitagawa_df["stratum"] == "合计(TOTAL)"]
    assert len(totals) == 4
    np.testing.assert_allclose(
        (totals["composition_effect"] + totals["rate_effect"]).to_numpy(),
        totals["rate_delta"].to_numpy(),
        atol=1e-12,
    )

    # 2026 年“持有已敲入合约”为空单元格时，退出率应记为 NaN 且 rate_effect 为 0（全部归入结构迁移）
    empty_cell = kitagawa_df[
        (kitagawa_df["comparison"] == "2026_vs_2022_2024")
        & (kitagawa_df["stratum"] == "持有已敲入合约")
    ].iloc[0]
    assert int(empty_cell["n_comp"]) == 0
    assert np.isnan(empty_cell["rate_comp"])
    assert float(empty_cell["rate_effect"]) == 0.0

    # 6 状态口径兼容性校验：S3_存续观望应无报错完成逐年归因与 Kitagawa 分解
    st_cfg_6 = {**base_cfg["states"], "scheme": "6_state"}
    st_panel_6 = assign_states(panel, st_cfg_6)
    adv_feat_6 = build_advanced_feature_panel(cleaned, st_panel_6, {**base_cfg, "states": st_cfg_6}, horizons=(1, 3))
    deep_feat_6 = build_deepening_feature_panel(cleaned, adv_feat_6, market_daily, {**base_cfg, "states": st_cfg_6})
    yearly_6, kitagawa_6 = analyze_s2_yearly_drift(deep_feat_6, id_col="entity_id", n_bootstrap=50, seed=42)
    assert len(yearly_6) == len(yearly_df)
    assert len(kitagawa_6[kitagawa_6["stratum"] == "合计(TOTAL)"]) == 4


