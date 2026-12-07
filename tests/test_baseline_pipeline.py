"""基础版清洗、状态定义、停留时间与迁移矩阵核心不变量单元测试。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from otc_client_analytics.config import DEFAULT_BASELINE_CONFIG, load_yaml_config
from otc_client_analytics.data.cleaning import clean_raw_dataset
from otc_client_analytics.data.panel import build_monthly_behavior_panel
from otc_client_analytics.states.definitions import (
    assign_states,
    extract_state_spells,
    get_state_order,
)
from otc_client_analytics.states.metrics import (
    compute_sojourn_summary,
    compute_transition_matrices,
)
from otc_client_analytics.validation.uncertainty import cluster_bootstrap_baseline


def test_cleaning_reconciliation_and_rules(tmp_path) -> None:
    cleaned = clean_raw_dataset(output_dir=tmp_path / "cleaned")
    rules = cleaned.manifest["rules_applied"]
    verify = cleaned.manifest["post_clean_verification"]

    assert rules["DQ-05_legacy_merges"]["merged_entities"] == 265
    assert rules["DQ-02_duplicate_events_removed"] == 154
    assert rules["DQ-01_sys_b_unit_corrections"] == 285
    assert rules["DQ-03_reconstructed_orphan_trades"] == 39
    assert rules["DQ-04_pre_window_matured_removed"] == 1
    assert verify["step_mismatches"] == 0
    assert verify["live_status_errors"] == 0
    assert verify["non_live_status_errors"] == 0


def test_state_panel_no_snapshot_leakage_and_spell_invariants(tmp_path) -> None:
    cfg = load_yaml_config(DEFAULT_BASELINE_CONFIG)
    cleaned = clean_raw_dataset(output_dir=tmp_path / "cleaned")
    panel = build_monthly_behavior_panel(cleaned, entity_level="account", fx_mode="valuation_date")

    # 确认提取日快照字段未混入月度面板
    assert not any("snapshot" in c or "business_permission" in c for c in panel.columns)

    st_panel = assign_states(panel, cfg["states"])
    state_order = get_state_order(cfg["states"]["scheme"])
    assert set(st_panel["state"].unique()).issubset(set(state_order))
    assert not st_panel["state"].isna().any()

    spells = extract_state_spells(st_panel, id_col="entity_id")
    # 全部停留片段时长总和必须精确等于面板总行数
    assert int(spells["duration_months"].sum()) == len(st_panel)

    # 短期休眠按定义上限为 dormant_max_months，新进入片段不得超过上限
    dorm_inc = spells[(spells["state"] == "S3_短期休眠") & (~spells["is_left_censored"])]
    assert int(dorm_inc["duration_months"].max()) <= int(cfg["states"]["dormant_max_months"])

    # KM 留存曲线单调非增且置信区间合法
    _, km_curves = compute_sojourn_summary(spells, state_order=state_order, id_col="entity_id")
    for _, grp in km_curves.groupby("state"):
        s = grp.sort_values("time")["survival"].to_numpy()
        assert np.all(np.diff(s) <= 1e-12)
        assert np.all((s >= 0.0) & (s <= 1.0))
        assert np.all(grp["ci_low"] <= grp["survival"] + 1e-9)
        assert np.all(grp["survival"] <= grp["ci_high"] + 1e-9)


def test_transition_matrix_row_sums_and_bootstrap_bounds(tmp_path) -> None:
    cfg = load_yaml_config(DEFAULT_BASELINE_CONFIG)
    cleaned = clean_raw_dataset(output_dir=tmp_path / "cleaned")
    panel = build_monthly_behavior_panel(cleaned, entity_level="account", fx_mode="valuation_date")
    st_panel = assign_states(panel, cfg["states"])
    state_order = get_state_order(cfg["states"]["scheme"])

    probs, counts, _ = compute_transition_matrices(
        st_panel, state_order=state_order, id_col="entity_id", step=1
    )
    for st in state_order:
        if counts.loc[st, "row_transitions"] > 0:
            assert abs(float(probs.loc[st].sum()) - 1.0) < 1e-9
    assert (probs.to_numpy() >= 0.0).all()

    _, trans_ci = cluster_bootstrap_baseline(
        st_panel,
        state_order=state_order,
        id_col="entity_id",
        step=1,
        n_resamples=200,
        seed=42,
    )
    valid = trans_ci[trans_ci["ci_low"].notna()]
    assert (valid["ci_low"] <= valid["prob"] + 1e-4).all()
    assert (valid["prob"] <= valid["ci_high"] + 1e-4).all()
    assert pd.api.types.is_bool_dtype(trans_ci["low_sample_warning"])
