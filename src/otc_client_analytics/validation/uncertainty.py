"""基于客户实体聚类的非参数 Bootstrap 不确定性估计模块。"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from otc_client_analytics.states.metrics import build_transition_pairs, compute_transition_matrices


def cluster_bootstrap_baseline(
    state_panel: pd.DataFrame,
    state_order: list[str],
    id_col: str = "entity_id",
    step: int = 1,
    n_resamples: int = 1000,
    ci_level: float = 0.95,
    seed: int = 42,
    low_sample_min_transitions: int = 10,
    low_sample_min_entities: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """按客户实体整条时间序列重抽样（Cluster Bootstrap），计算状态分布与迁移矩阵置信区间。"""
    rng = np.random.default_rng(seed)
    alpha = 1.0 - ci_level
    q_low = alpha / 2.0 * 100.0
    q_high = (1.0 - alpha / 2.0) * 100.0

    entities = sorted(state_panel[id_col].unique())
    n_entities = len(entities)
    ent_to_idx = {e: i for i, e in enumerate(entities)}
    k = len(state_order)
    st_to_idx = {s: i for i, s in enumerate(state_order)}

    # 1) 实体级状态月数与最新截面状态矩阵
    pooled_mat = np.zeros((n_entities, k), dtype=float)
    for eid, st in zip(state_panel[id_col], state_panel["state"], strict=True):
        pooled_mat[ent_to_idx[eid], st_to_idx[st]] += 1.0

    latest_ym = str(state_panel["ym"].max())
    latest_df = state_panel[state_panel["ym"] == latest_ym]
    latest_mat = np.zeros((n_entities, k), dtype=float)
    for eid, st in zip(latest_df[id_col], latest_df["state"], strict=True):
        latest_mat[ent_to_idx[eid], st_to_idx[st]] += 1.0

    # 2) 实体级转移频次张量 (n_entities, k * k)
    pairs = build_transition_pairs(state_panel, id_col=id_col, step=step)
    trans_mat = np.zeros((n_entities, k * k), dtype=float)
    for eid, o_st, d_st in zip(
        pairs[id_col], pairs["origin_state"], pairs["dest_state"], strict=True
    ):
        trans_mat[ent_to_idx[eid], st_to_idx[o_st] * k + st_to_idx[d_st]] += 1.0

    # 3) 向量化生成 (n_resamples, n_entities) 的整实体抽样权重
    weights = rng.multinomial(n_entities, np.full(n_entities, 1.0 / n_entities), size=n_resamples)
    weights_f = weights.astype(float)

    # 状态占比 Bootstrap 分布
    boot_pooled = weights_f @ pooled_mat  # (B, K)
    boot_pooled_share = boot_pooled / boot_pooled.sum(axis=1, keepdims=True) * 100.0

    boot_latest = weights_f @ latest_mat  # (B, K)
    boot_latest_denom = np.where(boot_latest.sum(axis=1, keepdims=True) > 0, boot_latest.sum(axis=1, keepdims=True), np.nan)
    boot_latest_share = boot_latest / boot_latest_denom * 100.0

    obs_pooled_share = pooled_mat.sum(axis=0) / pooled_mat.sum() * 100.0
    obs_latest_share = latest_mat.sum(axis=0) / latest_mat.sum() * 100.0

    dist_ci_rows: list[dict[str, Any]] = []
    for j, st in enumerate(state_order):
        dist_ci_rows.append(
            {
                "state": st,
                "pooled_share_pct": round(float(obs_pooled_share[j]), 2),
                "pooled_se_pct": round(float(np.nanstd(boot_pooled_share[:, j], ddof=1)), 2),
                "pooled_ci_low_pct": round(float(np.nanpercentile(boot_pooled_share[:, j], q_low)), 2),
                "pooled_ci_high_pct": round(float(np.nanpercentile(boot_pooled_share[:, j], q_high)), 2),
                "latest_ym": latest_ym,
                "latest_share_pct": round(float(obs_latest_share[j]), 2),
                "latest_se_pct": round(float(np.nanstd(boot_latest_share[:, j], ddof=1)), 2),
                "latest_ci_low_pct": round(float(np.nanpercentile(boot_latest_share[:, j], q_low)), 2),
                "latest_ci_high_pct": round(float(np.nanpercentile(boot_latest_share[:, j], q_high)), 2),
            }
        )
    dist_ci_df = pd.DataFrame(dist_ci_rows)

    # 迁移矩阵 Bootstrap 分布
    boot_trans = (weights_f @ trans_mat).reshape(n_resamples, k, k)  # (B, K, K)
    boot_row_sum = boot_trans.sum(axis=2, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        boot_probs = np.where(boot_row_sum > 0, boot_trans / boot_row_sum, np.nan)

    probs_obs, counts_obs, uniq_obs = compute_transition_matrices(
        state_panel, state_order=state_order, id_col=id_col, step=step
    )

    trans_ci_rows: list[dict[str, Any]] = []
    for i, o_st in enumerate(state_order):
        row_n = int(counts_obs.loc[o_st, "row_transitions"])
        row_u = int(counts_obs.loc[o_st, "origin_unique_entities"])
        for j, d_st in enumerate(state_order):
            cell_n = int(counts_obs.loc[o_st, d_st])
            cell_u = int(uniq_obs.loc[o_st, d_st])
            p_obs = float(probs_obs.loc[o_st, d_st])
            samples = boot_probs[:, i, j]
            valid_samples = samples[~np.isnan(samples)]
            if len(valid_samples) > 1:
                se = float(np.std(valid_samples, ddof=1))
                ci_lo = float(np.percentile(valid_samples, q_low))
                ci_hi = float(np.percentile(valid_samples, q_high))
            else:
                se, ci_lo, ci_hi = np.nan, np.nan, np.nan

            low_warn = (cell_n > 0) and (
                cell_n < low_sample_min_transitions or cell_u < low_sample_min_entities
            )
            trans_ci_rows.append(
                {
                    "origin_state": o_st,
                    "dest_state": d_st,
                    "prob": round(p_obs, 4),
                    "se": round(se, 4) if not np.isnan(se) else np.nan,
                    "ci_low": round(ci_lo, 4) if not np.isnan(ci_lo) else np.nan,
                    "ci_high": round(ci_hi, 4) if not np.isnan(ci_hi) else np.nan,
                    "transitions": cell_n,
                    "origin_transitions": row_n,
                    "unique_entities": cell_u,
                    "origin_unique_entities": row_u,
                    "low_sample_warning": low_warn,
                }
            )

    return dist_ci_df, pd.DataFrame(trans_ci_rows)
