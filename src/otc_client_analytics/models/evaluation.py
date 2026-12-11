"""扩展窗口滚动时间验证框架、多分类/预警评价指标与 M0 马尔可夫基准模块。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


@dataclass(frozen=True)
class WalkForwardFold:
    """单个扩展窗口滚动验证折。"""

    name: str
    horizon: int
    train_target_end_ym: str
    test_target_start_ym: str
    test_target_end_ym: str
    train_df: pd.DataFrame
    test_df: pd.DataFrame


def generate_walk_forward_splits(
    feature_panel: pd.DataFrame,
    folds_cfg: list[dict[str, str]],
    horizon: int,
) -> list[WalkForwardFold]:
    """按 target_ym 严格截断生成扩展窗口滚动训练/测试折，杜绝跨期标签泄露。"""
    target_col = f"target_state_{horizon}m"
    target_ym_col = f"target_ym_{horizon}m"

    valid = feature_panel[
        feature_panel[target_col].notna() & feature_panel[target_ym_col].notna()
    ].copy()
    valid[target_ym_col] = valid[target_ym_col].astype(str)

    splits: list[WalkForwardFold] = []
    seen_test_keys: set[tuple[str, str]] = set()
    id_col = "entity_id" if "entity_id" in valid.columns else "manager_id"

    for fcfg in folds_cfg:
        tr_end = str(fcfg["train_target_end_ym"])
        te_start = str(fcfg["test_target_start_ym"])
        te_end = str(fcfg["test_target_end_ym"])

        if tr_end >= te_start:
            raise ValueError(f"滚动折 {fcfg['name']} 存在时间重叠: train_end={tr_end} >= test_start={te_start}")

        train_df = valid[valid[target_ym_col] <= tr_end].copy()
        test_df = valid[(valid[target_ym_col] >= te_start) & (valid[target_ym_col] <= te_end)].copy()

        if len(train_df) == 0 or len(test_df) == 0:
            raise ValueError(f"滚动折 {fcfg['name']} (h={horizon}) 出现空训练集或空测试集")

        # 严格校验测试集样本不跨折重复
        fold_keys = set(zip(test_df[id_col].astype(str), test_df["ym"].astype(str), strict=True))
        if seen_test_keys & fold_keys:
            raise RuntimeError(f"滚动折 {fcfg['name']} 与前序折存在重复测试观测")
        seen_test_keys |= fold_keys

        splits.append(
            WalkForwardFold(
                name=str(fcfg["name"]),
                horizon=horizon,
                train_target_end_ym=tr_end,
                test_target_start_ym=te_start,
                test_target_end_ym=te_end,
                train_df=train_df.reset_index(drop=True),
                test_df=test_df.reset_index(drop=True),
            )
        )

    return splits


class MarkovTransitionBaseline:
    """M0 基础版对照：仅基于当前状态 S_t 的训练集一阶时齐经验迁移矩阵（带极小平滑）。"""

    def __init__(self, state_order: list[str], smoothing_alpha: float = 0.001) -> None:
        self.state_order = list(state_order)
        self.smoothing_alpha = float(smoothing_alpha)
        self.prob_matrix_: pd.DataFrame | None = None
        self.fallback_probs_: np.ndarray | None = None

    def fit(self, train_df: pd.DataFrame, target_col: str) -> MarkovTransitionBaseline:
        counts = (
            pd.crosstab(train_df["state"], train_df[target_col])
            .reindex(index=self.state_order, columns=self.state_order, fill_value=0)
            .astype(float)
        )
        smoothed = counts + self.smoothing_alpha
        probs = smoothed.div(smoothed.sum(axis=1), axis=0)
        self.prob_matrix_ = probs

        global_counts = (
            train_df[target_col].value_counts().reindex(self.state_order, fill_value=0).astype(float)
            + self.smoothing_alpha
        )
        self.fallback_probs_ = (global_counts / global_counts.sum()).to_numpy(dtype=float)
        return self

    def predict_proba(self, test_df: pd.DataFrame) -> np.ndarray:
        if self.prob_matrix_ is None or self.fallback_probs_ is None:
            raise RuntimeError("模型尚未拟合")
        mat = self.prob_matrix_
        out = np.zeros((len(test_df), len(self.state_order)), dtype=float)
        for i, st in enumerate(test_df["state"]):
            if st in mat.index:
                out[i] = mat.loc[st].to_numpy(dtype=float)
            else:
                out[i] = self.fallback_probs_
        return out


def _sanitize_proba(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(probs, dtype=float)
    arr = np.clip(arr, eps, 1.0)
    return arr / arr.sum(axis=1, keepdims=True)


def compute_ece_top1(probs: np.ndarray, y_idx: np.ndarray, n_bins: int = 10) -> float:
    """计算 Top-1 预测置信度的期望校准误差（Expected Calibration Error）。"""
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    acc = (pred == y_idx).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_idx)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        mask = (conf >= lo) & (conf <= hi) if b == 0 else (conf > lo) & (conf <= hi)
        if mask.any():
            ece += (mask.sum() / n) * abs(float(acc[mask].mean()) - float(conf[mask].mean()))
    return float(ece)


def cluster_bootstrap_mean_ci(
    values: np.ndarray,
    entity_ids: np.ndarray,
    n_resamples: int = 1000,
    ci_level: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """按客户实体整簇重抽样，返回均值指标的 (SE, CI_low, CI_high)。"""
    rng = np.random.default_rng(seed)
    uniq_ent, inv = np.unique(entity_ids, return_inverse=True)
    n_ent = len(uniq_ent)
    if n_ent < 2:
        return np.nan, np.nan, np.nan

    ent_sum = np.bincount(inv, weights=values, minlength=n_ent).astype(float)
    ent_cnt = np.bincount(inv, minlength=n_ent).astype(float)

    weights = rng.multinomial(n_ent, np.full(n_ent, 1.0 / n_ent), size=n_resamples).astype(float)
    boot_num = weights @ ent_sum
    boot_den = weights @ ent_cnt
    boot_mean = np.where(boot_den > 0, boot_num / boot_den, np.nan)

    alpha = 1.0 - ci_level
    se = float(np.nanstd(boot_mean, ddof=1))
    ci_lo = float(np.nanpercentile(boot_mean, alpha / 2.0 * 100.0))
    ci_hi = float(np.nanpercentile(boot_mean, (1.0 - alpha / 2.0) * 100.0))
    return se, ci_lo, ci_hi


def paired_cluster_bootstrap_diff(
    loss_model: np.ndarray,
    loss_baseline: np.ndarray,
    entity_ids: np.ndarray,
    n_resamples: int = 1000,
    ci_level: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """配对客户级 Cluster Bootstrap 检验 ΔLoss = model - baseline 是否显著小于 0。"""
    diff = np.asarray(loss_model, dtype=float) - np.asarray(loss_baseline, dtype=float)
    point = float(diff.mean())
    se, ci_lo, ci_hi = cluster_bootstrap_mean_ci(
        diff, entity_ids, n_resamples=n_resamples, ci_level=ci_level, seed=seed
    )
    return {
        "delta_mean": round(point, 5),
        "se": round(se, 5) if not np.isnan(se) else np.nan,
        "ci_low": round(ci_lo, 5) if not np.isnan(ci_lo) else np.nan,
        "ci_high": round(ci_hi, 5) if not np.isnan(ci_hi) else np.nan,
        "significantly_better": bool(pd.notna(ci_hi) and ci_hi < 0.0),
    }


def compute_binary_alert_metrics(
    oof_df: pd.DataFrame,
    origin_states: list[str],
    positive_dest_states: list[str],
    target_col: str,
    id_col: str = "entity_id",
) -> dict[str, Any]:
    """在指定起点状态子集上评估业务二分类预警指标（PR-AUC、AUROC、Top-20% 捕获率与 Lift）。"""
    sub = oof_df[oof_df["origin_state"].isin(origin_states)].copy()
    if len(sub) == 0:
        return {"n_obs": 0}

    y_true = sub[target_col].isin(positive_dest_states).astype(int).to_numpy()
    prob_cols = [f"prob_{st}" for st in positive_dest_states]
    y_score = sub[prob_cols].sum(axis=1).to_numpy(dtype=float)

    pos_cnt = int(y_true.sum())
    pos_rate = float(y_true.mean())

    pr_auc = float(average_precision_score(y_true, y_score)) if 0 < pos_cnt < len(y_true) else np.nan
    auroc = float(roc_auc_score(y_true, y_score)) if 0 < pos_cnt < len(y_true) else np.nan
    brier_bin = float(np.mean((y_score - y_true) ** 2))

    # Top-20% 风险/机会排序捕获率（确定性排序，平局取均值避免顺序偏差）
    k20 = max(int(np.ceil(len(y_true) * 0.20)), 1)
    # 按分数降序，同分取组内平均正例率，防止常数或分档概率因行序产生虚假 Lift
    tmp = pd.DataFrame({"y": y_true, "s": y_score})
    grp = (
        tmp.groupby("s", as_index=False)
        .agg(cnt=("y", "count"), pos=("y", "sum"))
        .sort_values("s", ascending=False)
    )
    remaining = k20
    captured_pos = 0.0
    for r in grp.itertuples(index=False):
        if remaining <= 0:
            break
        take = min(remaining, int(r.cnt))
        captured_pos += (take / int(r.cnt)) * float(r.pos)
        remaining -= take

    top20_capture = captured_pos / pos_cnt if pos_cnt > 0 else np.nan
    top20_lift = top20_capture / 0.20 if pd.notna(top20_capture) else np.nan

    return {
        "n_obs": len(sub),
        "unique_entities": int(sub[id_col].nunique()),
        "positive_count": pos_cnt,
        "positive_rate_pct": round(pos_rate * 100.0, 2),
        "pr_auc": round(pr_auc, 4) if pd.notna(pr_auc) else np.nan,
        "auroc": round(auroc, 4) if pd.notna(auroc) else np.nan,
        "brier_binary": round(brier_bin, 4),
        "top20_capture_pct": round(top20_capture * 100.0, 2) if pd.notna(top20_capture) else np.nan,
        "top20_lift": round(top20_lift, 3) if pd.notna(top20_lift) else np.nan,
    }


def evaluate_walk_forward_model(
    model_name: str,
    feature_panel: pd.DataFrame,
    folds_cfg: list[dict[str, str]],
    state_order: list[str],
    horizon: int,
    fit_predict_fn: Callable[[pd.DataFrame, pd.DataFrame, str], np.ndarray],
    n_bootstrap: int = 1000,
    bootstrap_seed: int = 42,
    ci_level: float = 0.95,
    id_col: str = "entity_id",
) -> dict[str, Any]:
    """在扩展窗口滚动折上运行任意模型并计算全套样本外评价指标与实体级置信区间。"""
    target_col = f"target_state_{horizon}m"
    target_ym_col = f"target_ym_{horizon}m"
    st_to_idx = {s: i for i, s in enumerate(state_order)}
    splits = generate_walk_forward_splits(feature_panel, folds_cfg, horizon=horizon)

    oof_frames: list[pd.DataFrame] = []
    fold_rows: list[dict[str, Any]] = []

    for fold in splits:
        raw_probs = fit_predict_fn(fold.train_df, fold.test_df, target_col)
        probs = _sanitize_proba(raw_probs)

        y_true_str = fold.test_df[target_col].astype(str).to_numpy()
        y_idx = np.array([st_to_idx[s] for s in y_true_str], dtype=int)
        n_te = len(y_idx)

        p_true = probs[np.arange(n_te), y_idx]
        ll_vec = -np.log(p_true)
        y_onehot = np.eye(len(state_order), dtype=float)[y_idx]
        brier_vec = np.sum((probs - y_onehot) ** 2, axis=1)
        acc_vec = (probs.argmax(axis=1) == y_idx).astype(float)

        fold_rows.append(
            {
                "model": model_name,
                "horizon_m": horizon,
                "fold": fold.name,
                "train_n": len(fold.train_df),
                "test_n": n_te,
                "test_entities": int(fold.test_df[id_col].nunique()),
                "log_loss": round(float(ll_vec.mean()), 5),
                "brier_score": round(float(brier_vec.mean()), 5),
                "accuracy_pct": round(float(acc_vec.mean() * 100.0), 2),
                "ece": round(compute_ece_top1(probs, y_idx), 5),
            }
        )

        oof = pd.DataFrame(
            {
                "model": model_name,
                "horizon_m": horizon,
                "fold": fold.name,
                id_col: fold.test_df[id_col].astype(str).to_numpy(),
                "origin_ym": fold.test_df["ym"].astype(str).to_numpy(),
                target_ym_col: fold.test_df[target_ym_col].astype(str).to_numpy(),
                "origin_state": fold.test_df["state"].astype(str).to_numpy(),
                target_col: y_true_str,
                "log_loss_i": ll_vec,
                "brier_i": brier_vec,
                "correct_i": acc_vec,
            }
        )
        for j, st in enumerate(state_order):
            oof[f"prob_{st}"] = probs[:, j]
        oof_frames.append(oof)

    oof_df = pd.concat(oof_frames, ignore_index=True)
    all_probs = oof_df[[f"prob_{st}" for st in state_order]].to_numpy(dtype=float)
    all_y_idx = np.array([st_to_idx[s] for s in oof_df[target_col]], dtype=int)
    ent_arr = oof_df[id_col].to_numpy()

    ll_se, ll_lo, ll_hi = cluster_bootstrap_mean_ci(
        oof_df["log_loss_i"].to_numpy(), ent_arr, n_resamples=n_bootstrap, ci_level=ci_level, seed=bootstrap_seed
    )
    br_se, br_lo, br_hi = cluster_bootstrap_mean_ci(
        oof_df["brier_i"].to_numpy(), ent_arr, n_resamples=n_bootstrap, ci_level=ci_level, seed=bootstrap_seed
    )

    overall = {
        "model": model_name,
        "horizon_m": horizon,
        "n_obs": len(oof_df),
        "unique_entities": int(oof_df[id_col].nunique()),
        "log_loss": round(float(oof_df["log_loss_i"].mean()), 5),
        "log_loss_se": round(ll_se, 5),
        "log_loss_ci_low": round(ll_lo, 5),
        "log_loss_ci_high": round(ll_hi, 5),
        "brier_score": round(float(oof_df["brier_i"].mean()), 5),
        "brier_se": round(br_se, 5),
        "brier_ci_low": round(br_lo, 5),
        "brier_ci_high": round(br_hi, 5),
        "accuracy_pct": round(float(oof_df["correct_i"].mean() * 100.0), 2),
        "ece": round(compute_ece_top1(all_probs, all_y_idx), 5),
    }

    # 按起点状态拆解样本外表现
    origin_rows: list[dict[str, Any]] = []
    for o_st in state_order:
        sub = oof_df[oof_df["origin_state"] == o_st]
        if len(sub) == 0:
            continue
        se_o, lo_o, hi_o = cluster_bootstrap_mean_ci(
            sub["log_loss_i"].to_numpy(),
            sub[id_col].to_numpy(),
            n_resamples=n_bootstrap,
            ci_level=ci_level,
            seed=bootstrap_seed,
        )
        origin_rows.append(
            {
                "model": model_name,
                "horizon_m": horizon,
                "origin_state": o_st,
                "n_obs": len(sub),
                "unique_entities": int(sub[id_col].nunique()),
                "log_loss": round(float(sub["log_loss_i"].mean()), 5),
                "log_loss_se": round(se_o, 5) if not np.isnan(se_o) else np.nan,
                "log_loss_ci_low": round(lo_o, 5) if not np.isnan(lo_o) else np.nan,
                "log_loss_ci_high": round(hi_o, 5) if not np.isnan(hi_o) else np.nan,
                "brier_score": round(float(sub["brier_i"].mean()), 5),
                "accuracy_pct": round(float(sub["correct_i"].mean() * 100.0), 2),
            }
        )

    return {
        "overall": overall,
        "by_fold": pd.DataFrame(fold_rows),
        "by_origin_state": pd.DataFrame(origin_rows),
        "oof_predictions": oof_df,
    }
