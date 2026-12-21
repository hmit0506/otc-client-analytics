"""第 3 周深化版阶段 C：合约到期/敲出续作机制专项分析与 2025–2026 年 S2 加速退出归因。"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from otc_client_analytics.data.cleaning import CleanedDataset
from otc_client_analytics.models.exogenous_features import (
    ALL_UNDERLYINGS,
    AUM_WINDOW_START,
    DEEP_DRAWDOWN_THRESHOLD,
    EQUITY_INDICES,
    RATING_SCORE_MAP,
)


def cluster_bootstrap_rate(
    values: np.ndarray,
    entities: np.ndarray,
    n_resamples: int = 1000,
    ci_level: float = 0.95,
    seed: int = 42,
) -> dict[str, float | int]:
    """按客户实体聚类重抽样计算比率点估计及 95% 置信区间。"""
    vals = np.asarray(values, dtype=float)
    ents = np.asarray(entities)
    mask = ~np.isnan(vals)
    vals = vals[mask]
    ents = ents[mask]

    n_obs = len(vals)
    if n_obs == 0:
        return {
            "n_events": 0,
            "n_entities": 0,
            "n_positive": 0,
            "rate": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
        }

    uniq_ent, inv = np.unique(ents, return_inverse=True)
    n_ent = len(uniq_ent)
    n_pos = int(np.round(vals.sum()))
    rate = float(vals.mean())

    if n_ent < 2:
        return {
            "n_events": n_obs,
            "n_entities": n_ent,
            "n_positive": n_pos,
            "rate": rate,
            "ci_low": rate,
            "ci_high": rate,
        }

    ent_sums = np.bincount(inv, weights=vals, minlength=n_ent)
    ent_cnts = np.bincount(inv, minlength=n_ent).astype(float)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_ent, size=(n_resamples, n_ent))
    boot_sums = ent_sums[idx].sum(axis=1)
    boot_cnts = ent_cnts[idx].sum(axis=1)
    boot_rates = np.divide(boot_sums, boot_cnts, out=np.full_like(boot_sums, np.nan), where=boot_cnts > 0)

    alpha = 1.0 - ci_level
    ci_low = float(np.nanpercentile(boot_rates, 100.0 * (alpha / 2.0)))
    ci_high = float(np.nanpercentile(boot_rates, 100.0 * (1.0 - alpha / 2.0)))
    return {
        "n_events": n_obs,
        "n_entities": n_ent,
        "n_positive": n_pos,
        "rate": rate,
        "ci_low": ci_low,
        "ci_high": ci_high,
    }


def _compute_daily_drawdown_lookup(market_daily: pd.DataFrame) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    """预计算各标的及宽基（IDX_A/B/C 等权）逐交易日 252 日滚动高点回撤（严格因果 <= d）。"""
    mk = market_daily.copy()
    mk["date"] = pd.to_datetime(mk["date"])
    mk = mk.sort_values("date").reset_index(drop=True)
    dates = mk["date"].to_numpy(dtype="datetime64[ns]")

    dd_map: dict[str, np.ndarray] = {}
    for u in ALL_UNDERLYINGS:
        px = mk[u].astype(float)
        roll_max = px.rolling(window=252, min_periods=20).max()
        dd_map[u] = (px / roll_max - 1.0).fillna(0.0).to_numpy(dtype=float)

    eq_dd = np.mean([dd_map[u] for u in EQUITY_INDICES], axis=0)
    return dates, dd_map, eq_dd


def _build_trade_lifespan_by_entity(
    cleaned: CleanedDataset,
    id_col: str,
    include_reconstructed_orphans: bool,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """为每个客户实体构建有效合约的 (trade_id, open_date, close_date) 区间，用于判定清仓式了结。"""
    ev = cleaned.lifecycle_events_clean.copy()
    ev = ev[~ev["is_cancelled_trade"].astype(bool)].copy()
    if not include_reconstructed_orphans:
        ev = ev[~ev["is_reconstructed_orphan_trade"].astype(bool)].copy()
    ev["event_date"] = pd.to_datetime(ev["event_date"])
    ev[id_col] = ev[id_col].astype(str)

    # 每笔合约的起息/开仓日期与首次归零日期（未归零记为 2099-12-31）
    open_dt = ev.groupby(["trade_id", id_col], as_index=False)["event_date"].min().rename(
        columns={"event_date": "open_date"}
    )
    zero_ev = ev[ev["notional_after"].astype(float) <= 1e-6]
    close_dt = zero_ev.groupby("trade_id", as_index=False)["event_date"].min().rename(
        columns={"event_date": "close_date"}
    )
    spans = open_dt.merge(close_dt, on="trade_id", how="left")
    spans["close_date"] = spans["close_date"].fillna(pd.Timestamp("2099-12-31"))

    out: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for ent_id, grp in spans.groupby(id_col, sort=False):
        out[str(ent_id)] = (
            grp["trade_id"].astype(str).to_numpy(),
            grp["open_date"].to_numpy(dtype="datetime64[ns]"),
            grp["close_date"].to_numpy(dtype="datetime64[ns]"),
        )
    return out


def build_rollover_event_panel(
    cleaned: CleanedDataset,
    market_daily: pd.DataFrame,
    deep_cfg: dict[str, Any],
    baseline_cfg: dict[str, Any],
) -> pd.DataFrame:
    """构建合约了结（MATURITY/KNOCK_OUT）事件级续作分析宽表（严格因果、含右删失标记与时点外生背景）。"""
    data_cfg = baseline_cfg["data"]
    roll_cfg = deep_cfg["rollover"]

    entity_level = data_cfg["entity_level"]
    id_col = "entity_id" if entity_level == "account" else "manager_id"
    include_orphans = bool(data_cfg.get("include_reconstructed_orphans", True))
    exit_types = list(roll_cfg.get("exit_event_types", ["MATURITY", "KNOCK_OUT"]))
    horizons = sorted(int(h) for h in roll_cfg.get("horizons_days", [30, 60, 90]))
    exclude_right_censored = bool(roll_cfg.get("exclude_right_censored", True))
    max_h = max(horizons)

    ev = cleaned.lifecycle_events_clean.copy()
    ev["event_date"] = pd.to_datetime(ev["event_date"])
    ev[id_col] = ev[id_col].astype(str)

    tr = cleaned.trades_clean.copy()
    tr["trade_date"] = pd.to_datetime(tr["trade_date"])
    tr[id_col] = tr[id_col].astype(str)

    obs_end_date = max(ev["event_date"].max(), tr["trade_date"].max())

    # 1) 提取了结事件主表
    ex = ev[ev["event_type"].isin(exit_types) & (~ev["is_cancelled_trade"].astype(bool))].copy()
    if not include_orphans:
        ex = ex[~ex["is_reconstructed_orphan_trade"].astype(bool)].copy()
    ex = ex.sort_values(["event_date", "trade_id", "event_order"]).drop_duplicates("trade_id", keep="first")
    ex = ex.rename(columns={"event_date": "exit_date", "event_type": "exit_event_type"})

    # 历史敲入标记（严格检查 ki_date <= exit_date）
    ki_first = (
        ev[ev["event_type"] == "KNOCK_IN"]
        .groupby("trade_id", as_index=False)["event_date"]
        .min()
        .rename(columns={"event_date": "first_ki_date"})
    )
    ex = ex.merge(ki_first, on="trade_id", how="left")
    ex["had_prior_ki"] = ex["first_ki_date"].notna() & (ex["first_ki_date"] <= ex["exit_date"])

    # 关联交易属性与客户类型
    tr_meta = tr[
        [
            "trade_id",
            "product_type",
            "underlying",
            "tenor_months",
            "notional_corrected",
            "currency",
            "is_reconstructed_orphan",
        ]
    ].drop_duplicates("trade_id")
    ex = ex.merge(tr_meta, on="trade_id", how="left", suffixes=("", "_tr"))
    ex["product_type_clean"] = ex["product_type"].fillna("未知(孤儿重建)").astype(str)
    ex["underlying_clean"] = ex["underlying"].fillna("未知").astype(str)

    acc = cleaned.accounts_clean.copy()
    acc[id_col] = acc[id_col].astype(str)
    acc_ct = (
        acc.sort_values(["entity_open_date", "entity_id"])
        .groupby(id_col, as_index=False)["client_type"]
        .first()
    )
    ex = ex.merge(acc_ct, on=id_col, how="left")
    ex["client_type"] = ex["client_type"].fillna("未知").astype(str)

    # 了结机制 4 分类标签
    ex["exit_mechanism"] = np.where(
        ex["exit_event_type"] == "KNOCK_OUT",
        np.where(ex["had_prior_ki"], "KNOCK_OUT_曾敲入", "KNOCK_OUT_未敲入"),
        np.where(ex["had_prior_ki"], "MATURITY_曾敲入", "MATURITY_未敲入"),
    )
    ex["exit_year"] = ex["exit_date"].dt.year.astype(int)
    ex["exit_ym"] = ex["exit_date"].dt.strftime("%Y-%m")

    # 2) 计算清仓式了结标记（了结后客户原有存续簿是否归零，不计入当日新开仓）
    lifespans = _build_trade_lifespan_by_entity(cleaned, id_col=id_col, include_reconstructed_orphans=include_orphans)
    rem_live_arr = np.zeros(len(ex), dtype=int)
    ent_arr = ex[id_col].to_numpy()
    tid_arr = ex["trade_id"].astype(str).to_numpy()
    edt_arr = ex["exit_date"].to_numpy(dtype="datetime64[ns]")
    for i, (e_id, t_id, d_ns) in enumerate(zip(ent_arr, tid_arr, edt_arr, strict=True)):
        sp = lifespans.get(e_id)
        if sp is None:
            continue
        tids, odts, cdts = sp
        # 严守因果：原有其他合约在 d 之前开仓且截至 d 结束仍未归零
        alive_other = (tids != t_id) & (odts < d_ns) & (cdts > d_ns)
        rem_live_arr[i] = int(alive_other.sum())
    ex["remaining_preexisting_live_after_exit"] = rem_live_arr
    ex["is_book_emptying_exit"] = ex["remaining_preexisting_live_after_exit"] == 0
    ex["book_emptying_label"] = np.where(ex["is_book_emptying_exit"], "清仓式了结(剩余0笔)", "非清仓了结(仍有存续)")

    # 3) 时点外生背景（严格 <= exit_date，零未来泄露）
    # 3a) 季末 AUM 状态
    qp = cleaned.quarterly_profile_clean.copy()
    qp[id_col] = qp[id_col].astype(str)
    qp["as_of_date"] = pd.to_datetime(qp["as_of_date"])
    if id_col == "manager_id":
        qp = (
            qp.groupby([id_col, "as_of_date"], as_index=False)["aum_yi"]
            .agg(lambda s: np.nan if s.isna().all() else float(s.sum(skipna=True)))
            .sort_values([id_col, "as_of_date"])
        )
    else:
        qp = qp.sort_values([id_col, "as_of_date"])
    qp_groups = {
        k: (
            grp["as_of_date"].to_numpy(dtype="datetime64[ns]"),
            grp["aum_yi"].to_numpy(dtype=float),
        )
        for k, grp in qp.groupby(id_col, sort=False)
    }

    aum_regime = []
    aum_win_ns = np.datetime64(AUM_WINDOW_START, "ns")
    for e_id, d_ns in zip(ent_arr, edt_arr, strict=True):
        if d_ns < aum_win_ns:
            aum_regime.append("窗口外(2023-06前)")
            continue
        rec = qp_groups.get(e_id)
        if rec is None:
            aum_regime.append("AUM缺失(NaN)")
            continue
        q_dates, q_vals = rec
        k = int(np.searchsorted(q_dates, d_ns, side="right"))
        if k == 0 or np.isnan(q_vals[k - 1]):
            aum_regime.append("AUM缺失(NaN)")
            continue
        cur_val = float(q_vals[k - 1])
        if cur_val == 0.0:
            aum_regime.append("AUM归零(0.0)")
            continue
        if k >= 2 and not np.isnan(q_vals[k - 2]):
            qoq = float(np.log1p(max(cur_val, 0.0)) - np.log1p(max(float(q_vals[k - 2]), 0.0)))
            if qoq < -0.05:
                aum_regime.append("AUM环比收缩(<-5%)")
            else:
                aum_regime.append("AUM平稳或增长")
        else:
            aum_regime.append("AUM平稳或增长")
    ex["aum_regime_at_exit"] = aum_regime

    # 3b) 历史评级变动原因（180 天因果窗：(exit_date - 180d, exit_date]）
    rh = cleaned.rating_history_clean.copy()
    rh[id_col] = rh[id_col].astype(str)
    rh["effective_date"] = pd.to_datetime(rh["effective_date"])
    rh["is_real_change"] = (~rh["is_initial_row"].astype(bool)) & (~rh["is_migration_reinit"].astype(bool))
    rh["delta"] = np.where(
        rh["is_real_change"],
        rh["new_rating"].map(RATING_SCORE_MAP).astype(float) - rh["old_rating"].map(RATING_SCORE_MAP).astype(float),
        0.0,
    )
    rh_real = rh[rh["is_real_change"]].sort_values([id_col, "effective_date"])
    rh_groups = {
        k: (
            grp["effective_date"].to_numpy(dtype="datetime64[ns]"),
            grp["delta"].to_numpy(dtype=float),
            grp["change_reason"].astype(str).to_numpy(),
        )
        for k, grp in rh_real.groupby(id_col, sort=False)
    }

    rating_regime = []
    delta_180d = np.timedelta64(180, "D")
    for e_id, d_ns in zip(ent_arr, edt_arr, strict=True):
        rec = rh_groups.get(e_id)
        if rec is None:
            rating_regime.append("近6月无变动或常规复评")
            continue
        r_dates, r_delta, r_reason = rec
        in_win = (r_dates > (d_ns - delta_180d)) & (r_dates <= d_ns)
        if not in_win.any():
            rating_regime.append("近6月无变动或常规复评")
        elif np.any((r_reason[in_win] == "风险压降") & (r_delta[in_win] < 0)):
            rating_regime.append("近6月风险压降下调")
        elif np.any(np.isin(r_reason[in_win], ["销售申请", "营销推动"]) & (r_delta[in_win] > 0)):
            rating_regime.append("近6月销售推动上调")
        else:
            rating_regime.append("近6月无变动或常规复评")
    ex["rating_regime_at_exit"] = rating_regime

    # 3c) 了结当日挂钩标的 252 日回撤状态（严格 <= exit_date）
    mk_dates, dd_map, eq_dd = _compute_daily_drawdown_lookup(market_daily)
    und_arr = ex["underlying_clean"].to_numpy()
    exit_dd = np.zeros(len(ex), dtype=float)
    for i, (u_name, d_ns) in enumerate(zip(und_arr, edt_arr, strict=True)):
        pos = int(np.searchsorted(mk_dates, d_ns, side="right")) - 1
        if pos < 0:
            exit_dd[i] = 0.0
        elif u_name in dd_map:
            exit_dd[i] = float(dd_map[u_name][pos])
        else:
            exit_dd[i] = float(eq_dd[pos])
    ex["underlying_drawdown_at_exit"] = exit_dd
    ex["market_drawdown_at_exit"] = np.where(
        exit_dd <= DEEP_DRAWDOWN_THRESHOLD,
        "标的深度回撤(<=-15%)",
        "正常市场(>-15%)",
    )

    # 4) 匹配后续有效新开仓（is_valid_new_trade == True，排除自身 trade_id）
    valid_new = tr[tr["is_valid_new_trade"].astype(bool)].sort_values([id_col, "trade_date"])
    new_groups: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for e_id, grp in valid_new.groupby(id_col, sort=False):
        new_groups[str(e_id)] = (
            grp["trade_date"].to_numpy(dtype="datetime64[ns]"),
            grp["trade_id"].astype(str).to_numpy(),
            grp["product_type"].fillna("").astype(str).to_numpy(),
            grp["underlying"].fillna("").astype(str).to_numpy(),
        )

    n = len(ex)
    rollover_t0 = np.zeros(n, dtype=float)
    days_to_first = np.full(n, np.nan, dtype=float)
    valid_flags: dict[int, np.ndarray] = {}
    any_map: dict[int, np.ndarray] = {}
    strict_map: dict[int, np.ndarray] = {}
    same_prod_map: dict[int, np.ndarray] = {}
    same_und_map: dict[int, np.ndarray] = {}

    obs_end_ns = np.datetime64(obs_end_date, "ns")
    for h in horizons:
        if exclude_right_censored:
            valid_flags[h] = (edt_arr + np.timedelta64(h, "D")) <= obs_end_ns
        else:
            valid_flags[h] = np.ones(n, dtype=bool)
        any_map[h] = np.full(n, np.nan, dtype=float)
        strict_map[h] = np.full(n, np.nan, dtype=float)
        same_prod_map[h] = np.full(n, np.nan, dtype=float)
        same_und_map[h] = np.full(n, np.nan, dtype=float)

    prod_arr = ex["product_type"].fillna("").astype(str).to_numpy()
    raw_und_arr = ex["underlying"].fillna("").astype(str).to_numpy()
    max_h_td = np.timedelta64(max_h, "D")

    for i, (e_id, t_id, d_ns, p_type, u_code) in enumerate(
        zip(ent_arr, tid_arr, edt_arr, prod_arr, raw_und_arr, strict=True)
    ):
        rec = new_groups.get(e_id)
        if rec is None:
            for h in horizons:
                if valid_flags[h][i]:
                    any_map[h][i] = 0.0
                    strict_map[h][i] = 0.0
                    if p_type:
                        same_prod_map[h][i] = 0.0
                    if u_code:
                        same_und_map[h][i] = 0.0
            continue

        ndts, ntids, nprods, nunds = rec
        lo = int(np.searchsorted(ndts, d_ns, side="left"))
        hi_max = int(np.searchsorted(ndts, d_ns + max_h_td, side="right"))

        sub_dt = ndts[lo:hi_max]
        sub_tid = ntids[lo:hi_max]
        sub_prod = nprods[lo:hi_max]
        sub_und = nunds[lo:hi_max]
        not_self = sub_tid != t_id
        sub_dt = sub_dt[not_self]
        sub_prod = sub_prod[not_self]
        sub_und = sub_und[not_self]

        if len(sub_dt) > 0:
            diffs_days = ((sub_dt - d_ns) / np.timedelta64(1, "D")).astype(float)
            if np.any(diffs_days == 0.0):
                rollover_t0[i] = 1.0
            if valid_flags[max_h][i]:
                days_to_first[i] = float(diffs_days.min())
        else:
            diffs_days = np.empty(0, dtype=float)

        for h in horizons:
            if not valid_flags[h][i]:
                continue
            in_h = diffs_days <= float(h)
            any_map[h][i] = 1.0 if np.any(in_h) else 0.0
            strict_map[h][i] = 1.0 if np.any((diffs_days > 0.0) & in_h) else 0.0
            if p_type:
                same_prod_map[h][i] = 1.0 if np.any(in_h & (sub_prod == p_type)) else 0.0
            if u_code:
                same_und_map[h][i] = 1.0 if np.any(in_h & (sub_und == u_code)) else 0.0

    ex["obs_end_date"] = obs_end_date
    ex["rollover_t0"] = rollover_t0
    ex["days_to_first_rollover_max_h"] = days_to_first
    for h in horizons:
        ex[f"valid_window_{h}d"] = valid_flags[h]
        ex[f"rollover_any_{h}d"] = any_map[h]
        ex[f"rollover_strict_after_{h}d"] = strict_map[h]
        ex[f"rollover_same_product_{h}d"] = same_prod_map[h]
        ex[f"rollover_same_underlying_{h}d"] = same_und_map[h]

    ex = ex.sort_values(["exit_date", id_col, "trade_id"]).reset_index(drop=True)
    return ex


def _summarize_group_rollover(
    df: pd.DataFrame,
    group_dim: str,
    group_label: str,
    horizons: list[int],
    id_col: str,
    n_bootstrap: int,
    ci_level: float,
    seed: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    ent_all = df[id_col].to_numpy()
    t0_rate = float(df["rollover_t0"].mean()) if len(df) > 0 else float("nan")
    med_days_90 = (
        float(df["days_to_first_rollover_max_h"].dropna().median())
        if df["days_to_first_rollover_max_h"].notna().any()
        else float("nan")
    )

    for h in horizons:
        st_any = cluster_bootstrap_rate(
            df[f"rollover_any_{h}d"].to_numpy(), ent_all, n_resamples=n_bootstrap, ci_level=ci_level, seed=seed
        )
        st_strict = cluster_bootstrap_rate(
            df[f"rollover_strict_after_{h}d"].to_numpy(), ent_all, n_resamples=n_bootstrap, ci_level=ci_level, seed=seed
        )
        st_prod = cluster_bootstrap_rate(
            df[f"rollover_same_product_{h}d"].to_numpy(), ent_all, n_resamples=n_bootstrap, ci_level=ci_level, seed=seed
        )
        st_und = cluster_bootstrap_rate(
            df[f"rollover_same_underlying_{h}d"].to_numpy(),
            ent_all,
            n_resamples=n_bootstrap,
            ci_level=ci_level,
            seed=seed,
        )
        rows.append(
            {
                "dimension": group_dim,
                "stratum": group_label,
                "horizon_days": h,
                "n_events": st_any["n_events"],
                "n_entities": st_any["n_entities"],
                "n_rollover_any": st_any["n_positive"],
                "rollover_any_rate": st_any["rate"],
                "rollover_any_ci_low": st_any["ci_low"],
                "rollover_any_ci_high": st_any["ci_high"],
                "rollover_strict_after_rate": st_strict["rate"],
                "rollover_same_product_rate": st_prod["rate"],
                "rollover_same_product_ci_low": st_prod["ci_low"],
                "rollover_same_product_ci_high": st_prod["ci_high"],
                "rollover_same_underlying_rate": st_und["rate"],
                "t0_same_day_rate": t0_rate,
                "median_days_to_rollover_max_h": med_days_90,
            }
        )
    return rows


def summarize_rollover_tables(
    event_panel: pd.DataFrame,
    horizons: list[int],
    id_col: str = "entity_id",
    n_bootstrap: int = 1000,
    ci_level: float = 0.95,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """生成两张续作汇总表：（1）全样本/了结机制/清仓口径表；（2）外生冲击/产品/客户类型/年度分层表。"""
    mech_rows: list[dict[str, Any]] = []
    mech_rows.extend(
        _summarize_group_rollover(
            event_panel, "overall", "全样本(MATURITY+KNOCK_OUT)", horizons, id_col, n_bootstrap, ci_level, seed
        )
    )
    for ev_type in ("KNOCK_OUT", "MATURITY"):
        sub = event_panel[event_panel["exit_event_type"] == ev_type]
        if len(sub) > 0:
            mech_rows.extend(
                _summarize_group_rollover(sub, "exit_event_type", ev_type, horizons, id_col, n_bootstrap, ci_level, seed)
            )
    for mech in ("KNOCK_OUT_未敲入", "KNOCK_OUT_曾敲入", "MATURITY_未敲入", "MATURITY_曾敲入"):
        sub = event_panel[event_panel["exit_mechanism"] == mech]
        if len(sub) > 0:
            mech_rows.extend(
                _summarize_group_rollover(sub, "exit_mechanism", mech, horizons, id_col, n_bootstrap, ci_level, seed)
            )
    for lbl in ("清仓式了结(剩余0笔)", "非清仓了结(仍有存续)"):
        sub = event_panel[event_panel["book_emptying_label"] == lbl]
        if len(sub) > 0:
            mech_rows.extend(
                _summarize_group_rollover(sub, "book_emptying", lbl, horizons, id_col, n_bootstrap, ci_level, seed)
            )
    # 交叉视角：清仓式了结下，不同了结机制的真实续作分化
    empty_df = event_panel[event_panel["is_book_emptying_exit"]]
    for mech in ("KNOCK_OUT_未敲入", "MATURITY_未敲入", "MATURITY_曾敲入"):
        sub = empty_df[empty_df["exit_mechanism"] == mech]
        if len(sub) > 0:
            mech_rows.extend(
                _summarize_group_rollover(
                    sub, "book_emptying_x_mechanism", f"清仓_{mech}", horizons, id_col, n_bootstrap, ci_level, seed
                )
            )

    seg_rows: list[dict[str, Any]] = []
    dim_specs: list[tuple[str, str, list[str] | None]] = [
        (
            "aum_regime_at_exit",
            "aum_regime_at_exit",
            ["窗口外(2023-06前)", "AUM归零(0.0)", "AUM缺失(NaN)", "AUM环比收缩(<-5%)", "AUM平稳或增长"],
        ),
        (
            "rating_regime_at_exit",
            "rating_regime_at_exit",
            ["近6月风险压降下调", "近6月无变动或常规复评", "近6月销售推动上调"],
        ),
        (
            "market_drawdown_at_exit",
            "market_drawdown_at_exit",
            ["标的深度回撤(<=-15%)", "正常市场(>-15%)"],
        ),
        (
            "product_type",
            "product_type_clean",
            ["雪球", "凤凰", "香草期权", "价差期权", "收益互换", "跨境收益互换"],
        ),
        ("client_type", "client_type", None),
        ("exit_year", "exit_year", None),
    ]
    for dim_name, col_name, ordered_vals in dim_specs:
        if ordered_vals is None:
            vals = sorted(event_panel[col_name].dropna().unique().tolist())
        else:
            vals = [v for v in ordered_vals if (event_panel[col_name] == v).any()]
        for v in vals:
            sub = event_panel[event_panel[col_name] == v]
            seg_rows.extend(
                _summarize_group_rollover(sub, dim_name, str(v), horizons, id_col, n_bootstrap, ci_level, seed)
            )

    return pd.DataFrame(mech_rows), pd.DataFrame(seg_rows)


def _kitagawa_decompose(
    base_df: pd.DataFrame,
    comp_df: pd.DataFrame,
    stratum_col: str,
    target_col: str,
    comparison_label: str,
    scheme_name: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Kitagawa 精确恒等分解：ΔR = 结构迁移效应（Composition）+ 同结构退出提速效应（Rate）。"""
    all_strata = sorted(set(base_df[stratum_col].unique()).union(set(comp_df[stratum_col].unique())))
    n0 = len(base_df)
    n1 = len(comp_df)
    r0_total = float(base_df[target_col].mean())
    r1_total = float(comp_df[target_col].mean())

    comp_eff = 0.0
    rate_eff = 0.0
    detail_rows: list[dict[str, Any]] = []

    for st in all_strata:
        s0 = base_df[base_df[stratum_col] == st]
        s1 = comp_df[comp_df[stratum_col] == st]
        w0 = len(s0) / n0 if n0 > 0 else 0.0
        w1 = len(s1) / n1 if n1 > 0 else 0.0
        r0_obs = float(s0[target_col].mean()) if len(s0) > 0 else float("nan")
        r1_obs = float(s1[target_col].mean()) if len(s1) > 0 else float("nan")

        # 空单元格处理：若某层在对比期完全消失（w1=0），则贡献 -w0*r0 全部归入结构迁移效应，避免伪造 0% 退出率
        if len(s0) > 0 and len(s1) > 0:
            c_i = (w1 - w0) * 0.5 * (r1_obs + r0_obs)
            rt_i = (r1_obs - r0_obs) * 0.5 * (w1 + w0)
            r_delta = r1_obs - r0_obs
        elif len(s0) > 0 and len(s1) == 0:
            c_i = -w0 * r0_obs
            rt_i = 0.0
            r_delta = float("nan")
        elif len(s0) == 0 and len(s1) > 0:
            c_i = w1 * r1_obs
            rt_i = 0.0
            r_delta = float("nan")
        else:
            c_i = 0.0
            rt_i = 0.0
            r_delta = float("nan")

        comp_eff += c_i
        rate_eff += rt_i
        detail_rows.append(
            {
                "comparison": comparison_label,
                "decomposition_scheme": scheme_name,
                "stratum": str(st),
                "n_base": len(s0),
                "n_comp": len(s1),
                "weight_base": w0,
                "weight_comp": w1,
                "weight_delta": w1 - w0,
                "rate_base": r0_obs,
                "rate_comp": r1_obs,
                "rate_delta": r_delta,
                "composition_effect": c_i,
                "rate_effect": rt_i,
                "total_effect": c_i + rt_i,
            }
        )

    total_delta = r1_total - r0_total
    summary_row = {
        "comparison": comparison_label,
        "decomposition_scheme": scheme_name,
        "stratum": "合计(TOTAL)",
        "n_base": n0,
        "n_comp": n1,
        "weight_base": 1.0,
        "weight_comp": 1.0,
        "weight_delta": 0.0,
        "rate_base": r0_total,
        "rate_comp": r1_total,
        "rate_delta": total_delta,
        "composition_effect": comp_eff,
        "rate_effect": rate_eff,
        "total_effect": comp_eff + rate_eff,
    }
    return summary_row, detail_rows


def analyze_s2_yearly_drift(
    deep_feature_panel: pd.DataFrame,
    id_col: str = "entity_id",
    n_bootstrap: int = 1000,
    ci_level: float = 0.95,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """定量归因 2025–2026 年 S2→S3 加速退出：逐年退出通道拆解 + Kitagawa 结构薄化/短久期分解。"""
    df = deep_feature_panel.sort_values([id_col, "ym"]).copy()
    df["next_mat"] = df.groupby(id_col)["maturity_count_1m"].shift(-1)
    df["next_ko"] = df.groupby(id_col)["knock_out_count_1m"].shift(-1)
    df["next_et"] = df.groupby(id_col)["early_term_count_1m"].shift(-1)
    df["year"] = df["ym"].str[:4]

    # 兼容 5 状态与 6 状态口径下的“存续观望 / 活跃 / 短期休眠”状态名
    all_states = set(df["state"].dropna().astype(str).unique())
    if "S2_存续观望" in all_states:
        hold_state = "S2_存续观望"
        active_states = {"S1_活跃交易"}
        dormant_state = "S3_短期休眠"
    else:
        hold_state = "S3_存续观望"
        active_states = {"S1_高频活跃", "S2_常规活跃"}
        dormant_state = "S4_短期休眠"

    s2 = df[(df["state"] == hold_state) & (df["target_state_1m"].notna())].copy()
    s2["to_s1"] = s2["target_state_1m"].isin(active_states).astype(float)
    s2["to_s2"] = (s2["target_state_1m"] == hold_state).astype(float)
    s2["to_s3"] = (s2["target_state_1m"] == dormant_state).astype(float)
    s2["is_single_contract"] = (s2["live_contract_count"] == 1).astype(float)
    s2["has_ki_live"] = (s2["ki_live_contract_count"] > 0).astype(float)

    # S2 -> S3 的次月清仓触发通道（仅在 to_s3 == 1 时互斥划分）
    is_s3 = s2["to_s3"] == 1.0
    pure_ko = is_s3 & (s2["next_ko"] > 0) & (s2["next_mat"] == 0) & (s2["next_et"] == 0)
    pure_mat = is_s3 & (s2["next_mat"] > 0) & (s2["next_ko"] == 0) & (s2["next_et"] == 0)
    pure_et = is_s3 & (s2["next_et"] > 0) & (s2["next_mat"] == 0) & (s2["next_ko"] == 0)
    mixed_other = is_s3 & (~pure_ko) & (~pure_mat) & (~pure_et)

    s2["ch_pure_ko"] = pure_ko.astype(float)
    s2["ch_pure_mat"] = pure_mat.astype(float)
    s2["ch_pure_et"] = pure_et.astype(float)
    s2["ch_mixed"] = mixed_other.astype(float)

    # 两种高可解释性的结构分层方案
    s2["book_stratum_4"] = np.where(
        s2["is_single_contract"] == 1.0,
        np.where(s2["all_positions_mature_within_3m"] == 1.0, "单笔_3月内到期", "单笔_远期(>3月)"),
        np.where(s2["all_positions_mature_within_3m"] == 1.0, "多笔_3月内全到期", "多笔_含远期(>3月)"),
    )
    s2["ki_stratum_2"] = np.where(s2["has_ki_live"] == 1.0, "持有已敲入合约", "无已敲入合约")

    yearly_rows: list[dict[str, Any]] = []
    periods: list[tuple[str, pd.DataFrame]] = [
        (yr, s2[s2["year"] == yr]) for yr in sorted(s2["year"].unique().tolist())
    ]
    periods.append(("2022-2024均值基准", s2[s2["year"].isin(["2022", "2023", "2024"])]))

    for label, sub in periods:
        ents = sub[id_col].to_numpy()
        st_s3 = cluster_bootstrap_rate(sub["to_s3"].to_numpy(), ents, n_resamples=n_bootstrap, ci_level=ci_level, seed=seed)
        st_s1 = cluster_bootstrap_rate(sub["to_s1"].to_numpy(), ents, n_resamples=n_bootstrap, ci_level=ci_level, seed=seed)
        yearly_rows.append(
            {
                "period": label,
                "n_rows": len(sub),
                "n_entities": int(sub[id_col].nunique()),
                "s2_to_s1_rate": st_s1["rate"],
                "s2_to_s1_ci_low": st_s1["ci_low"],
                "s2_to_s1_ci_high": st_s1["ci_high"],
                "s2_to_s2_rate": float(sub["to_s2"].mean()),
                "s2_to_s3_rate": st_s3["rate"],
                "s2_to_s3_ci_low": st_s3["ci_low"],
                "s2_to_s3_ci_high": st_s3["ci_high"],
                "s2_to_s3_count": int(sub["to_s3"].sum()),
                "exit_share_pure_ko": float(sub["ch_pure_ko"].mean()),
                "exit_share_pure_mat": float(sub["ch_pure_mat"].mean()),
                "exit_share_pure_et": float(sub["ch_pure_et"].mean()),
                "exit_share_mixed": float(sub["ch_mixed"].mean()),
                "mean_live_contracts": float(sub["live_contract_count"].mean()),
                "share_single_contract": float(sub["is_single_contract"].mean()),
                "mean_notional_cny_yi": float(sub["outstanding_notional_cny"].mean() / 1e8),
                "share_has_ki_live": float(sub["has_ki_live"].mean()),
                "mean_ki_notional_share": float(sub["ki_live_notional_share"].mean()),
                "share_all_mature_3m": float(sub["all_positions_mature_within_3m"].mean()),
                "mean_maturing_notional_share_1m": float(sub["maturing_notional_share_1m"].mean()),
                "mean_next_ko_count": float(sub["next_ko"].mean()),
                "share_deep_drawdown": float(sub["client_mkt_deep_drawdown_flag"].mean()),
                "share_rating_downgrade_risk_6m": float(sub["rating_downgrade_risk_6m"].mean()),
                "mean_aum_qoq_log_change": float(sub["aum_qoq_log_change"].mean()),
            }
        )

    # Kitagawa 精确结构分解：2025 vs 2022–2024，2026 vs 2022–2024
    base_22_24 = s2[s2["year"].isin(["2022", "2023", "2024"])]
    kitagawa_rows: list[dict[str, Any]] = []
    for comp_yr in ("2025", "2026"):
        comp_df = s2[s2["year"] == comp_yr]
        if len(comp_df) == 0:
            continue
        for scheme_name, col_name in (
            ("book_thinness_x_maturity_4cell", "book_stratum_4"),
            ("ki_lockin_2cell", "ki_stratum_2"),
        ):
            tot, dets = _kitagawa_decompose(
                base_df=base_22_24,
                comp_df=comp_df,
                stratum_col=col_name,
                target_col="to_s3",
                comparison_label=f"{comp_yr}_vs_2022_2024",
                scheme_name=scheme_name,
            )
            kitagawa_rows.extend(dets)
            kitagawa_rows.append(tot)

    return pd.DataFrame(yearly_rows), pd.DataFrame(kitagawa_rows)
