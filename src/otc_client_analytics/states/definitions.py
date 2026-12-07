"""客户状态定义与状态停留片段（Spell）抽取模块。"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from otc_client_analytics.config import OBSERVATION_START

STATES_5: tuple[str, ...] = (
    "S0_未激活",
    "S1_活跃交易",
    "S2_存续观望",
    "S3_短期休眠",
    "S4_深度沉睡",
)

STATES_6: tuple[str, ...] = (
    "S0_未激活",
    "S1_高频活跃",
    "S2_常规活跃",
    "S3_存续观望",
    "S4_短期休眠",
    "S5_深度沉睡",
)

STATE_LABELS_SHORT: dict[str, str] = {
    "S0_未激活": "未激活",
    "S1_活跃交易": "活跃交易",
    "S1_高频活跃": "高频活跃",
    "S2_常规活跃": "常规活跃",
    "S2_存续观望": "存续观望",
    "S3_存续观望": "存续观望",
    "S3_短期休眠": "短期休眠",
    "S4_短期休眠": "短期休眠",
    "S4_深度沉睡": "深度沉睡",
    "S5_深度沉睡": "深度沉睡",
}


def get_state_order(scheme: str) -> list[str]:
    """返回指定状态方案的规范状态顺序。"""
    if scheme == "5_state":
        return list(STATES_5)
    if scheme == "6_state":
        return list(STATES_6)
    raise ValueError(f"不支持的状态方案: {scheme}")


def assign_states(panel: pd.DataFrame, state_cfg: dict[str, Any]) -> pd.DataFrame:
    """根据配置参数为月度行为面板分配互斥完备的客户状态（零前视偏差）。"""
    scheme = str(state_cfg.get("scheme", "5_state"))
    active_window = int(state_cfg.get("active_window_months", 3))
    dormant_max = int(state_cfg.get("dormant_max_months", 6))
    high_min = int(state_cfg.get("high_active_min_trades", 3))

    trade_col = f"new_trade_count_{active_window}m"
    if trade_col not in panel.columns:
        raise ValueError(f"面板缺少滚动交易列 {trade_col}，当前仅支持 active_window_months 为 1/3/6")

    out = panel.copy()
    ever = out["ever_traded"].astype(bool)
    has_pos = out["has_open_position"].astype(bool)
    tr_cnt = out[trade_col].astype(int)
    zero_streak = out["zero_position_streak_months"].astype(int)

    if scheme == "5_state":
        conds = [
            ~ever,
            ever & (tr_cnt >= 1),
            ever & has_pos & (tr_cnt == 0),
            ever & (~has_pos) & (tr_cnt == 0) & (zero_streak <= dormant_max),
            ever & (~has_pos) & (tr_cnt == 0) & (zero_streak > dormant_max),
        ]
        choices = list(STATES_5)
    elif scheme == "6_state":
        conds = [
            ~ever,
            ever & (tr_cnt >= high_min),
            ever & (tr_cnt >= 1) & (tr_cnt < high_min),
            ever & has_pos & (tr_cnt == 0),
            ever & (~has_pos) & (tr_cnt == 0) & (zero_streak <= dormant_max),
            ever & (~has_pos) & (tr_cnt == 0) & (zero_streak > dormant_max),
        ]
        choices = list(STATES_6)
    else:
        raise ValueError(f"不支持的状态方案: {scheme}")

    # 校验互斥与完备性：每行恰好命中且仅命中 1 个条件
    hit_sum = np.sum(np.vstack([c.to_numpy(dtype=int) for c in conds]), axis=0)
    if not np.all(hit_sum == 1):
        raise RuntimeError(f"状态定义不满足互斥完备性: min_hit={hit_sum.min()}, max_hit={hit_sum.max()}")

    out["state"] = np.select(conds, choices, default="__UNASSIGNED__")
    if (out["state"] == "__UNASSIGNED__").any():
        raise RuntimeError("存在未分配状态的记录")

    return out


def extract_state_spells(
    state_panel: pd.DataFrame,
    id_col: str = "entity_id",
) -> pd.DataFrame:
    """将客户月度状态序列切分为连续停留片段（Spells），严格区分左删失/右删失。

    删失判定准则：
    - is_left_censored: 仅当片段起始于窗口首月（2022-01）且该实体在 2022-01-04 之前已开户时为 True
      （说明该状态片段在观察窗口开始前即已存在，真实起点未知，属左删失/现患片段）。
      窗口开始后新开户实体的首月片段真实起点已知，记为新进入（incident）片段。
    - is_right_censored: 片段结束于数据提取日所在末月（2026-09），尚未观察到离开该状态。
    """
    obs_start = pd.Timestamp(OBSERVATION_START)
    df = state_panel.sort_values([id_col, "month_idx"]).copy()
    max_month_idx = int(df["month_idx"].max())

    # 识别每个实体的连续同状态段（兼容 pandas 3 + pyarrow 布尔列）
    state_change = (df[id_col] != df[id_col].shift(1)) | (df["state"] != df["state"].shift(1))
    df["spell_global_id"] = state_change.fillna(True).astype(int).cumsum()

    spells = (
        df.groupby("spell_global_id", as_index=False)
        .agg(
            **{
                id_col: (id_col, "first"),
                "open_date": ("open_date", "first"),
                "state": ("state", "first"),
                "start_ym": ("ym", "first"),
                "end_ym": ("ym", "last"),
                "start_month_idx": ("month_idx", "first"),
                "end_month_idx": ("month_idx", "last"),
                "duration_months": ("month_idx", "count"),
            }
        )
    )

    spells = spells.sort_values([id_col, "start_month_idx"]).reset_index(drop=True)
    spells["next_state"] = spells.groupby(id_col)["state"].shift(-1)
    spells["prev_state"] = spells.groupby(id_col)["state"].shift(1)

    spells["is_left_censored"] = (spells["start_month_idx"] == 0) & (
        pd.to_datetime(spells["open_date"]) < obs_start
    )
    spells["is_right_censored"] = spells["end_month_idx"] == max_month_idx
    spells["event_observed"] = ~spells["is_right_censored"]

    conds = [
        spells["is_left_censored"] & spells["is_right_censored"],
        spells["is_left_censored"] & (~spells["is_right_censored"]),
        (~spells["is_left_censored"]) & spells["is_right_censored"],
        (~spells["is_left_censored"]) & (~spells["is_right_censored"]),
    ]
    labels = [
        "left_and_right_censored",
        "left_censored_prevalent",
        "incident_right_censored",
        "incident_complete",
    ]
    spells["spell_censor_type"] = np.select(conds, labels, default="unknown")

    return spells
