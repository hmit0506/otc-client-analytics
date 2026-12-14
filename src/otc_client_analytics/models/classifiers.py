"""进阶版状态迁移概率模型：M1（半马尔可夫/规则时钟）、M2（按起点分层的行为与到期结构 L2 Logit）、M3（正则化树模型+温度校准）。"""

from __future__ import annotations

import os
from typing import Any

# 防止 macOS 下 OpenMP 多线程锁死，保证不同环境可稳定复现
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def _clip_and_norm(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    arr = np.clip(np.asarray(probs, dtype=float), eps, 1.0)
    return arr / arr.sum(axis=1, keepdims=True)


def _multiclass_nll(probs: np.ndarray, y_idx: np.ndarray) -> float:
    p = _clip_and_norm(probs, eps=1e-12)
    return float(-np.mean(np.log(p[np.arange(len(y_idx)), y_idx])))


def _fit_temperature(probs: np.ndarray, y_idx: np.ndarray) -> float:
    """在训练折内部时间验证集上拟合单一温度系数 T > 0 以校准多分类概率。"""
    p = _clip_and_norm(probs, eps=1e-12)
    log_p = np.log(p)

    def obj(temp: float) -> float:
        scaled = log_p / temp
        scaled -= scaled.max(axis=1, keepdims=True)
        exp_s = np.exp(scaled)
        q = exp_s / exp_s.sum(axis=1, keepdims=True)
        return _multiclass_nll(q, y_idx)

    res = minimize_scalar(obj, bounds=(0.25, 5.0), method="bounded")
    return float(res.x) if res.success else 1.0


def _apply_temperature(probs: np.ndarray, temp: float) -> np.ndarray:
    p = _clip_and_norm(probs, eps=1e-12)
    scaled = np.log(p) / temp
    scaled -= scaled.max(axis=1, keepdims=True)
    exp_s = np.exp(scaled)
    return exp_s / exp_s.sum(axis=1, keepdims=True)


def _split_inner_temporal(
    train_df: pd.DataFrame,
    target_ym_col: str,
    val_months: int = 6,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """在滚动训练折内部严格按 target_ym 划出最后 val_months 个月作为内层时间验证集。"""
    uniq_yms = sorted(train_df[target_ym_col].astype(str).unique())
    if len(uniq_yms) <= val_months + 3:
        cut_idx = max(1, int(len(uniq_yms) * 0.75))
    else:
        cut_idx = len(uniq_yms) - val_months
    inner_end = uniq_yms[cut_idx - 1]
    inner_tr = train_df[train_df[target_ym_col].astype(str) <= inner_end]
    inner_va = train_df[train_df[target_ym_col].astype(str) > inner_end]
    return inner_tr, inner_va


class OriginConditionedLogitModel:
    """按起点状态分层的 L2 正则化多项逻辑回归（M1 与 M2 统一架构）。

    设计依据：
    - 当特征集合为空时，该模型退化为精确的 M0 经验迁移矩阵；
    - 按起点状态分层使各状态（如 S1/S2/S3/S4）拥有各自独立的行为与停留时长斜率，
      避免单一全局线性模型把不同起点的相反斜率相互抵消；
    - 超参数 C 严格通过训练折内部时间验证（最小化多分类 Log-Loss）自动选择，零测试集泄露。
    """

    def __init__(
        self,
        state_order: list[str],
        feature_cols: list[str],
        c_grid: list[float] | tuple[float, ...] = (0.02, 0.1, 0.5, 2.0, 10.0),
        smoothing_alpha: float = 0.001,
        inner_val_months: int = 6,
        random_state: int = 42,
    ) -> None:
        self.state_order = list(state_order)
        self.feature_cols = list(feature_cols)
        self.c_grid = [float(c) for c in c_grid]
        self.smoothing_alpha = float(smoothing_alpha)
        self.inner_val_months = int(inner_val_months)
        self.random_state = int(random_state)

        self.models_: dict[str, dict[str, Any]] = {}
        self.selected_c_: dict[str, float] = {}
        self.global_fallback_: np.ndarray | None = None

    def _fit_single_origin(
        self,
        sub_df: pd.DataFrame,
        target_col: str,
        c_val: float,
    ) -> dict[str, Any]:
        st_to_idx = {s: i for i, s in enumerate(self.state_order)}
        y_str = sub_df[target_col].astype(str).to_numpy()
        y_idx = np.array([st_to_idx[s] for s in y_str], dtype=int)
        uniq_cls = np.unique(y_idx)

        # 经验频率回退（用于仅出现 1 个目标类或极小样本的起点）
        counts = np.bincount(y_idx, minlength=len(self.state_order)).astype(float) + self.smoothing_alpha
        emp_probs = counts / counts.sum()

        if len(uniq_cls) < 2 or len(sub_df) < 20 or len(self.feature_cols) == 0:
            return {"kind": "empirical", "probs": emp_probs}

        x_raw = sub_df[self.feature_cols].to_numpy(dtype=float)
        # 剔除该起点子集内的常量列，避免无意义缩放
        stds = x_raw.std(axis=0)
        active_mask = stds > 1e-10
        if not np.any(active_mask):
            return {"kind": "empirical", "probs": emp_probs}

        scaler = StandardScaler()
        x_scaled = scaler.fit_transform(x_raw[:, active_mask])

        clf = LogisticRegression(
            C=c_val,
            solver="lbfgs",
            max_iter=600,
            random_state=self.random_state,
        )
        clf.fit(x_scaled, y_idx)
        return {
            "kind": "logit",
            "active_mask": active_mask,
            "scaler": scaler,
            "clf": clf,
            "classes": clf.classes_,
            "emp_probs": emp_probs,
        }

    def _predict_single_origin(self, bundle: dict[str, Any], sub_df: pd.DataFrame) -> np.ndarray:
        n = len(sub_df)
        k = len(self.state_order)
        if bundle["kind"] == "empirical":
            return np.tile(bundle["probs"], (n, 1))

        x_raw = sub_df[self.feature_cols].to_numpy(dtype=float)
        x_scaled = bundle["scaler"].transform(x_raw[:, bundle["active_mask"]])
        sub_p = bundle["clf"].predict_proba(x_scaled)

        out = np.full((n, k), self.smoothing_alpha / k, dtype=float)
        for col_i, cls_idx in enumerate(bundle["classes"]):
            out[:, int(cls_idx)] = sub_p[:, col_i]
        return _clip_and_norm(out, eps=1e-6)

    def fit(self, train_df: pd.DataFrame, target_col: str, target_ym_col: str) -> OriginConditionedLogitModel:
        st_to_idx = {s: i for i, s in enumerate(self.state_order)}
        g_counts = (
            train_df[target_col].value_counts().reindex(self.state_order, fill_value=0).astype(float)
            + self.smoothing_alpha
        )
        self.global_fallback_ = (g_counts / g_counts.sum()).to_numpy(dtype=float)

        inner_tr, inner_va = _split_inner_temporal(
            train_df, target_ym_col=target_ym_col, val_months=self.inner_val_months
        )

        self.models_ = {}
        self.selected_c_ = {}

        for o_st in self.state_order:
            sub_full = train_df[train_df["state"] == o_st]
            if len(sub_full) == 0:
                continue

            sub_tr = inner_tr[inner_tr["state"] == o_st]
            sub_va = inner_va[inner_va["state"] == o_st]

            best_c = self.c_grid[0]
            if len(self.c_grid) > 1 and len(sub_tr) >= 25 and len(sub_va) >= 10:
                va_y = np.array([st_to_idx[s] for s in sub_va[target_col].astype(str)], dtype=int)
                best_loss = np.inf
                for c_val in self.c_grid:
                    cand = self._fit_single_origin(sub_tr, target_col=target_col, c_val=c_val)
                    va_p = self._predict_single_origin(cand, sub_va)
                    loss = _multiclass_nll(va_p, va_y)
                    if loss < best_loss:
                        best_loss = loss
                        best_c = c_val

            self.selected_c_[o_st] = best_c
            self.models_[o_st] = self._fit_single_origin(sub_full, target_col=target_col, c_val=best_c)

        return self

    def predict_proba(self, test_df: pd.DataFrame) -> np.ndarray:
        if self.global_fallback_ is None:
            raise RuntimeError("模型尚未拟合")
        n = len(test_df)
        out = np.tile(self.global_fallback_, (n, 1))

        for o_st, bundle in self.models_.items():
            mask = (test_df["state"] == o_st).to_numpy()
            if not np.any(mask):
                continue
            out[mask] = self._predict_single_origin(bundle, test_df.loc[mask])
        return _clip_and_norm(out, eps=1e-6)

    def extract_coefficients(self) -> pd.DataFrame:
        """导出各起点状态模型的标准化逻辑回归系数（用于业务逻辑核查与解释）。"""
        rows: list[dict[str, Any]] = []
        for o_st, bundle in self.models_.items():
            if bundle["kind"] != "logit":
                continue
            active_cols = [c for c, m in zip(self.feature_cols, bundle["active_mask"], strict=True) if m]
            clf: LogisticRegression = bundle["clf"]
            classes = [int(c) for c in bundle["classes"]]
            coef = clf.coef_
            if len(classes) == 2:
                # 二分类情形 sklearn 仅返回正类（classes[1]）系数
                dest_st = self.state_order[classes[1]]
                for feat, w in zip(active_cols, coef[0], strict=True):
                    rows.append(
                        {
                            "origin_state": o_st,
                            "dest_state": dest_st,
                            "feature": feat,
                            "std_coef": round(float(w), 4),
                            "abs_coef": round(abs(float(w)), 4),
                            "selected_c": self.selected_c_.get(o_st, np.nan),
                        }
                    )
            else:
                for row_i, cls_idx in enumerate(classes):
                    dest_st = self.state_order[cls_idx]
                    for feat, w in zip(active_cols, coef[row_i], strict=True):
                        rows.append(
                            {
                                "origin_state": o_st,
                                "dest_state": dest_st,
                                "feature": feat,
                                "std_coef": round(float(w), 4),
                                "abs_coef": round(abs(float(w)), 4),
                                "selected_c": self.selected_c_.get(o_st, np.nan),
                            }
                        )
        df = pd.DataFrame(rows)
        if len(df) > 0:
            df = df.sort_values(["origin_state", "dest_state", "abs_coef"], ascending=[True, True, False]).reset_index(drop=True)
        return df


class CalibratedGBDTTransitionModel:
    """M3 非线性对照：强正则化 HistGradientBoosting + 训练折内时间验证温度校准。"""

    def __init__(
        self,
        state_order: list[str],
        feature_cols: list[str],
        max_depth: int = 3,
        learning_rate: float = 0.05,
        max_iter: int = 150,
        min_samples_leaf: int = 30,
        l2_regularization: float = 5.0,
        inner_val_months: int = 6,
        random_state: int = 42,
    ) -> None:
        self.state_order = list(state_order)
        self.feature_cols = list(feature_cols)
        self.max_depth = int(max_depth)
        self.learning_rate = float(learning_rate)
        self.max_iter = int(max_iter)
        self.min_samples_leaf = int(min_samples_leaf)
        self.l2_regularization = float(l2_regularization)
        self.inner_val_months = int(inner_val_months)
        self.random_state = int(random_state)

        self.clf_: HistGradientBoostingClassifier | None = None
        self.temperature_: float = 1.0
        self.classes_: np.ndarray | None = None

    def _build_matrix(self, df: pd.DataFrame) -> np.ndarray:
        origin_ohe = np.column_stack(
            [(df["state"] == st).to_numpy(dtype=float) for st in self.state_order]
        )
        x_feat = df[self.feature_cols].to_numpy(dtype=float)
        return np.hstack([origin_ohe, x_feat])

    def _make_clf(self) -> HistGradientBoostingClassifier:
        return HistGradientBoostingClassifier(
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            max_iter=self.max_iter,
            min_samples_leaf=self.min_samples_leaf,
            l2_regularization=self.l2_regularization,
            early_stopping=False,
            random_state=self.random_state,
        )

    def _expand_proba(self, clf: HistGradientBoostingClassifier, x: np.ndarray) -> np.ndarray:
        sub_p = clf.predict_proba(x)
        out = np.full((len(x), len(self.state_order)), 1e-6, dtype=float)
        for col_i, cls_idx in enumerate(clf.classes_):
            out[:, int(cls_idx)] = sub_p[:, col_i]
        return _clip_and_norm(out, eps=1e-6)

    def fit(self, train_df: pd.DataFrame, target_col: str, target_ym_col: str) -> CalibratedGBDTTransitionModel:
        st_to_idx = {s: i for i, s in enumerate(self.state_order)}

        # 1) 在训练折内层时间验证上拟合单一温度系数 T（防过自信）
        inner_tr, inner_va = _split_inner_temporal(
            train_df, target_ym_col=target_ym_col, val_months=self.inner_val_months
        )
        if len(inner_tr) >= 100 and len(inner_va) >= 50:
            y_itr = np.array([st_to_idx[s] for s in inner_tr[target_col].astype(str)], dtype=int)
            y_iva = np.array([st_to_idx[s] for s in inner_va[target_col].astype(str)], dtype=int)
            clf_inner = self._make_clf()
            clf_inner.fit(self._build_matrix(inner_tr), y_itr)
            va_p = self._expand_proba(clf_inner, self._build_matrix(inner_va))
            self.temperature_ = _fit_temperature(va_p, y_iva)
        else:
            self.temperature_ = 1.0

        # 2) 用全部训练集重拟合最终树模型
        y_full = np.array([st_to_idx[s] for s in train_df[target_col].astype(str)], dtype=int)
        clf_full = self._make_clf()
        clf_full.fit(self._build_matrix(train_df), y_full)
        self.clf_ = clf_full
        self.classes_ = clf_full.classes_
        return self

    def predict_proba(self, test_df: pd.DataFrame) -> np.ndarray:
        if self.clf_ is None:
            raise RuntimeError("模型尚未拟合")
        raw_p = self._expand_proba(self.clf_, self._build_matrix(test_df))
        return _apply_temperature(raw_p, self.temperature_)
