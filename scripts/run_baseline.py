"""基础版端到端可复现分析入口脚本（支持 --config 参数化重算）。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from otc_client_analytics.config import (
    DEFAULT_BASELINE_CONFIG,
    INTERIM_DATA_DIR,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    load_yaml_config,
)
from otc_client_analytics.data.cleaning import clean_raw_dataset
from otc_client_analytics.data.panel import build_monthly_behavior_panel
from otc_client_analytics.states.definitions import (
    assign_states,
    extract_state_spells,
    get_state_order,
)
from otc_client_analytics.states.metrics import (
    compute_sojourn_summary,
    compute_state_distributions,
    compute_transition_matrices,
)
from otc_client_analytics.validation.diagnostics import (
    diagnose_duration_dependence,
    diagnose_time_homogeneity,
)
from otc_client_analytics.validation.sensitivity import run_sensitivity_suite
from otc_client_analytics.validation.uncertainty import cluster_bootstrap_baseline
from otc_client_analytics.visualization.baseline_plots import (
    plot_anonymized_client_timelines,
    plot_sensitivity_comparison,
    plot_sojourn_km_curves,
    plot_state_definition_rationale,
    plot_state_distribution_over_time,
    plot_transition_matrix_heatmap,
    select_representative_cases,
)


def _resolve_dir(path_str: str) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def _apply_cli_overrides(
    cfg: dict[str, Any],
    overrides: list[str] | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """将命令行 --set section.key=value 与 --output-dir 覆盖应用到配置副本（不改原 YAML）。"""
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"--set 参数格式必须为 section.key=value，收到: {item!r}")
        key_path, raw_val = item.split("=", 1)
        keys = [k.strip() for k in key_path.split(".") if k.strip()]
        if not keys:
            raise ValueError(f"--set 键名不能为空: {item!r}")
        cur: Any = cfg
        for k in keys[:-1]:
            if not isinstance(cur, dict) or k not in cur:
                raise KeyError(f"配置中不存在路径 {key_path!r}（卡在 {k!r}）")
            cur = cur[k]
        if not isinstance(cur, dict) or keys[-1] not in cur:
            raise KeyError(f"配置中不存在参数 {key_path!r}")
        cur[keys[-1]] = yaml.safe_load(raw_val)

    if output_dir is not None:
        base_out = output_dir if output_dir.is_absolute() else (PROJECT_ROOT / output_dir)
        cfg["outputs"]["processed_dir"] = str(base_out / "processed")
        cfg["outputs"]["tables_dir"] = str(base_out / "tables")
        cfg["outputs"]["figures_dir"] = str(base_out / "figures")
    return cfg


def run_baseline_pipeline(
    config_path: Path | str = DEFAULT_BASELINE_CONFIG,
    overrides: list[str] | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """从原始只读数据一键运行基础版全流程（清洗 → 状态面板 → 分布/停留/迁移/CI → 敏感性/诊断 → 图表）。"""
    cfg = _apply_cli_overrides(load_yaml_config(config_path), overrides=overrides, output_dir=output_dir)
    data_cfg = cfg["data"]
    st_cfg = cfg["states"]
    tr_cfg = cfg["transitions"]
    unc_cfg = cfg["uncertainty"]
    out_cfg = cfg["outputs"]

    processed_dir = _resolve_dir(out_cfg["processed_dir"])
    tables_dir = _resolve_dir(out_cfg["tables_dir"])
    figures_dir = _resolve_dir(out_cfg["figures_dir"])
    for d in (processed_dir, tables_dir, figures_dir):
        d.mkdir(parents=True, exist_ok=True)

    entity_level = data_cfg["entity_level"]
    id_col = "entity_id" if entity_level == "account" else "manager_id"
    state_order = get_state_order(st_cfg["scheme"])

    # 1) 从原始只读数据生成独立清洗副本（若输出已重定向到临时目录，则仅在内存清洗不改写仓库目录）
    clean_out = (
        INTERIM_DATA_DIR / "cleaned"
        if processed_dir.resolve() == PROCESSED_DATA_DIR.resolve()
        else None
    )
    cleaned = clean_raw_dataset(output_dir=clean_out)

    # 2) 构建客观月度行为面板并分配互斥完备的客户状态
    behavior_panel = build_monthly_behavior_panel(
        cleaned,
        entity_level=entity_level,
        fx_mode=data_cfg["fx_mode"],
        include_reconstructed_orphans=bool(data_cfg["include_reconstructed_orphans"]),
    )
    state_panel = assign_states(behavior_panel, st_cfg)
    spells = extract_state_spells(state_panel, id_col=id_col)

    state_panel.to_csv(processed_dir / "client_monthly_state_panel.csv", index=False)
    spells.to_csv(processed_dir / "client_state_spells.csv", index=False)

    # 3) 状态分布 + 停留时间（KM 估计）+ 多步迁移矩阵
    dist_summary, monthly_counts, monthly_notional_yi = compute_state_distributions(
        state_panel, state_order=state_order, id_col=id_col
    )
    sojourn_summary, km_curves = compute_sojourn_summary(
        spells,
        state_order=state_order,
        id_col=id_col,
        ci_level=float(unc_cfg["ci_level"]),
        rmst_horizon=int(unc_cfg["rmst_horizon_months"]),
    )

    primary_step = int(tr_cfg["primary_step_months"])
    trans_probs: dict[int, pd.DataFrame] = {}
    for step in tr_cfg["diagnostic_steps_months"]:
        probs_s, counts_s, uniq_s = compute_transition_matrices(
            state_panel, state_order=state_order, id_col=id_col, step=int(step)
        )
        trans_probs[int(step)] = probs_s
        probs_s.round(4).to_csv(tables_dir / f"baseline_transition_prob_{step}m.csv")
        counts_s.to_csv(tables_dir / f"baseline_transition_counts_{step}m.csv")
        uniq_s.to_csv(tables_dir / f"baseline_transition_unique_entities_{step}m.csv")

    # 4) 客户实体级 Cluster Bootstrap 95% 置信区间
    dist_ci, trans_ci = cluster_bootstrap_baseline(
        state_panel,
        state_order=state_order,
        id_col=id_col,
        step=primary_step,
        n_resamples=int(unc_cfg["bootstrap_resamples"]),
        ci_level=float(unc_cfg["ci_level"]),
        seed=int(unc_cfg["bootstrap_seed"]),
        low_sample_min_transitions=int(tr_cfg["low_sample_min_transitions"]),
        low_sample_min_entities=int(tr_cfg["low_sample_min_entities"]),
    )

    # 合并状态分布与 Bootstrap CI
    dist_full = dist_summary.merge(
        dist_ci[
            [
                "state",
                "pooled_se_pct",
                "pooled_ci_low_pct",
                "pooled_ci_high_pct",
                "latest_se_pct",
                "latest_ci_low_pct",
                "latest_ci_high_pct",
            ]
        ],
        on="state",
        how="left",
    )

    dist_full.to_csv(tables_dir / "baseline_state_distribution_summary.csv", index=False)
    monthly_counts.to_csv(tables_dir / "baseline_state_monthly_counts.csv", index=False)
    monthly_notional_yi.to_csv(tables_dir / "baseline_state_monthly_notional_yi.csv", index=False)
    sojourn_summary.to_csv(tables_dir / "baseline_sojourn_summary.csv", index=False)
    km_curves.to_csv(tables_dir / "baseline_sojourn_km_curves.csv", index=False)
    trans_ci.to_csv(tables_dir / f"baseline_transition_ci_{primary_step}m.csv", index=False)

    # 5) 关键口径敏感性对比 + 方法边界初诊（时间齐次性 & 时长依赖性）
    sens_df = run_sensitivity_suite(cleaned, cfg)
    sens_df.to_csv(tables_dir / "baseline_sensitivity_comparison.csv", index=False)

    yearly_trans, hom_tests = diagnose_time_homogeneity(
        state_panel, state_order=state_order, id_col=id_col
    )
    dur_dep = diagnose_duration_dependence(state_panel, spells, id_col=id_col)
    yearly_trans.to_csv(tables_dir / "diagnostic_yearly_transitions.csv", index=False)
    hom_tests.to_csv(tables_dir / "diagnostic_time_homogeneity_tests.csv", index=False)
    dur_dep.to_csv(tables_dir / "diagnostic_duration_dependence.csv", index=False)

    # 6) 典型匿名客户案例挑选与留痕（映射表存 data/processed/，图表严格匿名）
    cases = select_representative_cases(state_panel, cleaned.accounts_clean, id_col=id_col)
    pd.DataFrame(cases).to_csv(processed_dir / "case_study_selection.csv", index=False)

    # 7) 生成 6 张基础版核心图表（含 fig00 状态定义实证依据图）
    if 1 in trans_probs and 3 in trans_probs and st_cfg["scheme"] == "5_state":
        plot_state_definition_rationale(
            state_panel=state_panel,
            trans_1m_prob=trans_probs[1],
            trans_3m_prob=trans_probs[3],
            output_path=figures_dir / "fig00_state_definition_rationale.png",
            id_col=id_col,
        )
    plot_state_distribution_over_time(
        monthly_counts, state_order, figures_dir / "fig01_state_distribution_over_time.png"
    )
    plot_transition_matrix_heatmap(
        trans_ci,
        state_order,
        figures_dir / "fig02_transition_matrix_1m_ci.png",
        step_months=primary_step,
    )
    plot_sojourn_km_curves(
        km_curves, sojourn_summary, state_order, figures_dir / "fig03_sojourn_km_curves.png"
    )
    plot_anonymized_client_timelines(
        state_panel,
        cases,
        state_order,
        figures_dir / "fig04_anonymized_client_timelines.png",
        id_col=id_col,
    )
    plot_sensitivity_comparison(sens_df, figures_dir / "fig05_sensitivity_comparison.png")

    run_meta: dict[str, Any] = {
        "config_name": cfg.get("name"),
        "scheme": st_cfg["scheme"],
        "entity_level": entity_level,
        "fx_mode": data_cfg["fx_mode"],
        "active_window_months": int(st_cfg["active_window_months"]),
        "dormant_max_months": int(st_cfg["dormant_max_months"]),
        "include_reconstructed_orphans": bool(data_cfg["include_reconstructed_orphans"]),
        "entities": int(state_panel[id_col].nunique()),
        "entity_months": len(state_panel),
        "total_spells": len(spells),
        "incident_spells": int((~spells["is_left_censored"]).sum()),
        "left_censored_spells": int(spells["is_left_censored"].sum()),
        "latest_ym": str(state_panel["ym"].max()),
        "latest_state_shares_pct": {
            str(r.state): round(float(r.latest_share_pct), 2)
            for r in dist_full.itertuples(index=False)
        },
        "km_median_months": {
            str(r.state): (None if pd.isna(r.km_median_m) else float(r.km_median_m))
            for r in sojourn_summary.itertuples(index=False)
        },
        "selected_cases": cases,
    }
    with open(processed_dir / "baseline_run_summary.json", "w", encoding="utf-8") as f:
        json.dump(run_meta, f, ensure_ascii=False, indent=2)

    return run_meta


def main() -> None:
    parser = argparse.ArgumentParser(description="运行基础版客户状态迁移与行为分析全流程")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_BASELINE_CONFIG,
        help="口径配置文件路径（默认 configs/baseline.yaml）",
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="SECTION.KEY=VALUE",
        help="临时覆盖单个口径参数（可重复传入，例如 --set states.dormant_max_months=12 --set data.entity_level=manager）",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="将全部输出重定向至独立目录（自动生成 processed/tables/figures 子目录，不覆盖主仓库结果）",
    )
    args = parser.parse_args()
    meta = run_baseline_pipeline(
        config_path=args.config,
        overrides=args.overrides,
        output_dir=args.output_dir,
    )
    print("基础版全流程执行完毕：")
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
