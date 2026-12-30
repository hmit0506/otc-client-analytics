# OTC Derivatives Client State Transition & Behavioral Analytics

[中文](README.md) | **English**

---

## 1. Project Overview

This repository provides a fully reproducible Python quantitative analytics framework for over-the-counter (OTC) equity derivatives clients, built from trade records, contract lifecycle events, account profiles, client rating histories, and daily market data. It systematically addresses three core questions:

1. **Current State Profiling**: What lifecycle state is each client currently in, and how are client counts, live notionals, and sojourn times distributed across states?
2. **Transition Dynamics**: How do clients transition over 1-, 3-, and 6-month horizons, and what is the statistical uncertainty around transition probabilities?
3. **Drivers & Early Warning Signals**: Do contract maturity schedules, knock-in/unwind stress, client attributes, and market regimes explain or provide early warning of client downgrade and reactivation?

The framework consists of three core analytical modules and a standalone research report:
- **Data Governance & State Analysis (`baseline`)**: End-to-end raw data quality audit (DQ-01 to DQ-09) and standalone standardized cleaning (100% notional and status reconciliation across 10,607 contracts); 5-state lifecycle taxonomy, state distributions, Kaplan-Meier sojourn times (with strict isolation of left-censored and right-censored spells), multi-horizon transition matrices, entity-level Cluster Bootstrap 95% CIs, and a 6-scenario sensitivity suite.
- **Internal-Feature Transition Forecasting (`advanced`)**: 34 zero-leakage internal features (7 state-duration + 27 internal business features) evaluated across 5 expanding-window walk-forward folds (27 out-of-sample months, 6,416 account-month observations), benchmarking four models (`M0` static Markov → `M1` state-duration baseline → `M2` origin-conditioned L2 logistic regression → `M3` temperature-calibrated HistGBDT) alongside forward incremental feature-group comparisons, achieving 3-month downgrade-to-empty early warning (`M2` AUROC `0.9015`, Top-20% capture `75.29%`, Lift `3.76x`).
- **Client & Market Drivers, Re-opening & Structural Decomposition (`deepening`)**: Adds 28 strictly causal client and market features (client profile, point-in-time rating change reasons, quarterly AUM strictly separating window coverage, `NaN` missingness, and `0.0` actual zero, plus market and client-weighted underlying regimes), validated via both forward incremental addition and leave-one-block-out ablation on the exact 5-fold benchmark; improves dormant reactivation ranking (`M5` 3m reactivation PR-AUC `0.1597` vs `M2` `0.0711`, AUROC `0.7974`, Top-20% capture `61.54%`, Lift `3.08x`), alongside 30/60/90-day post-maturity/knock-out re-opening stratification across 7,691 exits and exact Kitagawa decomposition of the 2025–2026 `S2` exit-rate rise.
- **Research Report**: Provides a 10-page research report [OTC_Client_State_Transition_Final_Report.pdf](reports/OTC_Client_State_Transition_Final_Report.pdf) (with reproducible XeLaTeX source [final_report.tex](reports/final_report.tex) and harmonized figures in `reports/report_figures/`), including 6 anonymized out-of-sample case timelines and three actionable account lists as of `2026-09-30` (17 priority active/on-book accounts holding RMB 2.182 bn notional, 7 high-potential dormant accounts, and 66 zero-AUM deep-dormancy accounts for low-frequency follow-up).

> Note: All datasets in this repository are synthetically generated for quantitative research and engineering demonstration and do not correspond to any real clients, institutions, or transactions.

---

## 2. Directory Structure

```text
OTC_Client_Analytics/
├── README.md                      # Primary documentation (Chinese)
├── README.en.md                   # Documentation (English)
├── pyproject.toml                 # Python package metadata and dependencies
├── requirements.txt               # Runtime requirements
├── .gitignore                     # Git ignore rules
├── configs/
│   ├── baseline.yaml              # Baseline methodology & parameter configuration
│   ├── advanced.yaml              # Advanced targets, walk-forward splits, metrics, and feature blocks
│   └── deepening.yaml             # Deepening exogenous blocks, dual block tests, and rollover config
├── data/
│   ├── raw/                       # Synthetic raw datasets & data dictionary (read-only)
│   ├── interim/
│   │   ├── audit/                 # Full raw-data audit tables & anomaly extracts
│   │   └── cleaned/               # Standalone cleaned data copies & objective monthly behavior panel
│   └── processed/                 # State panel, 34/62-feature panels, OOF predictions, rollover & case indices
├── src/
│   └── otc_client_analytics/      # Core reusable Python package
│       ├── config.py              # Project paths and YAML config loader
│       ├── data/                  # Data ingestion, audit, standardization, and behavior panel
│       ├── states/                # State definitions, distributions, KM sojourn times, and transitions
│       ├── models/                # Causal endogenous/exogenous features, walk-forward eval, M0-M5 & rollover
│       ├── validation/            # Cluster Bootstrap CIs, sensitivity suite, and boundary diagnostics
│       └── visualization/         # Baseline, advanced, and deepening figures & anonymized client trajectories
├── scripts/
│   ├── run_data_audit.py          # Full raw-data audit CLI
│   ├── run_cleaning.py            # Standalone cleaned-copy generator CLI
│   ├── run_baseline.py            # End-to-end reproducible baseline CLI
│   ├── run_advanced.py            # Advanced features, M0-M3 comparison, incremental blocks & plotting CLI
│   └── run_deepening.py           # Deepening exogenous features, M4/M5, dual block tests, rollover & plotting CLI
├── tests/                         # Reconciliation, 6-table causality, doc rendering, and regression tests
├── docs/
│   ├── data_audit_log.md          # Data quality audit & anomaly remediation report (DQ-01 to DQ-09)
│   ├── methodology_baseline.md    # Baseline methodology, statistical formulas, and empirical results
│   ├── methodology_advanced.md    # Advanced zero-leakage modeling, evaluation, and case studies
│   └── methodology_deepening.md   # Deepening exogenous drivers, dual block tests, rollover & S2 attribution
└── reports/                       # Research report and exported artifacts
    ├── final_report.tex           # Reproducible XeLaTeX source for the 10-page research report
    ├── OTC_Client_State_Transition_Final_Report.pdf  # 10-page research report (PDF)
    ├── report_figures/            # Harmonized high-resolution figures for the research report (fig1-fig8)
    ├── figures/                   # Pipeline figures (baseline fig00-fig05, advanced fig06-fig09, deepening fig10-fig13)
    └── tables/                    # Exported summary, forward incremental, ablation, re-opening & drift tables
```

### Raw Data Inventory (`data/raw/`, Read-Only)

Observation window begins on `2022-01-04`; extraction cut-off is EOD `2026-09-30`:

| File | Description | Granularity |
| :--- | :--- | :--- |
| `trades.csv` | Trade records (`SYS_A` / `SYS_B`, 6 OTC product types) | One row per trade |
| `lifecycle_events.csv` | Contract lifecycle events (new, partial unwind, knock-in/out, maturity, early termination, cancel, transfer) | One row per event |
| `opening_positions_20220104.csv` | Live contracts at start of `2022-01-04` | One row per contract |
| `accounts.csv` | Account master table (cut-off date snapshot) | One row per account |
| `account_profile_quarterly.csv` | Quarterly account profiles (AUM & rating, from `2023-06-30`) | Account × quarter-end |
| `client_rating_changes.csv` | Client rating initialization and adjustment history | One row per rating change |
| `market_daily.csv` | Daily underlying closes (`IDX_A/B/C/H`, `CMD_AU`) and FX rates (`USDCNY`, `HKDCNY`) | One row per trading day |
| `trading_calendar.csv` | SSE trading calendar (`2020-07-01` to `2026-12-31`) | One row per calendar day |
| `数据说明.xlsx` | Data overview, file inventory, and field dictionary | Metadata workbook |

---

## 3. Environment Requirements

- **OS**: macOS / Linux / Windows
- **Python**: `>= 3.11`
- **Virtual Environment**: Use a dedicated project `.venv` to isolate dependencies.

### Installation

Run from the project root:

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

# 2. Upgrade pip and install the package in editable mode with dev tools
pip install --upgrade pip
pip install -e ".[dev]"
```

Alternatively, install runtime dependencies directly:

```bash
pip install -r requirements.txt
```

---

## 4. Usage & Reproducibility

### 4.1 Tests & Linting

Run the test suite (covering read-only raw data checks, 100% contract notional reconciliation, future-truncation causality checks, and pipeline regressions) and static linting:

```bash
pytest
ruff check src tests scripts
```

### 4.2 End-to-End Pipeline Execution

Every intermediate dataset, summary table, and figure can be deterministically reproduced from read-only `data/raw/`:

```bash
# 1. Run full raw data quality audit & event semantics dictionary (-> data/interim/audit/)
python scripts/run_data_audit.py

# 2. Generate standalone cleaned data copies (-> data/interim/cleaned/)
python scripts/run_cleaning.py

# 3. Run full baseline pipeline: state panel, distributions, KM sojourn times, transition matrices,
#    entity-level Cluster Bootstrap CIs, sensitivity suite, diagnostics, and charts
python scripts/run_baseline.py --config configs/baseline.yaml

# 4. Run full advanced pipeline: 34 causal features, 5-fold walk-forward M0-M3 comparison,
#    forward incremental block analysis, paired Cluster Bootstrap tests, and diagnostic figures
python scripts/run_advanced.py --config configs/advanced.yaml --stage full

# 5. Run full deepening pipeline: 28 exogenous features, M4/M5 comparison, forward incremental &
#    leave-one-block-out ablation, post-exit rollover & S2 Kitagawa attribution, and fig10-fig13
python scripts/run_deepening.py --config configs/deepening.yaml --stage full

# 6. (Optional) Recompile the 10-page research report from source (requires XeLaTeX + CJK fonts)
cd reports && xelatex final_report.tex && xelatex final_report.tex
```

### 4.3 Configuration-Driven Specification

Core definitions and modeling parameters—including entity aggregation (`entity_level`), state taxonomy (`scheme`), dormancy threshold (`dormant_max_months`), FX valuation mode (`fx_mode`), and orphan-event handling (`include_reconstructed_orphans`)—are declared in YAML files under `configs/`. Passing a modified configuration file via `--config` reproduces full downstream outputs under alternative assumptions. The baseline CLI also supports inline `--set` overrides and `--output-dir` redirection without modifying repository files:

```bash
# Example: override dormancy cap to 12 months and isolate outputs
python scripts/run_baseline.py --config configs/baseline.yaml --set states.dormant_max_months=12 --output-dir /tmp/otc_12m

# Example: switch to manager-level aggregation (171 managers) and trade-date FX
python scripts/run_baseline.py --config configs/baseline.yaml --set data.entity_level=manager --set data.fx_mode=trade_date --output-dir /tmp/otc_mgr
```

---

## 5. Data & Methodology Principles

- **Read-Only Raw Data**: Files under `data/raw/` remain strictly read-only; all cleaned copies and analytical panels are materialized separately under `data/interim/` and `data/processed/`.
- **Explicit Specification**: Client entity scope, observation frequency, state rules, prediction horizons, and evaluation metrics are explicitly declared in `configs/` and `docs/`, decoupled from modeling scripts.
- **Strict Point-in-Time Anti-Leakage**: Cut-off snapshot attributes (such as current business permission status, current AUM, and current rating in `accounts.csv`) are permanently excluded from historical feature construction, and all temporal features are verified via future-truncation causality tests.
