# OTC Derivatives Client State Transition & Behavioral Analytics

[中文](README.md) | **English**

---

## 1. Project Purpose

This project builds a reproducible Python analytics framework for over-the-counter (OTC) equity derivatives clients based on transaction records, contract lifecycle events, account profiles, client rating histories, and daily market data. It systematically addresses three core business questions:

1. **Current State**: What behavioral/lifecycle state is each client currently in, and how are states distributed and sustained over time?
2. **Transition Dynamics**: How are clients likely to transition across states, and what is the statistical uncertainty around those transitions?
3. **Drivers & Early Signals**: Which client attributes, product exposures, and market regimes explain or provide early warning of state transitions?

The work progresses through three stages:
- **Baseline**: Establish data audit & methodology definitions, define client states, and reproducibly compute state distributions, sojourn times, transition matrices, and uncertainty estimates.
- **Intermediate**: Introduce a principled enhancement (e.g., HMM/HSMM, change-point detection, or supervised transition prediction) under locked definitions and evaluation metrics, rigorously benchmarked against the baseline.
- **Advanced**: Incorporate client covariates and market conditions to identify transition drivers, culminating in verifiable client-management insights, anonymized client case timelines, and a final report.

> Note: The raw dataset is synthetically generated for research purposes and does not correspond to any real clients, institutions, or transactions.

---

## 2. Directory Structure

```text
OTC_Client_Analytics/
├── Question.docx                  # Problem statement (read-only)
├── README.md                      # Primary documentation (Chinese)
├── README.en.md                   # Reference documentation (English)
├── pyproject.toml                 # Python package metadata and dependencies
├── requirements.txt               # Pip requirements list
├── .gitignore                     # Git ignore rules
├── configs/
│   └── baseline.yaml              # Baseline methodology & parameters (reproducible via --config)
├── data/
│   ├── raw/                       # Raw datasets & data dictionary (strictly read-only, version-controlled)
│   ├── interim/
│   │   ├── audit/                 # Full raw-data audit tables & anomaly extracts
│   │   └── cleaned/               # Standalone cleaned data copies & objective monthly behavior panel
│   └── processed/                 # State panel, sojourn spells, and anonymized case index
├── src/
│   └── otc_client_analytics/      # Core reusable Python package
│       ├── config.py              # Project paths and YAML config loader
│       ├── data/                  # Data ingestion, audit, standardization, and behavior panel
│       ├── states/                # State definitions, distributions, KM sojourn times, and transitions
│       ├── models/                # Advanced state models, transition prediction, and driver analysis
│       ├── validation/            # Cluster Bootstrap CIs, sensitivity suite, and boundary diagnostics
│       └── visualization/         # Standardized charts and anonymized client timeline plots
├── scripts/
│   ├── run_data_audit.py          # Full raw-data audit CLI
│   ├── run_cleaning.py            # Standalone cleaned-copy generator CLI
│   └── run_baseline.py            # End-to-end reproducible baseline CLI
├── notebooks/                     # Exploratory notebooks (scratch only; reusable logic lives in src/)
├── tests/                         # Setup, reconciliation, and baseline invariant unit tests
├── docs/
│   ├── data_audit_log.md          # Data quality audit & anomaly registry (DQ-01 to DQ-09)
│   └── methodology_baseline.md    # Methodology specification & baseline findings
└── reports/                       # Final report, presentation materials, and exported outputs
    ├── figures/                   # Exported figures (fig01 to fig05)
    └── tables/                    # Exported summary & diagnostic tables
```

### Raw Data Inventory (`data/raw/`, Read-Only)

Observation window starts on `2022-01-04`; data extraction cut-off is EOD `2026-09-30`:

| File | Description | Granularity |
| :--- | :--- | :--- |
| `trades.csv` | Trade records (`SYS_A` / `SYS_B`, 6 OTC product types) | One row per trade |
| `lifecycle_events.csv` | Contract lifecycle events (new, partial unwind, knock-in/out, maturity, early termination, cancel, transfer) | One row per event |
| `opening_positions_20220104.csv` | Live contracts at start of `2022-01-04` | One row per contract |
| `accounts.csv` | Account master table (snapshot as of extraction date) | One row per account |
| `account_profile_quarterly.csv` | Quarterly account profiles (AUM & rating, from `2023-06-30`) | Account × quarter-end |
| `client_rating_changes.csv` | Client rating initialization and adjustment history | One row per rating change |
| `market_daily.csv` | Daily underlying closes (`IDX_A/B/C/H`, `CMD_AU`) and FX rates (`USDCNY`, `HKDCNY`) | One row per trading day |
| `trading_calendar.csv` | SSE trading calendar (`2020-07-01` to `2026-12-31`) | One row per calendar day |
| `数据说明.xlsx` | Data overview, file inventory, and field dictionary | Metadata workbook |

---

## 3. Environment Requirements

- **OS**: macOS / Linux / Windows
- **Python**: `>= 3.11`
- **Virtual Environment**: Use a dedicated project `.venv` to avoid polluting the system Python installation.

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

Alternatively, install runtime requirements directly:

```bash
pip install -r requirements.txt
```

---

## 4. How to Run

### 4.1 Environment & Raw Data Integrity Check

With the project scaffolding and read-only data guard in place, run the test suite to verify the setup:

```bash
pytest
```

### 4.2 End-to-End Reproducible Baseline Pipeline

Every intermediate table, metric, and figure can be deterministically reproduced from read-only `data/raw/`:

```bash
# 1. Run full raw data quality audit & event semantics dictionary (-> data/interim/audit/)
python scripts/run_data_audit.py

# 2. Generate standalone cleaned data copies (-> data/interim/cleaned/)
python scripts/run_cleaning.py

# 3. Run full baseline pipeline: state panel, distributions, KM sojourn times, transition matrices,
#    entity-level Cluster Bootstrap CIs, sensitivity suite, diagnostics, and charts
python scripts/run_baseline.py --config configs/baseline.yaml
```

To recalculate under alternative assumptions (e.g., `entity_level: manager`, `dormant_max_months: 12`, `scheme: 6_state`, or `include_reconstructed_orphans: false`), pass a custom YAML file via `--config`.

---

## 5. Data & Methodology Governance

- **Read-Only Raw Data**: Files under `data/raw/` are strictly read-only and must never be modified in place.
- **Definitions Before Modeling**: Client entity scope, observation frequency, state definitions, prediction targets, and primary metrics are locked and documented in `docs/` prior to model comparison; any subsequent revision is logged and re-validated.
- **Leakage Prevention**: Extraction-date snapshot fields (such as current business permission status, current AUM, and current rating in `accounts.csv`) are excluded from historical point-in-time features.
