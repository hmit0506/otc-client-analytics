# 场外衍生品客户状态迁移与行为分析

**中文** | [English](README.en.md)

---

## 1. 项目目的

本项目基于场外衍生品（OTC Derivatives）客户的逐笔交易记录、合约生命周期事件、账户画像、客户分类评级及同期市场数据，构建一套可完全从原始数据复现的 Python 分析框架，系统回答三个核心业务问题：

1. **当前状态刻画**：客户目前处于什么状态？各状态的客户分布与停留特征如何？
2. **动态迁移分析**：客户状态接下来可能如何变化？迁移概率及其不确定性有多大？
3. **驱动与预警因素**：哪些客户特征、产品结构或市场环境变化能够解释或提前提示状态迁移？

项目按三阶段递进推进：
- **基础版**：明确数据口径与异常核验，定义客户状态，可复现地输出状态分布、停留时间、迁移矩阵及不确定性说明。
- **进阶版**：在统一口径与评估指标下，引入增强建模路线（如隐马尔可夫模型、变点检测或监督式迁移预测）并与基础版进行严格对比。
- **深化版**：结合客户特征与市场环境分析状态迁移的影响因素，形成可核实的客户经营线索、典型匿名客户案例时间线及终期报告。

> 说明：原始数据集为模拟生成，仅用于研究与分析，不对应任何真实客户、机构或交易。

---

## 2. 目录结构

```text
OTC_Client_Analytics/
├── Question.docx                  # 课题题目说明（只读）
├── README.md                      # 项目说明（中文主文档）
├── README.en.md                   # 项目说明（英文参考版）
├── pyproject.toml                 # Python 项目配置与依赖声明
├── requirements.txt               # 依赖清单
├── .gitignore                     # Git 忽略规则
├── configs/
│   ├── baseline.yaml              # 基础版口径与参数配置（支持 --config 参数化重算）
│   └── advanced.yaml              # 进阶版预测目标、滚动切分、指标与特征配置
├── data/
│   ├── raw/                       # 原始数据与《数据说明.xlsx》（严格只读，纳入版本控制）
│   ├── interim/
│   │   ├── audit/                 # 原始数据全量审计附表与异常明细
│   │   └── cleaned/               # 独立标准化清洗副本与客观月度行为面板
│   └── processed/                 # 状态面板、特征宽表、样本外 OOF 预测与案例索引
├── src/
│   └── otc_client_analytics/      # 核心可复用 Python 包
│       ├── config.py              # 路径与 YAML 配置加载
│       ├── data/                  # 原始数据加载、审计、标准化清洗与行为面板
│       ├── states/                # 客户状态定义、分布、停留时间(KM)与迁移矩阵
│       ├── models/                # 进阶特征工程、扩展窗口滚动验证与 M0-M3 迁移预测模型
│       ├── validation/            # Cluster Bootstrap 不确定性、敏感性与边界诊断
│       └── visualization/         # 基础版与进阶版研报图表及匿名客户时间线可视化
├── scripts/
│   ├── run_data_audit.py          # 全量数据审计入口
│   ├── run_cleaning.py            # 独立清洗副本生成入口
│   ├── run_baseline.py            # 基础版端到端复现入口
│   └── run_advanced.py            # 进阶版特征、四级模型嵌套对比与出图入口
├── notebooks/                     # 探索性分析 Notebook（仅作辅助草稿，核心逻辑沉淀于 src/）
├── tests/                         # 环境、清洗钩稽、因果防泄露与模型可复现单元测试
├── docs/
│   ├── data_audit_log.md          # 数据质量审计与异常清单（DQ-01 ～ DQ-09）
│   ├── methodology_baseline.md    # 口径说明与基础版分析结果
│   └── methodology_advanced.md    # 进阶版方法与对比验证报告
└── reports/                       # 终期报告、答辩材料及导出产物
    ├── figures/                   # 导出图表（基础版 fig01～fig05，进阶版 fig06～fig09）
    └── tables/                    # 导出统计、增量对照与诊断表
```

### 原始数据清单（`data/raw/`，只读）

观察窗口自 `2022-01-04` 起，数据提取日为 `2026-09-30` 日终：

| 文件名 | 内容说明 | 粒度 |
| :--- | :--- | :--- |
| `trades.csv` | 交易记录（含 `SYS_A` / `SYS_B`、6 类场外产品） | 每笔交易一行 |
| `lifecycle_events.csv` | 合约生命周期事件（新建、部分平仓、敲入/敲出、到期、提前终止、撤销、转入/转出） | 每个事件一行 |
| `opening_positions_20220104.csv` | `2022-01-04` 日初存续合约 | 每笔合约一行 |
| `accounts.csv` | 账户基础信息（提取日当前状态） | 每个账户一行 |
| `account_profile_quarterly.csv` | 账户季度画像（AUM 与季末评级，`2023-06-30` 起） | 账户 × 季末 |
| `client_rating_changes.csv` | 客户分类评级调整记录 | 每次调整一行 |
| `market_daily.csv` | 标的收盘价（`IDX_A/B/C/H`、`CMD_AU`）与汇率（`USDCNY`、`HKDCNY`） | 每个交易日一行 |
| `trading_calendar.csv` | 上交所交易日历（`2020-07-01` 至 `2026-12-31`） | 每个自然日一行 |
| `数据说明.xlsx` | 数据背景、文件清单与字段说明 | 元数据文档 |

---

## 3. 环境要求

- **操作系统**：macOS / Linux / Windows
- **Python 版本**：Python `>= 3.11`
- **依赖管理**：推荐使用独立虚拟环境（`.venv`），避免污染系统 Python 环境。

### 环境安装

在项目根目录下执行：

```bash
# 1. 创建并激活虚拟环境
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

# 2. 升级 pip 并以可编辑模式安装本项目及依赖
pip install --upgrade pip
pip install -e ".[dev]"
```

若仅需安装基础运行依赖，也可使用：

```bash
pip install -r requirements.txt
```

---

## 4. 运行方式

### 4.1 基础环境与原始数据完整性检查

当前已完成项目工程架构与原始数据只读保护配置，可运行测试套件验证环境及原始数据就绪情况：

```bash
pytest
```

### 4.2 基础版全流程一键复现

所有核心产出均可直接从 `data/raw/` 端到端重算（不修改原始数据）：

```bash
# 1. 全量数据质量审计与事件语义字典（输出至 data/interim/audit/）
python scripts/run_data_audit.py

# 2. 生成独立标准化清洗数据副本（输出至 data/interim/cleaned/）
python scripts/run_cleaning.py

# 3. 运行基础版全流程：状态面板、分布、停留时间(KM)、迁移矩阵、Cluster Bootstrap CI、敏感性与图表
python scripts/run_baseline.py --config configs/baseline.yaml

# 4. 运行进阶版全流程：零泄露 34 维特征、5 折滚动验证、M0-M3 四级嵌套对比、显著性检验与图表
python scripts/run_advanced.py --config configs/advanced.yaml --stage full
```

如需在答辩或敏感性分析时切换口径（例如修改 `entity_level` 为 `manager`、将 `dormant_max_months` 改为 `12`、切换 `scheme` 为 `6_state` 或关闭 `include_reconstructed_orphans`），只需复制并修改一份 YAML 配置文件后通过 `--config` 指定路径重新运行即可。

---

## 5. 数据与口径管理原则

- **原始数据只读**：`data/raw/` 下所有文件均保持只读，禁止任何脚本直接写回或修改原始数据。
- **先定口径后建模型**：客户主体、观察频率、状态定义、预测目标和核心评价指标在模型比较前确定并归档于 `docs/`；后续调整须记录变更原因并重新验证。
- **严防前视偏差**：仅包含提取日快照的字段（如 `accounts.csv` 中的当前业务权限、当前规模与当前评级）不直接作为历史时点特征使用。
