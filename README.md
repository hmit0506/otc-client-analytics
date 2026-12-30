# 场外衍生品客户状态迁移与行为分析

**中文** | [English](README.en.md)

---

## 1. 项目概述

本项目基于场外衍生品（OTC Derivatives）客户的逐笔交易记录、合约生命周期事件、账户画像、客户分类评级及同期市场数据，构建了一套从原始数据全链路可复现的 Python 量化研究框架，系统回答三个核心业务问题：

1. **当前状态刻画**：客户目前处于什么生命周期状态？各状态的数量分布、名义本金占比与停留时长特征如何？
2. **动态迁移分析**：客户状态在未来 1 个月、3 个月及 6 个月如何迁移？迁移概率及其统计不确定性有多大？
3. **驱动与预警信号**：合约到期结构、敲入与平仓压力、客户属性及市场环境变化能否解释或提前提示账户转为空仓或恢复活跃？

本项目已全部完结，按三阶段递进构建并形成正式终期研究报告：
- **基础版（已完成）**：完成全量原始数据审计（识别并处理 DQ-01 至 DQ-09）与独立标准化清洗（10,607 笔合约余额 100% 核对一致）；确立五类账户状态判定规则，输出状态分布、Kaplan-Meier 状态停留时长（严格区分左删失与右删失）、多期迁移矩阵、实体账户级 Cluster Bootstrap 95% 置信区间及五组替代口径敏感性分析。
- **进阶版（已完成）**：基于 34 项严格按历史时点构造的内部特征（7 项状态持续时间特征 + 27 项内部业务特征），在 5 折扩展窗口滚动时间切分（27 个样本外月，6,416 个账户月观测）上对比四组模型（M0 静态马尔可夫 → M1 状态持续时间基准 → M2 按当前状态分层的 L2 逻辑回归 → M3 校准 HistGBDT）并开展特征组逐组加入检验，实现 3 个月转为空仓提前预警（M2 AUROC `0.9015`，Top-20% 捕获 `75.29%`，为随机排序的 `3.76` 倍）。
- **深化版（已完成）**：在不引入未来信息的前提下新增 28 项客户与市场特征（客户基本画像、历史时点评级变动与季末 AUM 精确区分窗口外、`NaN` 缺失与 `0.0` 归零，以及市场环境与持仓标的行情），在相同 5 折滚动验证基准上并行开展逐组加入与逐组剔除双检验，明显改善空仓恢复活跃排序（M5 3 个月恢复活跃 PR-AUC 由 `0.0711` 升至 `0.1597`、AUROC `0.7974`、Top-20% 捕获 `61.54%`、Lift `3.08x`）；同步完成 7,691 笔正常到期或敲出合约的 30/60/90 天再开仓规律分层与 2025 至 2026 年 `S2` 退出率上升的 Kitagawa 结构分解。
- **终期交付（已定稿）**：输出严格 10 页正式终期研究报告 [OTC_Client_State_Transition_Final_Report.pdf](reports/OTC_Client_State_Transition_Final_Report.pdf)（含可独立编译的 XeLaTeX 源码 [final_report.tex](reports/final_report.tex) 与配套图集 `reports/report_figures/`），涵盖 6 户样本外匿名时间线案例及截至 `2026-09-30` 截面的三类重点关注账户名单（17 户/21.82 亿元 S1/S2 优先维护、7 户有望恢复活跃空仓跟进、66 户零 AUM 深度沉睡低频跟进）。

> 说明：本仓库所含数据集为脱敏模拟数据，仅用于量化方法研究与工程示例，不对应任何真实客户、机构或交易。

---

## 2. 目录结构

```text
OTC_Client_Analytics/
├── README.md                      # 项目说明（中文）
├── README.en.md                   # 项目说明（English）
├── pyproject.toml                 # Python 项目配置与依赖声明
├── requirements.txt               # 运行依赖清单
├── .gitignore                     # Git 忽略规则
├── configs/
│   ├── baseline.yaml              # 基础阶段口径与参数配置
│   ├── advanced.yaml              # 进阶阶段预测目标、滚动切分、指标与内部特征配置
│   └── deepening.yaml             # 深化阶段客户与市场特征、双检验与再开仓分析配置
├── data/
│   ├── raw/                       # 原始模拟数据与《数据说明.xlsx》（只读）
│   ├── interim/
│   │   ├── audit/                 # 原始数据全量审计附表与异常明细
│   │   └── cleaned/               # 独立标准化清洗副本与客观月度行为面板
│   └── processed/                 # 状态面板、34/62 项特征宽表、样本外预测、再开仓事件表与案例索引
├── src/
│   └── otc_client_analytics/      # 核心可复用 Python 包
│       ├── config.py              # 路径与 YAML 配置加载
│       ├── data/                  # 数据加载、审计、标准化清洗与月度行为面板
│       ├── states/                # 账户状态定义、分布、KM 停留时长与迁移矩阵
│       ├── models/                # 内部/外部特征构造、滚动评估、M0-M5 模型与再开仓/Kitagawa 分解
│       ├── validation/            # 客户层面自助法置信区间、敏感性与静态假设诊断
│       └── visualization/         # 基础、进阶与深化阶段图表及模拟账户轨迹
├── scripts/
│   ├── run_data_audit.py          # 全量数据审计入口
│   ├── run_cleaning.py            # 独立清洗副本生成入口
│   ├── run_baseline.py            # 基础阶段端到端复现入口
│   ├── run_advanced.py            # 进阶阶段内部特征、M0-M3 对比、逐组加入检验与出图入口
│   └── run_deepening.py           # 深化阶段 62 项特征、M4/M5 对比、双检验、再开仓分解与出图入口
├── tests/                         # 余额核对、6 表未来截断防泄露、文档渲染与流水线回归测试
├── docs/
│   ├── data_audit_log.md          # 一、数据结构、质量审计与清洗说明（DQ-01 至 DQ-09）
│   ├── methodology_baseline.md    # 二、基础阶段面板构造、状态口径与实证分析
│   ├── methodology_advanced.md    # 三、进阶阶段内部特征、滚动验证与模型对比
│   └── methodology_deepening.md   # 四、深化阶段客户与市场特征、合约再开仓与结构分解
└── reports/                       # 终期研究报告与导出产物
    ├── final_report.tex           # 10 页终期研究报告 XeLaTeX 源文件
    ├── OTC_Client_State_Transition_Final_Report.pdf  # 终期研究报告定稿 PDF（10 页）
    ├── report_figures/            # 终期研究报告配套高分辨率图集（fig1 至 fig8）
    ├── figures/                   # 流水线导出图表（基础 fig00-fig05，进阶 fig06-fig09，深化 fig10-fig13）
    └── tables/                    # 导出统计、特征组检验、再开仓与 Kitagawa 分解表
```

### 原始数据清单（`data/raw/`，只读）

观察窗口自 `2022-01-04` 起，数据截断日为 `2026-09-30` 日终：

| 文件名 | 内容说明 | 粒度 |
| :--- | :--- | :--- |
| `trades.csv` | 交易记录（含 `SYS_A` / `SYS_B`、6 类场外产品） | 每笔交易一行 |
| `lifecycle_events.csv` | 合约生命周期事件（新建、部分平仓、敲入/敲出、到期、提前终止、撤销、转入/转出） | 每个事件一行 |
| `opening_positions_20220104.csv` | `2022-01-04` 日初存续合约 | 每笔合约一行 |
| `accounts.csv` | 账户基础信息（截断日当前快照） | 每个账户一行 |
| `account_profile_quarterly.csv` | 账户季度画像（AUM 与季末评级，`2023-06-30` 起） | 账户 × 季末 |
| `client_rating_changes.csv` | 客户分类评级调整记录 | 每次调整一行 |
| `market_daily.csv` | 标的收盘价（`IDX_A/B/C/H`、`CMD_AU`）与汇率（`USDCNY`、`HKDCNY`） | 每个交易日一行 |
| `trading_calendar.csv` | 上交所交易日历（`2020-07-01` 至 `2026-12-31`） | 每个自然日一行 |
| `数据说明.xlsx` | 数据背景、文件清单与字段说明 | 元数据文档 |

---

## 3. 环境要求

- **操作系统**：macOS / Linux / Windows
- **Python 版本**：Python `>= 3.11`
- **虚拟环境**：推荐使用独立的 `.venv` 管理依赖。

### 安装步骤

在项目根目录执行：

```bash
# 1. 创建并激活虚拟环境
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

# 2. 升级 pip 并以可编辑模式安装本项目及开发依赖
pip install --upgrade pip
pip install -e ".[dev]"
```

若仅安装运行依赖，也可执行：

```bash
pip install -r requirements.txt
```

---

## 4. 运行方式

### 4.1 测试与代码检查

运行单元测试套件（涵盖原始数据只读校验、清洗余额 100% 核对一致、特征未来截断防泄露测试及模型端到端回归）与静态检查：

```bash
pytest
ruff check src tests scripts
```

### 4.2 全流程一键复现

全部中间数据、统计报表与图表均可从只读原始数据 `data/raw/` 确定性重算：

```bash
# 1. 全量数据质量审计与事件语义字典（输出至 data/interim/audit/）
python scripts/run_data_audit.py

# 2. 生成独立标准化清洗数据副本（输出至 data/interim/cleaned/）
python scripts/run_cleaning.py

# 3. 运行基础阶段全流程：状态面板、分布、KM 停留时长、迁移矩阵、自助法置信区间、敏感性与图表
python scripts/run_baseline.py --config configs/baseline.yaml

# 4. 运行进阶阶段全流程：34 项内部特征、5 折滚动验证、M0-M3 对比、显著性检验与图表
python scripts/run_advanced.py --config configs/advanced.yaml --stage full

# 5. 运行深化阶段全流程：28 项客户与市场特征、M4/M5 对比、逐组加入/剔除双检验、再开仓与 S2 结构分解及图表
python scripts/run_deepening.py --config configs/deepening.yaml --stage full

# 6. （可选）从源码重新编译 10 页终期研究报告（需本机安装 XeLaTeX 与中文字体）
cd reports && xelatex final_report.tex && xelatex final_report.tex
```

### 4.3 配置驱动的口径扩展

核心口径与建模参数均配置于 `configs/` 目录下的 YAML 文件中（例如实体合并粒度 `entity_level`、状态方案 `scheme`、沉睡阈值 `dormant_max_months`、汇率估值口径 `fx_mode` 与孤立事件处理开关 `include_reconstructed_orphans`）。修改配置副本并通过 `--config` 传入对应脚本，即可在相同流水线下复现替代口径结果；基础版脚本还支持命令行临时覆盖参数并重定向输出目录，无需改动主仓库配置：

```bash
# 示例：临时将休眠上限改为 12 个月，并将全部输出写入独立目录
python scripts/run_baseline.py --config configs/baseline.yaml --set states.dormant_max_months=12 --output-dir /tmp/otc_12m

# 示例：临时切换为管理人粒度（171 户）与交易日固定汇率
python scripts/run_baseline.py --config configs/baseline.yaml --set data.entity_level=manager --set data.fx_mode=trade_date --output-dir /tmp/otc_mgr
```

---

## 5. 数据与建模规范

- **原始数据只读**：`data/raw/` 下所有文件保持只读，清洗与加工产物独立输出至 `data/interim/` 与 `data/processed/`。
- **口径先于模型**：客户主体、观察频率、状态定义、预测目标与核心评价指标在模型对比前书面锁定于 `configs/` 与 `docs/`。
- **严格时点防泄露**：仅反映截断日快照的字段（如 `accounts.csv` 中的当前业务权限、当前 AUM 与当前评级）永久隔离于历史特征构造之外，所有时序特征均通过未来截断因果性单元测试。
