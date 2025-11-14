# ENGIE Unlevered Beta Analysis

Comprehensive peer group analysis to compute ENGIE's unlevered beta (β_u) for use in WACC calculations and valuation models.

## Table of Contents

- [Overview](#overview)
- [Methodology](#methodology)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Outputs](#outputs)
- [Data Sources](#data-sources)
- [Customization](#customization)
- [Technical Details](#technical-details)

## Overview

This analysis computes ENGIE's **unlevered beta** using a comparable companies approach with European utility peers. The unlevered beta represents the systematic risk of ENGIE's underlying business operations, independent of its capital structure.

### Key Features

- **Automated data collection** from Yahoo Finance (stock prices and STOXX Europe 600 index)
- **Regression-based beta estimation** (5-year and 2-year weekly returns)
- **Hamada unlevering formula** with IFRS-16 leases included in net debt
- **Robust statistics** with winsorization and peer group medians
- **Re-levering capabilities** for different target capital structures
- **Comprehensive reporting** with Excel tables, charts, and executive summary

### Peer Group

Large, diversified European utilities with similar business mix (generation + networks/retail/solutions):

- **ENEL** (Italy) - Enel SpA
- **IBERDROLA** (Spain) - Iberdrola SA
- **RWE** (Germany) - RWE AG
- **EDP** (Portugal) - EDP - Energias de Portugal SA
- **SSE** (United Kingdom) - SSE plc
- **NATURGY** (Spain) - Naturgy Energy Group SA
- **FORTUM** (Finland) - Fortum Oyj
- **VERBUND** (Austria) - Verbund AG
- **CENTRICA** (United Kingdom) - Centrica plc
- **ØRSTED** (Denmark) - Ørsted A/S

## Methodology

### 1. Equity Beta Estimation

Regression against STOXX Europe 600 index:

```
R_i,t = α + β_e × R_m,t + ε_t
```

- **Frequency**: Weekly total returns (local currency)
- **Primary horizon**: 5 years
- **Alternative horizon**: 2 years (sensitivity)
- **Diagnostics**: t-statistics, R², standard errors, observation counts

### 2. Unlevering (Hamada Formula)

```
β_u = β_e / [1 + (1 - t) × D/E]
```

Where:
- **β_e** = Levered (equity) beta from regression
- **t** = Marginal tax rate (statutory corporate tax rate)
- **D** = Net debt **including IFRS-16 lease liabilities**
- **E** = Market capitalization

### 3. Aggregation

- **Winsorize** peer β_u values at 5% and 95% percentiles
- Compute **median** and **interquartile range (IQR)**
- Report both raw and winsorized statistics

### 4. Re-levering

```
β_e^target = β_u × [1 + (1 - t_ENGIE) × (D/E)_target]
```

Re-lever the unlevered beta to different target capital structures for WACC sensitivity analysis.

## Project Structure

```
engie_beta_analysis/
├── run_analysis.py              # Main orchestration script
├── README.md                    # This file
├── scripts/                     # Analysis modules
│   ├── data_collection.py       # Market data download
│   ├── beta_regression.py       # Beta estimation via OLS
│   ├── unlevering_analysis.py   # Hamada unlevering & re-levering
│   └── report_generator.py      # Tables, charts, and reports
├── data/                        # Data directory
│   ├── balance_sheet_data.yaml  # Balance sheet inputs (manual)
│   ├── prices_5Y.csv            # Downloaded stock prices (5Y)
│   ├── prices_2Y.csv            # Downloaded stock prices (2Y)
│   ├── returns_5Y.csv           # Computed returns (5Y)
│   ├── returns_2Y.csv           # Computed returns (2Y)
│   ├── beta_results_5Y.csv      # Beta regression results (5Y)
│   ├── beta_results_2Y.csv      # Beta regression results (2Y)
│   ├── unlevered_betas_5Y.csv   # Unlevering results (5Y)
│   ├── unlevered_betas_2Y.csv   # Unlevering results (2Y)
│   └── relevered_betas.csv      # Re-levering scenarios
└── output/                      # Final deliverables
    ├── Table_A_Peer_Inputs.xlsx
    ├── Table_B_Unlevering.xlsx
    ├── Table_Relevering.xlsx
    ├── Summary_Recommendation.txt
    ├── Executive_Summary.txt
    ├── Beta_Analysis_Charts.png
    └── Period_Comparison_Charts.png
```

## Installation

### Prerequisites

- Python 3.7 or higher
- pip package manager

### Install Dependencies

From the repository root directory:

```bash
pip install -r requirements.txt
```

Required packages:
- `numpy` - Numerical computations
- `pandas` - Data manipulation
- `scipy` - Statistical functions
- `statsmodels` - OLS regression
- `yfinance` - Market data download
- `matplotlib` - Plotting
- `seaborn` - Enhanced visualizations
- `pyyaml` - Configuration files
- `openpyxl` - Excel output

## Usage

### Quick Start

Run the complete analysis with one command:

```bash
cd engie_beta_analysis
python run_analysis.py
```

This will:
1. Download 5Y and 2Y market data for all peers and STOXX 600
2. Compute regression betas
3. Unlever using Hamada formula
4. Generate all tables, charts, and reports

**Typical runtime**: 2-5 minutes (depending on network speed)

### Command-Line Options

```bash
# Skip data download (use existing data)
python run_analysis.py --skip-data

# Use Blume-adjusted betas (beta_adj = 0.67*beta_raw + 0.33)
python run_analysis.py --blume

# Combine options
python run_analysis.py --skip-data --blume
```

### Run Individual Modules

You can also run each analysis step separately:

```python
# 1. Data collection only
cd scripts
python data_collection.py

# 2. Beta regression only
python beta_regression.py

# 3. Unlevering analysis only
python unlevering_analysis.py

# 4. Report generation only
python report_generator.py
```

## Outputs

### Tables

#### Table A - Peer Input Data
- Company name, country, ticker
- Market cap (€bn), Net debt (€bn), D/E ratio
- Tax rates
- β_e (5Y and 2Y) with t-statistics and R²
- Number of observations
- Quality flags (weak fit, not significant)

**File**: `output/Table_A_Peer_Inputs.xlsx`

#### Table B - Unlevering Results
- Levered betas (β_e) for 5Y and 2Y
- Unlevered betas (β_u) for 5Y and 2Y
- D/E ratios
- Period-to-period differences
- Peer statistics (median, IQR)

**File**: `output/Table_B_Unlevering.xlsx`

#### Table - Re-levering Scenarios
- Different target D/E ratios
- Re-levered betas for each scenario
- Sensitivity analysis

**File**: `output/Table_Relevering.xlsx`

### Reports

#### Summary Recommendation
Concise summary with:
- Recommended β_u (peer median, winsorized)
- Confidence range (IQR)
- ENGIE's own β_u (cross-check)
- Basis and methodology

**File**: `output/Summary_Recommendation.txt`

#### Executive Summary
Comprehensive summary including:
- Objective and methodology
- Key findings and recommendations
- Data sources and assumptions
- Quality checks
- Usage guidelines
- Limitations and caveats

**File**: `output/Executive_Summary.txt`

### Charts

#### Beta Analysis Charts
Four-panel visualization:
1. Levered vs Unlevered Betas (bar chart)
2. Beta vs Leverage (scatter plot)
3. Distribution of Unlevered Betas (histogram)
4. Re-levering Sensitivity (line chart)

**File**: `output/Beta_Analysis_Charts.png`

#### Period Comparison Charts
Two-panel visualization:
1. 5Y vs 2Y Beta Comparison (scatter plot)
2. Beta Differences (bar chart)

**File**: `output/Period_Comparison_Charts.png`

## Data Sources

### Market Data (Automated)
- **Source**: Yahoo Finance via `yfinance` library
- **Index**: STOXX Europe 600 (^STOXX, SXXP.DE, or backups)
- **Frequency**: Weekly adjusted close prices (total return)
- **Currency**: Local currency for each stock
- **Update**: Automatic download when running analysis

### Balance Sheet Data (Manual)
- **File**: `data/balance_sheet_data.yaml`
- **Sources**: Company annual reports, Bloomberg, FactSet
- **Update**: Manual - edit YAML file with latest figures

**Required fields per company:**
- Market capitalization (EUR millions)
- Total debt
- IFRS-16 lease liabilities
- Cash and equivalents
- Tax rate (statutory)
- Optional: Minority interests, equity associates

### Tax Rates
Statutory corporate tax rates by country:
- France: 25.8%
- Italy: 24.0%
- Spain: 25.0%
- Germany: 30.0% (including solidarity surcharge)
- Portugal: 21.0%
- United Kingdom: 25.0%
- Finland: 20.0%
- Austria: 25.0%
- Denmark: 22.0%

## Customization

### Modify Peer Group

Edit `scripts/data_collection.py`, `PEERS` dictionary:

```python
PEERS = {
    'NEW_PEER': {
        'ticker': 'XXX.YY',  # Yahoo Finance ticker
        'name': 'Company Name',
        'country': 'Country'
    },
    # ... add more peers
}
```

### Update Balance Sheet Data

Edit `data/balance_sheet_data.yaml`:

```yaml
companies:
  ENGIE:
    market_cap_eur: 48000  # Update with current market cap
    total_debt: 40000       # Update with latest debt
    ifrs16_leases: 3500     # Update with lease liabilities
    cash: 12000             # Update with cash balance
    tax_rate: 0.258         # Update if tax rate changes
```

### Change Analysis Parameters

In `run_analysis.py` or individual scripts:

```python
# Change lookback periods
collector.collect_all_data(lookback_years_5y=7, lookback_years_2y=3)

# Change winsorization limits
analyzer.winsorize_data(data, lower_pct=0.10, upper_pct=0.90)

# Add more target D/E scenarios
target_structures = [
    ("Conservative D/E = 0.30", 0.30),
    ("Aggressive D/E = 1.50", 1.50),
    # ... add more
]
```

## Technical Details

### Regression Diagnostics

Each beta estimate includes:
- **t-statistic**: Tests if β is significantly different from zero
  - Rule of thumb: |t| > 2 for significance
- **R²**: Proportion of variance explained by market index
  - Higher R² = better fit
  - Typical range for utilities: 0.10 - 0.40
- **Standard error**: Precision of beta estimate
- **Observations**: Number of weekly returns used

### Handling Edge Cases

**Net cash position** (D < 0):
- Set D/E = 0 for unlevering (don't use negative leverage)
- Footnote in tables

**Weak regression fit** (R² < 0.05):
- Flag in results
- Rely more on peer median (less weight on individual estimate)

**Missing data**:
- Company excluded from analysis
- Reported in logs

**Currency conversion**:
- FX rates documented in balance_sheet_data.yaml metadata
- All values converted to EUR for comparability

### Blume Adjustment (Optional)

Blume (1971, 1975) adjustment accounts for beta mean reversion:

```
β_adjusted = 0.67 × β_raw + 0.33 × 1.0
```

Use `--blume` flag to apply this adjustment before unlevering.

### Statistical Robustness

**Winsorization** (5%-95%):
- Replaces extreme values with percentile values
- Reduces impact of outliers
- Standard practice in peer group analysis

**Median vs Mean**:
- Median is more robust to outliers
- Recommended statistic for peer group β_u

**Interquartile Range (IQR)**:
- Provides confidence band around median
- 25th to 75th percentile range
- Use for sensitivity analysis in WACC

## Limitations & Caveats

⚠️ **Important considerations:**

1. **Historical estimates**: Betas are backward-looking and may not reflect future risk

2. **Peer imperfections**: No peer is a perfect match for ENGIE's business mix

3. **Market debt approximation**: Uses book values; market values preferred but often unavailable

4. **Index sensitivity**: Results depend on choice of market index (STOXX 600)

5. **Period sensitivity**: 5Y vs 2Y can give different results; energy sector volatility

6. **Structural changes**: Recent events (energy crisis, renewables transition) may affect historical estimates

7. **Regulatory risk**: Utilities subject to regulatory changes affecting risk profile

8. **ESG factors**: Environmental/social/governance risks not explicitly modeled

## Recommendations

For WACC calculations:

1. **Base case**: Use recommended β_u (peer median, 5Y, winsorized)
2. **Sensitivity**: Test IQR range [25th percentile, 75th percentile]
3. **Cross-check**: Compare with ENGIE's own unlevered beta
4. **Update frequency**: Re-run analysis quarterly or semi-annually
5. **Judgement**: Apply qualitative overlay for recent events not captured in historical data

## References

**Academic literature:**
- Hamada, R. S. (1972). "The Effect of the Firm's Capital Structure on the Systematic Risk of Common Stocks." *Journal of Finance*, 27(2), 435-452.
- Blume, M. E. (1975). "Betas and Their Regression Tendencies." *Journal of Finance*, 30(3), 785-795.

**Practitioner resources:**
- Damodaran, A. (2012). *Investment Valuation* (3rd ed.). Wiley.
- Koller, T., Goedhart, M., & Wessels, D. (2020). *Valuation: Measuring and Managing the Value of Companies* (7th ed.). Wiley.

## Support

For questions or issues:
1. Check the logs in console output
2. Verify data files in `data/` directory
3. Review `output/` for intermediate results
4. Examine individual module scripts for detailed diagnostics

## License

This is an analytical tool created for corporate finance and valuation purposes.

---

**Analysis Date**: 2025-11-14
**Author**: Claude Code
**Version**: 1.0
