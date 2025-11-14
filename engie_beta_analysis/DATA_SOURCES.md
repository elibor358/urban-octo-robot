# Data Sources and Collection Guide

This document explains how to collect and update data for the ENGIE unlevered beta analysis.

## Overview

The beta analysis requires two types of data:
1. **Market data** (stock prices and index data) - Can be automated
2. **Balance sheet data** (debt, equity, tax rates) - Requires manual collection

## Market Data Collection

### Option 1: Yahoo Finance (Automated - Recommended for Production)

**Requirements:**
- `yfinance` Python package
- Internet connection

**Instructions:**

```bash
# Run full analysis with data download
python run_analysis.py
```

The script will automatically download:
- Weekly adjusted close prices for all peer companies (5Y and 2Y)
- STOXX Europe 600 index data
- Calculate weekly returns

**Tickers used:**
```python
ENGIE:     ENGI.PA
ENEL:      ENEL.MI
IBERDROLA: IBE.MC
RWE:       RWE.DE
EDP:       EDP.LS
SSE:       SSE.L
NATURGY:   NTGY.MC
FORTUM:    FORTUM.HE
VERBUND:   VER.VI
CENTRICA:  CNA.L
ORSTED:    ORSTED.CO
```

**Index:** STOXX Europe 600 (^STOXX, SXXP.DE, or backups)

**Note:** If yfinance installation fails due to dependency issues (multitasking package), see Option 3 below.

### Option 2: Bloomberg Terminal / FactSet / Refinitiv

For institutional-grade data, use professional data terminals:

**Bloomberg Terminal:**
```
# For each company ticker (e.g., ENGI FP Equity)
HP <GO>               # Historical Prices
  - Frequency: Weekly
  - Period: 5 years
  - Price type: Total Return (adjust for dividends)
  - Export to Excel/CSV

# For STOXX 600 Index
SXXP Index <GO>
HP <GO>
  - Same settings as above
```

**FactSet:**
```
# Use FactSet Excel Add-in
=FDS("ENGI-FR","TR_P_1W(...)")    # Total Return Price, weekly
=FDS("STOXX600","P_PRICE(...)")   # STOXX 600 Index
```

**Manual data import:**
1. Download data to CSV files
2. Format: columns = [Date, Company1, Company2, ..., CompanyN]
3. Place in `data/` directory:
   - `prices_5Y.csv`
   - `prices_2Y.csv`
   - `index_prices_5Y.csv`
   - `index_prices_2Y.csv`

### Option 3: Sample Data (Demonstration Only)

**For testing or demonstration purposes only:**

```bash
# Generate synthetic data
cd engie_beta_analysis
python scripts/create_sample_data.py

# Then run analysis
python run_analysis.py --skip-data
```

**⚠️ Warning:** Sample data is SYNTHETIC and should NOT be used for actual valuation or investment decisions!

## Balance Sheet Data Collection

Balance sheet data must be collected manually from company filings and financial databases.

### Data File Location

`engie_beta_analysis/data/balance_sheet_data.yaml`

### Required Fields Per Company

For each company in the peer group:

```yaml
COMPANY_CODE:
  name: "Company Legal Name"
  country: "Country"
  currency: "EUR"  # or local currency
  market_cap_eur: 48000      # Market capitalization in EUR millions
  total_debt: 40000           # Total financial debt
  ifrs16_leases: 3500         # IFRS-16 lease liabilities
  cash: 12000                 # Cash and cash equivalents
  net_debt: 31500             # total_debt + ifrs16_leases - cash
  minority_interests: 2500    # Non-controlling interests (optional)
  equity_associates: 8000     # Equity-accounted investments (optional)
  tax_rate: 0.258             # Marginal/statutory tax rate (decimal)
  notes: "Additional context"
```

### Data Sources

#### 1. Market Capitalization

**Bloomberg:**
```
ENGI FP Equity <GO>
CUR_MKT_CAP <GO>
```

**FactSet:**
```
=FDS("ENGI-FR","MV_COMPANY")
```

**Manual calculation:**
```
Market Cap = Shares Outstanding × Current Stock Price
```

**Note:** Use most recent closing price for consistency across peers.

#### 2. Total Debt

**Source:** Latest annual report (10-K, 20-F) or quarterly report (10-Q)

**Location in filings:**
- Consolidated Balance Sheet
- Notes to Financial Statements (Debt section)

**Components:**
- Short-term debt / Current portion of long-term debt
- Long-term debt
- Bonds and notes payable
- Bank loans and credit facilities

**Bloomberg:**
```
ENGI FP Equity <GO>
DDIS <GO>  # Debt Distribution
```

**Exclude:**
- Trade payables
- Accrued expenses
- Deferred revenue

#### 3. IFRS-16 Lease Liabilities

**Source:** Annual report, Notes to Financial Statements

**Note section:** "Leases" or "Right-of-use Assets"

**Components:**
- Current lease liabilities
- Non-current lease liabilities

**Bloomberg:**
```
ENGI FP Equity <GO>
FA <GO>  # Financial Analysis
Look for "Lease Liabilities" or "IFRS-16 Leases"
```

**Important:**
- Required under IFRS-16 (effective 2019)
- Represents present value of future lease payments
- Includes operating leases for property, equipment, etc.

#### 4. Cash and Equivalents

**Source:** Balance Sheet (first line of current assets)

**Bloomberg:**
```
ENGI FP Equity <GO>
CF <GO>  # Cash Flow
```

**Includes:**
- Cash
- Short-term highly liquid investments (maturity < 3 months)
- Money market funds

**Exclude:**
- Restricted cash (if material)
- Long-term investments

#### 5. Tax Rate

**Options (in order of preference):**

1. **Normalized statutory rate** (recommended for peer consistency)
   - Use country statutory corporate tax rate
   - See table below

2. **Company marginal tax rate**
   - From tax note in annual report
   - Look for "statutory tax rate" or "marginal rate"

3. **Effective tax rate** (less preferred - can be distorted by one-time items)
   - = Tax Expense / Pre-tax Income
   - From income statement

**Statutory Corporate Tax Rates (2024/2025):**

| Country         | Rate   | Notes                                |
|-----------------|--------|--------------------------------------|
| France          | 25.8%  | Standard rate                        |
| Italy           | 24.0%  | IRES (corporate income tax)          |
| Spain           | 25.0%  | Standard rate                        |
| Germany         | 30.0%  | ~15% corporate + solidarity + trade  |
| Portugal        | 21.0%  | IRC (standard rate)                  |
| United Kingdom  | 25.0%  | Raised from 19% in April 2023        |
| Finland         | 20.0%  | One of lowest in EU                  |
| Austria         | 25.0%  | Standard rate (was 25% since 2005)   |
| Denmark         | 22.0%  | Standard rate                        |

**Source:** OECD Tax Database, EY Worldwide Corporate Tax Guide

### Data Update Frequency

**Minimum:** Annually, after fiscal year-end filings

**Recommended:** Quarterly, after earnings releases

**Market cap:** Update with each analysis run (most volatile input)

**Debt and leases:** Update when new filings are released

**Tax rates:** Update only when statutory rates change (infrequent)

## Currency Conversion

For companies reporting in non-EUR currencies:

**GBP to EUR:**
- Use spot FX rate as of analysis date
- Source: Bloomberg, Yahoo Finance, European Central Bank

**DKK to EUR:**
- Denmark pegs DKK to EUR: ~7.45 DKK/EUR (stable)

**Document in YAML:**
```yaml
metadata:
  fx_rates:
    GBP_EUR: 1.17  # As of analysis date
    DKK_EUR: 7.45
```

## Data Quality Checks

Before running analysis, verify:

### Balance Sheet Data
- [ ] All companies have complete data (no missing fields)
- [ ] Net debt = Total debt + IFRS-16 leases - Cash (approximately)
- [ ] Market caps are recent (within last week)
- [ ] Tax rates are reasonable (15%-35% range)
- [ ] Currency conversions documented

### Market Data
- [ ] All peer tickers downloaded successfully
- [ ] Index data available for same period
- [ ] At least 100+ observations for 5Y data
- [ ] No gaps in weekly data (holidays OK)
- [ ] Returns calculated correctly (not prices!)

### Cross-Checks
- [ ] Market cap (data file) ≈ Shares × Price (market data)
- [ ] D/E ratios are realistic (0.2 - 2.0 typical for utilities)
- [ ] Betas have reasonable t-stats (|t| > 2 preferred)
- [ ] R² > 0.05 for most companies

## Troubleshooting

### "No data found for ticker XXX"

**Causes:**
- Incorrect ticker symbol for Yahoo Finance
- Company delisted or ticker changed
- Market data unavailable for requested period

**Solutions:**
1. Verify ticker at finance.yahoo.com
2. Try alternative ticker suffixes (.PA, .MI, .MC, .DE, etc.)
3. Use Bloomberg/FactSet instead
4. Remove company from peer group if data unavailable

### "FileNotFoundError: balance_sheet_data.yaml"

**Solution:**
- Ensure `data/balance_sheet_data.yaml` exists
- Copy from template and populate with real data

### "Winsorization warning"

**Cause:** Peer group too small for winsorization

**Solution:**
- Normal if only 1-2 outliers
- Ignore warning; results are still valid

## Data Governance

### For Production Use

**Documentation:**
- Record data sources in `metadata` section of YAML
- Note any adjustments or estimates
- Document FX rates and dates

**Audit trail:**
- Save original data files with timestamps
- Keep copies of company filings used
- Document any manual adjustments

**Review:**
- Have second analyst verify balance sheet data
- Cross-check market caps with independent source
- Validate tax rates against official sources

### For Compliance

If analysis will be used in:
- SEC filings (10-K, proxy statements)
- Client presentations
- Investment committee decisions
- Valuation reports

**Additional requirements:**
- Use Bloomberg/FactSet (not Yahoo Finance)
- Verify all balance sheet data against filed financials
- Document data collection date and sources
- Have senior analyst review and sign off

## Sample Data Sources Summary

| Data Type        | Primary Source       | Backup Source       | Update Frequency |
|------------------|----------------------|---------------------|------------------|
| Stock Prices     | Yahoo Finance        | Bloomberg/FactSet   | Daily (auto)     |
| Index Data       | Yahoo Finance        | Bloomberg/FactSet   | Daily (auto)     |
| Market Cap       | Yahoo Finance / BBG  | FactSet             | Daily            |
| Total Debt       | Annual Reports       | Bloomberg           | Quarterly        |
| IFRS-16 Leases   | Annual Reports       | Bloomberg           | Annually         |
| Cash             | Quarterly Reports    | Bloomberg           | Quarterly        |
| Tax Rates        | OECD / Annual Report | EY Tax Guide        | Annually         |

---

**Last Updated:** 2025-11-14
**Maintained By:** ENGIE Beta Analysis Team

For questions or data issues, refer to the main README.md or consult the analysis team.
