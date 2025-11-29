# Cocoa and Chocolate Price Analysis

This directory contains a comprehensive econometric analysis of cocoa and chocolate prices.

## Data Requirements

Place the following CSV files in the `data/` directory:

### 1. US Cocoa Futures Historical Data.csv
- **Source**: Trading platforms (e.g., Investing.com, Bloomberg)
- **Required columns**: Date, Price, Open, High, Low, Vol., Change %
- **Date format**: MM/DD/YYYY (e.g., 12/01/2024)

### 2. Monthly Average.csv
- **Source**: ICCO (International Cocoa Organization) or similar
- **Required columns**: Month, Euro/tonne, US$/tonne
- **Date format**: DD/MM/YYYY (e.g., 01/12/2024)

### 3. CP0118EZ19M086NEST.csv
- **Source**: FRED (Federal Reserve Economic Data) - https://fred.stlouisfed.org/series/CP0118EZ19M086NEST
- **Description**: Harmonized Index of Consumer Prices: Chocolate for Euro Area
- **Required columns**: observation_date, CP0118EZ19M086NEST
- **Date format**: YYYY-MM-DD

### 4. PCU3113531135.csv
- **Source**: FRED - https://fred.stlouisfed.org/series/PCU3113531135
- **Description**: Producer Price Index for Chocolate and Confectionery Manufacturing
- **Required columns**: observation_date, PCU3113531135
- **Date format**: YYYY-MM-DD

## Running the Analysis

Once all data files are in place:

```bash
python cocoa_chocolate_analysis.py
```

## Output

The analysis will generate:

### Figures (in `analysis/figures/`)
- `price_series.png` - Time series of cocoa and chocolate prices
- `returns_distributions.png` - Distribution plots for returns and inflation
- `acf_plots.png` - Autocorrelation function plots
- `irf_plots.png` - Impulse response functions
- `garch_volatility.png` - Conditional volatility from GARCH model

### Tables (in `analysis/tables/`)
- `summary_statistics.tex` - Descriptive statistics (LaTeX format)
- `unit_root_tests.tex` - ADF and KPSS test results
- `ecm_regressions.tex` - Error-correction model results

### Summary
- `analysis_summary.txt` - Text summary of main findings

## Analysis Sections

1. **Data Loading and Cleaning** - Loads CSVs, parses dates, creates monthly series
2. **Descriptive Statistics** - Summary stats, time series plots, distributions
3. **Unit Root Tests** - ADF and KPSS tests for stationarity
4. **Cointegration** - Johansen tests for long-run relationships
5. **VECM Analysis** - Vector error correction models and Granger causality
6. **GARCH Modeling** - Volatility clustering in cocoa returns
7. **Pass-Through Analysis** - Price transmission from cocoa to chocolate
8. **Summary Report** - Key empirical findings

## Requirements

All required Python packages are listed in `requirements.txt`. Install with:

```bash
pip install -r requirements.txt
```

## Data Period

The analysis focuses on the period **2012-01-01 to 2024-12-31** (configurable in the script).
