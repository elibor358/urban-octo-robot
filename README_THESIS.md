# Master's Thesis: Commodity Pricing and Financialization

**Title:** Stochastic Models of Commodity Prices and the Impact of Financialization: A Case Study of Cacao-to-Chocolate Price Transmission

## Overview

This repository contains the complete codebase for a master's thesis analyzing commodity price dynamics, financialization effects, and price transmission from commodity markets to final consumer goods, with a focus on the cacao-to-chocolate supply chain.

## Project Structure

```
.
├── config.yaml                  # Configuration file (set your API keys here)
├── run_thesis_analysis.py       # Main analysis pipeline
├── requirements.txt             # Python dependencies
├── src/                         # Source code modules
│   ├── data/                    # Data collection and preprocessing
│   │   ├── collectors.py        # FRED, Yahoo Finance, CFTC data collectors
│   │   └── preprocessing.py     # Data cleaning and merging
│   ├── analysis/                # Statistical and econometric analysis
│   │   ├── descriptive.py       # Descriptive statistics and stylized facts
│   │   ├── econometric_tests.py # Unit root, cointegration, Granger tests
│   │   └── price_transmission.py# Pass-through and asymmetry analysis
│   ├── models/                  # Econometric and stochastic models
│   │   ├── stochastic_processes.py # GBM, OU, Schwartz, jump-diffusion
│   │   ├── vecm_var.py          # Vector error correction and VAR models
│   │   └── volatility.py        # GARCH family models
│   └── visualization/           # Plotting and table generation
│       └── plots.py             # All thesis figures
├── data/                        # Data directory
│   ├── raw/                     # Downloaded raw data
│   └── processed/               # Cleaned and merged data
├── results/                     # Analysis outputs
│   ├── figures/                 # Generated plots (PNG)
│   └── tables/                  # LaTeX tables
└── notebooks/                   # Jupyter notebooks for exploration

```

## Thesis Structure

The code implements the following chapters:

### Chapter 2: Literature Review (Data Collection)
- Commodity market financialization trends
- Growth of index fund assets

### Chapter 3: Theoretical Framework (Stochastic Models)
- **Figure 3.1:** GBM vs. mean-reverting processes
- **Figure 3.2:** Futures term structure (contango/backwardation)
- **Table 3.1:** Model comparison and calibration

### Chapter 4: Data and Methodology
- **Table 4.1:** Variable definitions and data sources
- **Table 4.2:** Descriptive statistics
- **Figure 4.1:** Time series of cacao and chocolate prices

### Chapter 5: Empirical Results
- **Table 5.1:** Unit root test results (ADF, KPSS)
- **Table 5.2:** Johansen cointegration tests
- **Table 5.3:** VECM parameter estimates
- **Table 5.4:** Pass-through elasticities
- **Figure 5.1:** Impulse response functions
- **Figure 5.2:** GARCH conditional volatility
- **Figure 5.3:** Volatility vs. speculative positions

### Chapter 6: Discussion and Conclusions
- Subsample analysis (pre/post financialization)
- Policy implications

## Installation

### 1. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure API Keys

Edit `config.yaml` and add your FRED API key:

```yaml
data:
  fred_api_key: "YOUR_FRED_API_KEY_HERE"
```

**Get a free FRED API key:** https://fred.stlouisfed.org/docs/api/api_key.html

### 3. (Optional) Set Date Ranges

In `config.yaml`, adjust the date range if needed:

```yaml
data:
  start_date: "2000-01-01"
  end_date: "2024-12-31"
```

## Usage

### Run the Complete Analysis Pipeline

```bash
python run_thesis_analysis.py
```

This will:
1. Download data from FRED, Yahoo Finance, and CFTC
2. Preprocess and merge datasets
3. Generate all descriptive statistics
4. Run econometric tests (unit root, cointegration)
5. Estimate VECM and GARCH models
6. Conduct price transmission analysis
7. Create all figures and LaTeX tables
8. Save results to `results/` directory

### Output Files

After running, you'll find:

- **Figures:** `results/figures/*.png`
  - All thesis figures ready for inclusion in LaTeX
- **Tables:** `results/tables/*.tex`
  - LaTeX-formatted tables ready for \input{}
- **Processed Data:** `data/processed/*.csv`
  - Clean datasets for further analysis
- **Log File:** `thesis_analysis.log`
  - Detailed execution log

### Using Jupyter Notebooks

For exploratory analysis:

```bash
jupyter notebook notebooks/
```

Create a new notebook and import modules:

```python
import sys
sys.path.append('../src')

from src.data.collectors import FREDCollector
from src.models.volatility import GARCHAnalysis

# Your analysis code here
```

## Key Modules and Classes

### Data Collection (`src/data/collectors.py`)

```python
from src.data.collectors import FREDCollector, YahooFinanceCollector, CFTCCollector

# Collect FRED data
fred = FREDCollector(api_key='YOUR_KEY')
cocoa_prices = fred.get_series('PCOCOUSDM', '2000-01-01', '2024-12-31')

# Collect Yahoo Finance futures
yahoo = YahooFinanceCollector()
futures_data = yahoo.get_futures_data('CC=F', '2000-01-01', '2024-12-31')

# Collect CFTC COT data
cftc = CFTCCollector()
cot_data = cftc.get_cocoa_cot_data(2006, 2024)
```

### Econometric Tests (`src/analysis/econometric_tests.py`)

```python
from src.analysis.econometric_tests import UnitRootTests, CointegrationTests

# Unit root tests
tester = UnitRootTests(price_series)
results = tester.run_all_tests()
print(f"ADF statistic: {results['adf_level']['test_statistic']:.4f}")
print(f"Conclusion: {results['conclusion']}")

# Johansen cointegration
coint = CointegrationTests(df[['cocoa_spot', 'chocolate_price']])
johansen_results = coint.johansen_test()
print(f"Cointegration rank: {johansen_results['cointegration_rank']}")
```

### VECM Analysis (`src/models/vecm_var.py`)

```python
from src.models.vecm_var import VECMAnalysis

# Estimate VECM
vecm = VECMAnalysis(df, ['cocoa_futures', 'cocoa_spot', 'chocolate_retail'])
results = vecm.estimate(k_ar_diff=1, coint_rank=1)

# Get cointegration vectors
beta = vecm.get_cointegration_vectors()
alpha = vecm.get_adjustment_coefficients()

# Impulse response functions
irf_dict = vecm.impulse_response_analysis(periods=24)
```

### GARCH Modeling (`src/models/volatility.py`)

```python
from src.models.volatility import GARCHAnalysis

# Estimate GARCH(1,1)
garch = GARCHAnalysis(returns)
results = garch.estimate_garch(p=1, q=1)

# Extract conditional volatility
cond_vol = garch.get_conditional_volatility()

# Compare model specifications
comparison = garch.model_comparison(models=['GARCH', 'EGARCH'], p=1, q=1)
```

### Price Transmission (`src/analysis/price_transmission.py`)

```python
from src.analysis.price_transmission import PriceTransmissionAnalysis

# Estimate pass-through elasticities
transmission = PriceTransmissionAnalysis(df, 'cocoa_spot', 'chocolate_retail')

# Long-run elasticity
long_run = transmission.estimate_long_run_elasticity()
print(f"Long-run elasticity: {long_run['elasticity']:.4f}")

# Short-run dynamics
short_run = transmission.estimate_short_run_dynamics(lags=6)
print(f"Contemporary effect: {short_run['contemporary_elasticity']:.4f}")

# Test for asymmetry
asymmetry = transmission.test_asymmetric_transmission()
if asymmetry['rockets_and_feathers']:
    print("Evidence of 'rockets and feathers' asymmetry detected")
```

### Stochastic Processes (`src/models/stochastic_processes.py`)

```python
from src.models.stochastic_processes import (
    GeometricBrownianMotion,
    SchwartzOneFactorModel,
    calibrate_model_to_data
)

# Calibrate GBM to historical data
gbm_calib = calibrate_model_to_data(price_series, model_type='gbm')
model = gbm_calib['model']

# Simulate future paths
paths = model.simulate(T=1.0, n_steps=252, n_paths=1000)

# Calibrate mean-reverting model
schwartz_calib = calibrate_model_to_data(price_series, model_type='schwartz')
```

## Data Sources

### Primary Data Sources (Free)

| Variable | Source | FRED Series ID | Frequency |
|----------|--------|----------------|-----------|
| Cocoa spot price | FRED (IMF) | PCOCOUSDM | Monthly |
| US candy CPI | BLS via FRED | CUUR0000SEFR02 | Monthly |
| US chocolate PPI | BLS via FRED | PCU3113531135 | Monthly |
| Euro Area chocolate HICP | Eurostat via FRED | CP0118EZ19M086NEST | Monthly |
| USD/EUR | FRED | DEXUSEU | Daily |
| Brent oil | FRED | DCOILBRENTEU | Daily |
| Cocoa futures | Yahoo Finance | CC=F | Daily |
| CFTC COT positions | CFTC | Cocoa (073732) | Weekly |

### Alternative Sources

- **World Bank Pink Sheet:** Historical commodity prices (1960+)
- **Investing.com:** Additional futures data
- **Statista:** Market size and industry data (if you have access)

## Econometric Methods Implemented

### Time Series Tests
- **Unit Root Tests:** ADF, KPSS, Phillips-Perron
- **Cointegration:** Johansen procedure, Engle-Granger
- **Granger Causality:** VAR-based causality tests

### Models
- **VECM:** Vector error correction model with impulse responses
- **VAR:** Vector autoregression with optimal lag selection
- **GARCH:** GARCH(p,q), EGARCH, GJR-GARCH
- **Price Transmission:** Long-run and short-run elasticities, asymmetric adjustment

### Stochastic Processes
- **GBM:** Geometric Brownian Motion
- **OU:** Ornstein-Uhlenbeck (mean-reverting)
- **Schwartz:** One-factor commodity pricing model
- **Gibson-Schwartz:** Two-factor model
- **Merton:** Jump-diffusion model

## Troubleshooting

### API Key Errors

If you get `FredAPIKeyNeeded` errors:
1. Get a free API key at https://fred.stlouisfed.org/docs/api/api_key.html
2. Add it to `config.yaml` under `data.fred_api_key`

### Missing Data

If certain series are unavailable:
- The pipeline will continue and skip unavailable series
- Check `thesis_analysis.log` for warnings
- Some analyses require minimum data availability

### Module Import Errors

If you get `ModuleNotFoundError`:
```bash
pip install -r requirements.txt
```

### CFTC Data Issues

CFTC data may be slow to download or occasionally unavailable:
- The pipeline will continue without CFTC data
- Volatility-speculation analysis will be skipped
- You can manually download from: https://www.cftc.gov/MarketReports/CommitmentsofTraders/

## Customization

### Adding New Variables

Edit `config.yaml`:

```yaml
data:
  fred_series:
    my_new_variable: "FRED_SERIES_ID"
```

### Changing Analysis Parameters

Edit `config.yaml`:

```yaml
analysis:
  max_lags: 12
  alpha: 0.05
  garch:
    p: 1
    q: 1
```

### Creating Custom Figures

Use the visualization module:

```python
from src.visualization.plots import plot_correlation_heatmap
import matplotlib.pyplot as plt

# Your custom plotting code
```

## Citation

If you use this code, please cite:

```
[Your Name] (2025). Stochastic Models of Commodity Prices and the Impact of
Financialization: A Case Study of Cacao-to-Chocolate Price Transmission.
Master's Thesis, [Your University].
```

## License

This code is provided for academic and research purposes.

## Contact

For questions or issues:
- **Author:** [Your Name]
- **Email:** [Your Email]
- **University:** [Your University]

## Acknowledgments

- Federal Reserve Economic Data (FRED) for data access
- Yahoo Finance for futures data
- CFTC for Commitments of Traders reports
- Python open-source community (pandas, statsmodels, arch, matplotlib)

## References

Key papers implemented in this codebase:

1. **Schwartz, E. S. (1997).** The stochastic behavior of commodity prices: Implications for valuation and hedging. *Journal of Finance*, 52(3), 923-973.

2. **Johansen, S. (1991).** Estimation and hypothesis testing of cointegration vectors in Gaussian vector autoregressive models. *Econometrica*, 59(6), 1551-1580.

3. **Bollerslev, T. (1986).** Generalized autoregressive conditional heteroskedasticity. *Journal of Econometrics*, 31(3), 307-327.

4. **Granger, C. W. (1969).** Investigating causal relations by econometric models and cross-spectral methods. *Econometrica*, 37(3), 424-438.

5. **Meyer, J., & von Cramon-Taubadel, S. (2004).** Asymmetric price transmission: A survey. *Journal of Agricultural Economics*, 55(3), 581-611.

## Future Extensions

Potential extensions of this codebase:

- [ ] Add regime-switching models (Markov-switching)
- [ ] Implement multivariate GARCH (DCC, BEKK)
- [ ] Add quantile regression for tail dependencies
- [ ] Extend to other commodity markets (coffee, sugar, etc.)
- [ ] Add real-time data updates
- [ ] Create interactive dashboards (Plotly Dash)
- [ ] Implement machine learning forecasting models
- [ ] Add welfare analysis for consumers and producers

---

**Last Updated:** November 2025
