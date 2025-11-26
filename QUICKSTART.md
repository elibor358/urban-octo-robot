# Quick Start Guide

## 5-Minute Setup

### Step 1: Install Dependencies (2 minutes)

```bash
pip install -r requirements.txt
```

### Step 2: Get Your FRED API Key (1 minute)

1. Go to: https://fred.stlouisfed.org/docs/api/api_key.html
2. Click "Request API Key"
3. Fill out the simple form (takes 30 seconds)
4. Copy your API key

### Step 3: Configure (1 minute)

Open `config.yaml` and paste your API key:

```yaml
data:
  fred_api_key: "paste_your_key_here"
```

### Step 4: Run the Analysis (1 minute to start, then ~10-15 minutes to complete)

```bash
python run_thesis_analysis.py
```

The pipeline will:
- ✓ Download all required data automatically
- ✓ Run all econometric analyses
- ✓ Generate all figures and tables
- ✓ Save everything to `results/`

## What You'll Get

After completion, check these directories:

```
results/
├── figures/              # All thesis figures (PNG, 300 DPI)
│   ├── figure_3_1_stochastic_processes.png
│   ├── figure_4_1_price_series.png
│   ├── figure_5_1_impulse_responses.png
│   ├── figure_5_2_conditional_volatility.png
│   └── figure_5_3_vol_speculation.png
│
├── tables/               # All thesis tables (LaTeX format)
│   ├── table_4_1_variables.tex
│   ├── table_4_2_descriptive.tex
│   ├── table_5_1_unit_root.tex
│   ├── table_5_2_cointegration.tex
│   ├── table_5_3_*.tex
│   └── table_5_4_passthrough.tex
│
data/
├── processed/            # Clean datasets (CSV)
│   ├── master.csv        # Main monthly dataset
│   └── daily.csv         # Daily futures data
│
thesis_analysis.log       # Detailed execution log
```

## Using the Results in Your Thesis

### Include Figures in LaTeX

```latex
\begin{figure}[htbp]
    \centering
    \includegraphics[width=0.8\textwidth]{results/figures/figure_4_1_price_series.png}
    \caption{Time Series of Cacao and Chocolate Prices (2000-2024)}
    \label{fig:price_series}
\end{figure}
```

### Include Tables in LaTeX

```latex
\input{results/tables/table_5_1_unit_root.tex}
```

## Common Issues

### "FRED API key not found"
- Make sure you added your key to `config.yaml`
- Check that the YAML formatting is correct (no extra spaces)

### "No module named 'fredapi'"
- Run: `pip install -r requirements.txt`

### "Data download failed"
- Check your internet connection
- FRED servers may be temporarily down (retry in a few minutes)
- Some series may have been discontinued (check the log file)

### Analysis is slow
- First run takes longer (downloading data)
- Subsequent runs are faster (data cached in `data/raw/`)
- CFTC data is particularly slow (it's downloading 15+ years of weekly reports)

## Next Steps

### Explore the Data

```python
import pandas as pd

# Load processed data
df = pd.read_csv('data/processed/master.csv', index_col=0, parse_dates=True)

# Check what's available
print(df.columns)
print(df.describe())
```

### Run Custom Analyses

```python
import sys
sys.path.append('src')

from src.models.volatility import GARCHAnalysis

# Load returns
daily = pd.read_csv('data/processed/daily.csv', index_col=0, parse_dates=True)
returns = daily['Returns'].dropna()

# Estimate GARCH
garch = GARCHAnalysis(returns)
results = garch.estimate_garch(p=1, q=1)

# Get conditional volatility
cond_vol = garch.get_conditional_volatility()

# Your analysis here...
```

### Modify Parameters

Edit `config.yaml` to change:
- Date ranges
- Lag orders
- GARCH specifications
- Significance levels
- Financialization break date

Then re-run:
```bash
python run_thesis_analysis.py
```

## Getting Help

1. **Check the log file:** `thesis_analysis.log` contains detailed information
2. **Read the full README:** `README_THESIS.md` has comprehensive documentation
3. **Check module docstrings:** All functions are documented
4. **Use Jupyter notebooks:** Great for exploring and debugging

## Example: Running Just One Analysis

Instead of the full pipeline, you can run specific analyses:

```python
import yaml
import sys
sys.path.append('src')

from src.data.collectors import FREDCollector

# Load config
with open('config.yaml') as f:
    config = yaml.safe_load(f)

# Download just cocoa prices
fred = FREDCollector(config['data']['fred_api_key'])
cocoa = fred.get_series('PCOCOUSDM', '2000-01-01', '2024-12-31')

# Analyze
print(cocoa.describe())
cocoa.plot()
```

## Tips for Thesis Writing

1. **Run early, run often:** Don't wait until the last minute
2. **Keep a copy:** Results are reproducible, but keep backups
3. **Document changes:** If you modify the code, note it in your thesis
4. **Cite properly:** Reference the data sources (see README)
5. **Understand the methods:** Don't just run the code—understand what it does

## Time Estimates

- **First-time setup:** 5 minutes
- **Full pipeline execution:** 10-15 minutes
- **Re-running with cached data:** 5-7 minutes
- **Individual analyses:** 1-3 minutes each

## Hardware Requirements

- **RAM:** 4GB minimum, 8GB recommended
- **Disk Space:** ~500MB for data and results
- **Internet:** Required for data download
- **Processor:** Any modern CPU (analysis not computationally intensive)

---

**You're all set! Run the analysis and focus on interpreting the results for your thesis.**

Questions? Check `README_THESIS.md` for detailed documentation.
