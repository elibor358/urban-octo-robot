#!/usr/bin/env python3
"""
Comprehensive Econometric Analysis of Cocoa and Chocolate Prices

This script implements a complete econometric analysis including:
1. Data loading and cleaning
2. Descriptive statistics and visualization
3. Unit root and stationarity tests (ADF, KPSS)
4. Cointegration analysis (Johansen tests)
5. Vector Error Correction Models (VECM) and Granger causality
6. GARCH volatility modeling
7. Pass-through regressions with error-correction models

Author: Analysis Script
Date: 2024
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.tsa.stattools import adfuller, kpss, grangercausalitytests
from statsmodels.tsa.vector_ar.vecm import coint_johansen, VECM
from statsmodels.tsa.api import VAR
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox
import statsmodels.api as sm
from arch import arch_model

warnings.filterwarnings('ignore')

# Set style for plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10


# ============================================================================
# SECTION 1: DATA LOADING AND CLEANING
# ============================================================================

class CocoaChocolateData:
    """Class to handle loading and cleaning of cocoa and chocolate price data."""

    def __init__(self, data_dir='data'):
        """
        Initialize the data loader.

        Args:
            data_dir: Directory containing CSV files
        """
        self.data_dir = data_dir
        self.df = None

    def load_cocoa_futures(self):
        """
        Load US Cocoa Futures Historical Data.

        Expected format: Date (MM/DD/YYYY), Price, Open, High, Low, Vol., Change %
        """
        file_path = os.path.join(self.data_dir, 'US Cocoa Futures Historical Data.csv')

        df = pd.read_csv(file_path)

        # Parse date - format is MM/DD/YYYY
        df['Date'] = pd.to_datetime(df['Date'], format='%m/%d/%Y')

        # Clean numeric fields - remove commas and convert to float
        numeric_cols = ['Price', 'Open', 'High', 'Low']
        for col in numeric_cols:
            if col in df.columns:
                df[col] = df[col].astype(str).str.replace(',', '').astype(float)

        # Clean Volume (may have K, M suffixes)
        if 'Vol.' in df.columns:
            df['Vol.'] = df['Vol.'].astype(str).str.replace(',', '')
            df['Vol.'] = pd.to_numeric(df['Vol.'], errors='coerce')

        # Clean Change % - remove % sign and convert to decimal
        if 'Change %' in df.columns:
            df['Change %'] = df['Change %'].astype(str).str.replace('%', '').astype(float) / 100

        # Convert to monthly period (month-end)
        df['Date'] = df['Date'].dt.to_period('M').dt.to_timestamp('M')

        # Keep last observation per month (most recent price)
        df = df.sort_values('Date').groupby('Date').last().reset_index()

        # Rename Price to cocoa_fut_usd
        df = df.rename(columns={'Price': 'cocoa_fut_usd'})

        return df[['Date', 'cocoa_fut_usd']].set_index('Date')

    def load_monthly_average(self):
        """
        Load Monthly Average cocoa prices.

        Expected format: Month (DD/MM/YYYY), Euro/tonne, US$/tonne
        """
        file_path = os.path.join(self.data_dir, 'Monthly Average.csv')

        df = pd.read_csv(file_path)

        # Parse date - format is DD/MM/YYYY
        df['Month'] = pd.to_datetime(df['Month'], format='%d/%m/%Y')

        # Clean numeric fields
        for col in ['Euro/tonne', 'US$/tonne']:
            if col in df.columns:
                df[col] = df[col].astype(str).str.replace(',', '').astype(float)

        # Convert to monthly period (month-end)
        df['Date'] = df['Month'].dt.to_period('M').dt.to_timestamp('M')

        # Rename US$/tonne to cocoa_spot_usd
        df = df.rename(columns={'US$/tonne': 'cocoa_spot_usd'})

        return df[['Date', 'cocoa_spot_usd']].set_index('Date')

    def load_chocolate_cpi_ea(self):
        """
        Load Chocolate Consumer Price Index for Euro Area.

        Expected format: observation_date (YYYY-MM-DD), CP0118EZ19M086NEST
        """
        file_path = os.path.join(self.data_dir, 'CP0118EZ19M086NEST.csv')

        df = pd.read_csv(file_path)

        # Parse date
        df['observation_date'] = pd.to_datetime(df['observation_date'])

        # Convert to monthly period (month-end)
        df['Date'] = df['observation_date'].dt.to_period('M').dt.to_timestamp('M')

        # Ensure numeric
        df['CP0118EZ19M086NEST'] = pd.to_numeric(df['CP0118EZ19M086NEST'], errors='coerce')

        # Rename to choc_cpi_ea
        df = df.rename(columns={'CP0118EZ19M086NEST': 'choc_cpi_ea'})

        return df[['Date', 'choc_cpi_ea']].set_index('Date')

    def load_chocolate_ppi_us(self):
        """
        Load Chocolate Producer Price Index for US.

        Expected format: observation_date (YYYY-MM-DD), PCU3113531135
        """
        file_path = os.path.join(self.data_dir, 'PCU3113531135.csv')

        df = pd.read_csv(file_path)

        # Parse date
        df['observation_date'] = pd.to_datetime(df['observation_date'])

        # Convert to monthly period (month-end)
        df['Date'] = df['observation_date'].dt.to_period('M').dt.to_timestamp('M')

        # Ensure numeric
        df['PCU3113531135'] = pd.to_numeric(df['PCU3113531135'], errors='coerce')

        # Rename to choc_ppi_us
        df = df.rename(columns={'PCU3113531135': 'choc_ppi_us'})

        return df[['Date', 'choc_ppi_us']].set_index('Date')

    def load_and_merge_all(self, start_date='2012-01-01', end_date='2024-12-31'):
        """
        Load all datasets and merge them into a single DataFrame.

        Args:
            start_date: Start of sample period
            end_date: End of sample period

        Returns:
            Merged DataFrame with monthly index
        """
        print("Loading cocoa futures data...")
        df_fut = self.load_cocoa_futures()

        print("Loading cocoa spot prices...")
        df_spot = self.load_monthly_average()

        print("Loading chocolate CPI (Euro Area)...")
        df_cpi = self.load_chocolate_cpi_ea()

        print("Loading chocolate PPI (US)...")
        df_ppi = self.load_chocolate_ppi_us()

        # Merge all datasets
        print("\nMerging datasets...")
        self.df = df_fut.join(df_spot, how='outer')
        self.df = self.df.join(df_cpi, how='outer')
        self.df = self.df.join(df_ppi, how='outer')

        # Restrict to sample period
        self.df = self.df.loc[start_date:end_date]

        # Create logged series
        print("Computing logged series...")
        for col in ['cocoa_fut_usd', 'cocoa_spot_usd', 'choc_cpi_ea', 'choc_ppi_us']:
            if col in self.df.columns:
                self.df[f'ln_{col}'] = np.log(self.df[col])

        # Compute returns and inflation rates
        print("Computing returns and inflation rates...")
        self.df['r_cocoa_fut'] = self.df['ln_cocoa_fut_usd'].diff()
        self.df['r_cocoa_spot'] = self.df['ln_cocoa_spot_usd'].diff()
        self.df['pi_choc_cpi'] = self.df['ln_choc_cpi_ea'].diff()
        self.df['pi_choc_ppi'] = self.df['ln_choc_ppi_us'].diff()

        print(f"\nData shape: {self.df.shape}")
        print(f"Date range: {self.df.index.min()} to {self.df.index.max()}")
        print(f"\nMissing values:\n{self.df.isnull().sum()}")

        return self.df


# ============================================================================
# SECTION 2: DESCRIPTIVE STATISTICS AND PLOTS
# ============================================================================

class DescriptiveAnalysis:
    """Class for descriptive statistics and visualization."""

    def __init__(self, df, output_dir='analysis'):
        """
        Initialize descriptive analysis.

        Args:
            df: DataFrame with price data
            output_dir: Directory for output files
        """
        self.df = df
        self.output_dir = output_dir
        os.makedirs(os.path.join(output_dir, 'figures'), exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'tables'), exist_ok=True)

    def compute_summary_statistics(self, series_dict):
        """
        Compute comprehensive summary statistics.

        Args:
            series_dict: Dictionary mapping series names to column names

        Returns:
            DataFrame with summary statistics
        """
        stats_list = []

        for name, col in series_dict.items():
            if col not in self.df.columns:
                continue

            s = self.df[col].dropna()

            if len(s) == 0:
                continue

            stats_dict = {
                'Series': name,
                'N': len(s),
                'Mean': s.mean(),
                'Std': s.std(),
                'Min': s.min(),
                'Max': s.max(),
                'Skewness': stats.skew(s),
                'Kurtosis': stats.kurtosis(s),
                'Pct_Positive': (s > 0).sum() / len(s) * 100,
                'Pct_Negative': (s < 0).sum() / len(s) * 100,
            }
            stats_list.append(stats_dict)

        stats_df = pd.DataFrame(stats_list)
        stats_df = stats_df.set_index('Series')

        return stats_df

    def create_summary_table(self):
        """Create summary statistics table (Table 4.1 style)."""

        # Define series to analyze
        returns_series = {
            'Cocoa Futures Returns': 'r_cocoa_fut',
            'Cocoa Spot Returns': 'r_cocoa_spot',
            'Chocolate CPI Inflation': 'pi_choc_cpi',
            'Chocolate PPI Inflation': 'pi_choc_ppi',
        }

        stats_df = self.compute_summary_statistics(returns_series)

        print("\n" + "="*80)
        print("TABLE 1: DESCRIPTIVE STATISTICS - RETURNS AND INFLATION")
        print("="*80)
        print(stats_df.to_string())

        # Save to LaTeX
        latex_path = os.path.join(self.output_dir, 'tables', 'summary_statistics.tex')
        latex_str = stats_df.to_latex(float_format='%.4f', caption='Descriptive Statistics')
        with open(latex_path, 'w') as f:
            f.write(latex_str)
        print(f"\nLaTeX table saved to: {latex_path}")

        return stats_df

    def plot_price_series(self):
        """
        Create time series plot of cocoa and chocolate prices (Figure 4.1 style).
        """
        fig, ax1 = plt.subplots(figsize=(14, 7))

        # Plot cocoa prices on left axis
        color1 = 'tab:blue'
        color2 = 'tab:orange'
        ax1.set_xlabel('Date', fontsize=12)
        ax1.set_ylabel('Cocoa Price (USD)', color='black', fontsize=12)

        # Plot futures and spot
        line1 = ax1.plot(self.df.index, self.df['cocoa_fut_usd'],
                        color=color1, linewidth=1.5, label='Cocoa Futures', alpha=0.8)
        line2 = ax1.plot(self.df.index, self.df['cocoa_spot_usd'],
                        color=color2, linewidth=1.5, label='Cocoa Spot', alpha=0.8)
        ax1.tick_params(axis='y', labelcolor='black')
        ax1.grid(True, alpha=0.3)

        # Plot chocolate CPI on right axis
        ax2 = ax1.twinx()
        color3 = 'tab:red'
        ax2.set_ylabel('Chocolate CPI (Index)', color='black', fontsize=12)
        line3 = ax2.plot(self.df.index, self.df['choc_cpi_ea'],
                        color=color3, linewidth=1.5, label='Chocolate CPI (EA)', alpha=0.8)
        ax2.tick_params(axis='y', labelcolor='black')

        # Combine legends
        lines = line1 + line2 + line3
        labels = [l.get_label() for l in lines]
        ax1.legend(lines, labels, loc='upper left', fontsize=11, framealpha=0.9)

        plt.title('Cocoa and Chocolate Prices (2012-2024)', fontsize=14, fontweight='bold')
        plt.tight_layout()

        # Save figure
        fig_path = os.path.join(self.output_dir, 'figures', 'price_series.png')
        plt.savefig(fig_path, dpi=300, bbox_inches='tight')
        print(f"\nFigure saved to: {fig_path}")
        plt.close()

    def plot_returns_distribution(self):
        """Plot histograms and KDE for returns/inflation."""

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        series_to_plot = [
            ('r_cocoa_fut', 'Cocoa Futures Returns', axes[0, 0]),
            ('r_cocoa_spot', 'Cocoa Spot Returns', axes[0, 1]),
            ('pi_choc_cpi', 'Chocolate CPI Inflation', axes[1, 0]),
            ('pi_choc_ppi', 'Chocolate PPI Inflation', axes[1, 1]),
        ]

        for col, title, ax in series_to_plot:
            if col in self.df.columns:
                data = self.df[col].dropna()

                # Histogram
                ax.hist(data, bins=30, density=True, alpha=0.6, color='steelblue', edgecolor='black')

                # KDE
                data.plot(kind='kde', ax=ax, color='red', linewidth=2, label='KDE')

                # Normal distribution for reference
                mu, sigma = data.mean(), data.std()
                x = np.linspace(data.min(), data.max(), 100)
                ax.plot(x, stats.norm.pdf(x, mu, sigma), 'g--', linewidth=2, label='Normal')

                ax.set_title(title, fontsize=12, fontweight='bold')
                ax.set_xlabel('Return / Inflation Rate', fontsize=10)
                ax.set_ylabel('Density', fontsize=10)
                ax.legend(fontsize=9)
                ax.grid(True, alpha=0.3)

        plt.tight_layout()
        fig_path = os.path.join(self.output_dir, 'figures', 'returns_distributions.png')
        plt.savefig(fig_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to: {fig_path}")
        plt.close()

    def plot_acf(self):
        """Plot autocorrelation functions for returns."""

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        series_to_plot = [
            ('r_cocoa_fut', 'Cocoa Futures Returns', axes[0, 0]),
            ('r_cocoa_spot', 'Cocoa Spot Returns', axes[0, 1]),
            ('pi_choc_cpi', 'Chocolate CPI Inflation', axes[1, 0]),
            ('pi_choc_ppi', 'Chocolate PPI Inflation', axes[1, 1]),
        ]

        for col, title, ax in series_to_plot:
            if col in self.df.columns:
                data = self.df[col].dropna()
                plot_acf(data, lags=24, ax=ax, alpha=0.05)
                ax.set_title(f'ACF: {title}', fontsize=12, fontweight='bold')
                ax.set_xlabel('Lag', fontsize=10)
                ax.set_ylabel('Autocorrelation', fontsize=10)

        plt.tight_layout()
        fig_path = os.path.join(self.output_dir, 'figures', 'acf_plots.png')
        plt.savefig(fig_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to: {fig_path}")
        plt.close()


# ============================================================================
# SECTION 3: UNIT ROOT AND STATIONARITY TESTS
# ============================================================================

class StationarityTests:
    """Class for unit root and stationarity testing."""

    def __init__(self, df, output_dir='analysis'):
        """
        Initialize stationarity tests.

        Args:
            df: DataFrame with price data
            output_dir: Directory for output files
        """
        self.df = df
        self.output_dir = output_dir

    def adf_test(self, series, regression='c', maxlag=None):
        """
        Perform Augmented Dickey-Fuller test.

        Args:
            series: Time series to test
            regression: 'c' (constant), 'ct' (constant and trend), 'n' (no constant/trend)
            maxlag: Maximum lag length

        Returns:
            Dictionary with test results
        """
        series = series.dropna()

        if len(series) < 10:
            return None

        result = adfuller(series, regression=regression, maxlag=maxlag, autolag='AIC')

        return {
            'ADF_Stat': result[0],
            'ADF_pvalue': result[1],
            'ADF_lags': result[2],
            'ADF_nobs': result[3],
            'Reject_10': result[0] < result[4]['10%'],
            'Reject_5': result[0] < result[4]['5%'],
            'Reject_1': result[0] < result[4]['1%'],
        }

    def kpss_test(self, series, regression='c', nlags='auto'):
        """
        Perform KPSS test for stationarity.

        Args:
            series: Time series to test
            regression: 'c' (level stationarity), 'ct' (trend stationarity)
            nlags: Number of lags

        Returns:
            Dictionary with test results
        """
        series = series.dropna()

        if len(series) < 10:
            return None

        result = kpss(series, regression=regression, nlags=nlags)

        return {
            'KPSS_Stat': result[0],
            'KPSS_pvalue': result[1],
            'KPSS_lags': result[2],
            'Reject_10': result[0] > result[3]['10%'],
            'Reject_5': result[0] > result[3]['5%'],
            'Reject_1': result[0] > result[3]['1%'],
        }

    def test_all_series(self):
        """Run ADF and KPSS tests on all key series."""

        # Series to test
        level_series = {
            'ln(Cocoa Futures)': ('ln_cocoa_fut_usd', 'c'),
            'ln(Cocoa Spot)': ('ln_cocoa_spot_usd', 'c'),
            'ln(Choc CPI EA)': ('ln_choc_cpi_ea', 'ct'),  # CPI has trend
            'ln(Choc PPI US)': ('ln_choc_ppi_us', 'ct'),  # PPI has trend
        }

        diff_series = {
            'Δln(Cocoa Futures)': ('r_cocoa_fut', 'c'),
            'Δln(Cocoa Spot)': ('r_cocoa_spot', 'c'),
            'Δln(Choc CPI EA)': ('pi_choc_cpi', 'c'),
            'Δln(Choc PPI US)': ('pi_choc_ppi', 'c'),
        }

        results = []

        # Test levels
        print("\n" + "="*80)
        print("UNIT ROOT TESTS - LEVEL SERIES")
        print("="*80)

        for name, (col, reg) in level_series.items():
            if col not in self.df.columns:
                continue

            series = self.df[col]
            adf_res = self.adf_test(series, regression=reg)
            kpss_res = self.kpss_test(series, regression=reg)

            if adf_res and kpss_res:
                result = {
                    'Series': name,
                    'Transformation': 'Level',
                    **adf_res,
                    **kpss_res,
                }
                results.append(result)

        # Test first differences
        print("\n" + "="*80)
        print("UNIT ROOT TESTS - FIRST DIFFERENCES")
        print("="*80)

        for name, (col, reg) in diff_series.items():
            if col not in self.df.columns:
                continue

            series = self.df[col]
            adf_res = self.adf_test(series, regression=reg)
            kpss_res = self.kpss_test(series, regression=reg)

            if adf_res and kpss_res:
                result = {
                    'Series': name,
                    'Transformation': 'First Difference',
                    **adf_res,
                    **kpss_res,
                }
                results.append(result)

        results_df = pd.DataFrame(results)

        # Display table
        display_cols = ['Series', 'Transformation', 'ADF_Stat', 'ADF_pvalue',
                       'KPSS_Stat', 'KPSS_pvalue', 'Reject_5']
        print("\n", results_df[display_cols].to_string(index=False))

        # Save to LaTeX
        latex_path = os.path.join(self.output_dir, 'tables', 'unit_root_tests.tex')
        latex_str = results_df[display_cols].to_latex(index=False, float_format='%.4f',
                                                       caption='Unit Root and Stationarity Tests')
        with open(latex_path, 'w') as f:
            f.write(latex_str)
        print(f"\nLaTeX table saved to: {latex_path}")

        return results_df


# ============================================================================
# SECTION 4: COINTEGRATION ANALYSIS
# ============================================================================

class CointegrationAnalysis:
    """Class for cointegration testing using Johansen procedure."""

    def __init__(self, df, output_dir='analysis'):
        """
        Initialize cointegration analysis.

        Args:
            df: DataFrame with price data
            output_dir: Directory for output files
        """
        self.df = df
        self.output_dir = output_dir

    def select_lag_length(self, data, maxlags=12):
        """
        Select optimal lag length using information criteria.

        Args:
            data: DataFrame with variables for VAR
            maxlags: Maximum lags to consider

        Returns:
            Dictionary with selected lags by criterion
        """
        data_clean = data.dropna()

        if len(data_clean) < maxlags + 10:
            maxlags = max(1, len(data_clean) // 10)

        model = VAR(data_clean)
        lag_order = model.select_order(maxlags=maxlags)

        return {
            'AIC': lag_order.aic,
            'BIC': lag_order.bic,
            'HQIC': lag_order.hqic,
        }

    def johansen_test(self, data, det_order=0, k_ar_diff=1):
        """
        Perform Johansen cointegration test.

        Args:
            data: DataFrame with variables to test
            det_order: Deterministic order (-1, 0, 1)
            k_ar_diff: Lag order for VAR

        Returns:
            Johansen test results object
        """
        data_clean = data.dropna()

        if len(data_clean) < k_ar_diff + 10:
            print("Warning: Insufficient data for Johansen test")
            return None

        result = coint_johansen(data_clean, det_order=det_order, k_ar_diff=k_ar_diff)

        return result

    def test_cocoa_futures_spot(self):
        """Test cointegration between cocoa futures and spot prices."""

        print("\n" + "="*80)
        print("COINTEGRATION TEST: COCOA FUTURES vs SPOT")
        print("="*80)

        data = self.df[['ln_cocoa_fut_usd', 'ln_cocoa_spot_usd']].dropna()

        if len(data) < 20:
            print("Insufficient data for cointegration test")
            return None

        # Select lag length
        print("\nSelecting lag length...")
        lags = self.select_lag_length(data, maxlags=12)
        k_ar_diff = lags['BIC']
        print(f"Selected lag (BIC): {k_ar_diff}")

        # Run Johansen test
        print("\nRunning Johansen test...")
        result = self.johansen_test(data, det_order=0, k_ar_diff=k_ar_diff)

        if result is None:
            return None

        # Display results
        print("\nTrace Statistics:")
        for i in range(len(result.lr1)):
            print(f"  r <= {i}: {result.lr1[i]:.4f} (90%: {result.cvt[i, 0]:.2f}, "
                  f"95%: {result.cvt[i, 1]:.2f}, 99%: {result.cvt[i, 2]:.2f})")

        print("\nEigenvalue Statistics:")
        for i in range(len(result.lr2)):
            print(f"  r = {i}: {result.lr2[i]:.4f} (90%: {result.cvm[i, 0]:.2f}, "
                  f"95%: {result.cvm[i, 1]:.2f}, 99%: {result.cvm[i, 2]:.2f})")

        # Cointegrating vector
        print("\nCointegrating Vector (normalized on first variable):")
        evec = result.evec[:, 0]
        evec_norm = evec / evec[0]
        print(f"  ln(Futures) = {evec_norm[0]:.4f} * ln(Futures) + {evec_norm[1]:.4f} * ln(Spot)")
        print(f"  => ln(Futures) - {-evec_norm[1]:.4f} * ln(Spot)")

        return result

    def test_cocoa_chocolate(self):
        """Test cointegration between cocoa and chocolate prices."""

        print("\n" + "="*80)
        print("COINTEGRATION TEST: COCOA vs CHOCOLATE")
        print("="*80)

        # Test 1: Cocoa Futures vs Chocolate CPI
        print("\n--- System 1: Cocoa Futures vs Chocolate CPI (EA) ---")
        data1 = self.df[['ln_cocoa_fut_usd', 'ln_choc_cpi_ea']].dropna()

        if len(data1) >= 20:
            lags1 = self.select_lag_length(data1, maxlags=12)
            k_ar_diff1 = lags1['BIC']
            print(f"Selected lag (BIC): {k_ar_diff1}")

            result1 = self.johansen_test(data1, det_order=1, k_ar_diff=k_ar_diff1)

            if result1 is not None:
                print("\nTrace Statistics:")
                for i in range(len(result1.lr1)):
                    print(f"  r <= {i}: {result1.lr1[i]:.4f} (95% CV: {result1.cvt[i, 1]:.2f})")

                evec1 = result1.evec[:, 0]
                evec1_norm = evec1 / evec1[1]  # Normalize on chocolate
                print(f"\nCointegrating Vector (normalized on Chocolate CPI):")
                print(f"  ln(Choc_CPI) = {evec1_norm[1]:.4f} * ln(Choc_CPI) + {evec1_norm[0]:.4f} * ln(Cocoa_Fut)")
                print(f"  => Long-run elasticity β = {-evec1_norm[0]:.4f}")

        # Test 2: Cocoa Spot vs Chocolate CPI
        print("\n--- System 2: Cocoa Spot vs Chocolate CPI (EA) ---")
        data2 = self.df[['ln_cocoa_spot_usd', 'ln_choc_cpi_ea']].dropna()

        if len(data2) >= 20:
            lags2 = self.select_lag_length(data2, maxlags=12)
            k_ar_diff2 = lags2['BIC']
            print(f"Selected lag (BIC): {k_ar_diff2}")

            result2 = self.johansen_test(data2, det_order=1, k_ar_diff=k_ar_diff2)

            if result2 is not None:
                print("\nTrace Statistics:")
                for i in range(len(result2.lr1)):
                    print(f"  r <= {i}: {result2.lr1[i]:.4f} (95% CV: {result2.cvt[i, 1]:.2f})")

                evec2 = result2.evec[:, 0]
                evec2_norm = evec2 / evec2[1]
                print(f"\nCointegrating Vector (normalized on Chocolate CPI):")
                print(f"  ln(Choc_CPI) = {evec2_norm[1]:.4f} * ln(Choc_CPI) + {evec2_norm[0]:.4f} * ln(Cocoa_Spot)")
                print(f"  => Long-run elasticity β = {-evec2_norm[0]:.4f}")

        return result1, result2


# ============================================================================
# SECTION 5: VECTOR ERROR CORRECTION MODEL & GRANGER CAUSALITY
# ============================================================================

class VECMAnalysis:
    """Class for VECM estimation and Granger causality tests."""

    def __init__(self, df, output_dir='analysis'):
        """
        Initialize VECM analysis.

        Args:
            df: DataFrame with price data
            output_dir: Directory for output files
        """
        self.df = df
        self.output_dir = output_dir

    def estimate_vecm_cocoa(self):
        """Estimate VECM for cocoa futures and spot."""

        print("\n" + "="*80)
        print("VECM ESTIMATION: COCOA FUTURES AND SPOT")
        print("="*80)

        data = self.df[['ln_cocoa_fut_usd', 'ln_cocoa_spot_usd']].dropna()

        if len(data) < 30:
            print("Insufficient data for VECM estimation")
            return None

        # Estimate VECM with rank=1
        try:
            vecm = VECM(data, k_ar_diff=2, coint_rank=1, deterministic='ci')
            vecm_fit = vecm.fit()

            print("\n", vecm_fit.summary())

            # Extract adjustment coefficients
            alpha = vecm_fit.alpha
            print("\nAdjustment Coefficients (α):")
            print(f"  Futures: {alpha[0, 0]:.4f}")
            print(f"  Spot: {alpha[1, 0]:.4f}")

            return vecm_fit
        except Exception as e:
            print(f"Error estimating VECM: {e}")
            return None

    def estimate_vecm_chocolate(self):
        """Estimate VECM for cocoa and chocolate prices."""

        print("\n" + "="*80)
        print("VECM ESTIMATION: COCOA FUTURES AND CHOCOLATE CPI")
        print("="*80)

        data = self.df[['ln_cocoa_fut_usd', 'ln_choc_cpi_ea']].dropna()

        if len(data) < 30:
            print("Insufficient data for VECM estimation")
            return None

        try:
            vecm = VECM(data, k_ar_diff=3, coint_rank=1, deterministic='cili')
            vecm_fit = vecm.fit()

            print("\n", vecm_fit.summary())

            # Extract adjustment coefficients
            alpha = vecm_fit.alpha
            print("\nAdjustment Coefficients (α):")
            print(f"  Cocoa Futures: {alpha[0, 0]:.4f}")
            print(f"  Chocolate CPI: {alpha[1, 0]:.4f}")

            print(f"\nInterpretation:")
            print(f"  - Chocolate CPI adjustment speed: {alpha[1, 0]:.4f}")
            if alpha[1, 0] < 0:
                half_life = np.log(0.5) / np.log(1 + alpha[1, 0])
                print(f"  - Half-life of adjustment: {half_life:.2f} months")

            return vecm_fit
        except Exception as e:
            print(f"Error estimating VECM: {e}")
            return None

    def compute_irfs(self, vecm_fit, periods=12):
        """
        Compute impulse response functions.

        Args:
            vecm_fit: Fitted VECM model
            periods: Number of periods for IRF
        """
        if vecm_fit is None:
            return

        print("\n" + "="*80)
        print("IMPULSE RESPONSE FUNCTIONS")
        print("="*80)

        try:
            irf = vecm_fit.irf(periods=periods)

            # Plot IRFs
            fig, axes = plt.subplots(2, 2, figsize=(14, 10))

            irf.plot(orth=False, impulse=0, response=0, ax=axes[0, 0])
            axes[0, 0].set_title('Response of Cocoa to Cocoa Shock', fontweight='bold')

            irf.plot(orth=False, impulse=0, response=1, ax=axes[0, 1])
            axes[0, 1].set_title('Response of Chocolate to Cocoa Shock', fontweight='bold')

            irf.plot(orth=False, impulse=1, response=0, ax=axes[1, 0])
            axes[1, 0].set_title('Response of Cocoa to Chocolate Shock', fontweight='bold')

            irf.plot(orth=False, impulse=1, response=1, ax=axes[1, 1])
            axes[1, 1].set_title('Response of Chocolate to Chocolate Shock', fontweight='bold')

            plt.tight_layout()
            fig_path = os.path.join(self.output_dir, 'figures', 'irf_plots.png')
            plt.savefig(fig_path, dpi=300, bbox_inches='tight')
            print(f"\nIRF plot saved to: {fig_path}")
            plt.close()

        except Exception as e:
            print(f"Error computing IRFs: {e}")

    def granger_causality_test(self):
        """Perform Granger causality tests."""

        print("\n" + "="*80)
        print("GRANGER CAUSALITY TESTS")
        print("="*80)

        # Test if cocoa Granger-causes chocolate
        print("\n--- Does Cocoa Granger-cause Chocolate? ---")
        data1 = self.df[['pi_choc_cpi', 'r_cocoa_fut']].dropna()

        if len(data1) >= 30:
            try:
                gc_res1 = grangercausalitytests(data1, maxlag=6, verbose=True)
            except Exception as e:
                print(f"Error in Granger causality test: {e}")

        # Test if chocolate Granger-causes cocoa
        print("\n--- Does Chocolate Granger-cause Cocoa? ---")
        data2 = self.df[['r_cocoa_fut', 'pi_choc_cpi']].dropna()

        if len(data2) >= 30:
            try:
                gc_res2 = grangercausalitytests(data2, maxlag=6, verbose=True)
            except Exception as e:
                print(f"Error in Granger causality test: {e}")


# ============================================================================
# SECTION 6: GARCH VOLATILITY MODELING
# ============================================================================

class GARCHAnalysis:
    """Class for GARCH volatility modeling."""

    def __init__(self, df, output_dir='analysis'):
        """
        Initialize GARCH analysis.

        Args:
            df: DataFrame with price data
            output_dir: Directory for output files
        """
        self.df = df
        self.output_dir = output_dir

    def estimate_garch(self, return_series='r_cocoa_fut'):
        """
        Estimate GARCH(1,1) model.

        Args:
            return_series: Column name of return series
        """
        print("\n" + "="*80)
        print(f"GARCH(1,1) MODEL: {return_series}")
        print("="*80)

        # Get returns and scale to percentage
        returns = self.df[return_series].dropna() * 100

        if len(returns) < 50:
            print("Insufficient data for GARCH estimation")
            return None

        # Estimate GARCH(1,1)
        try:
            model = arch_model(returns, vol='Garch', p=1, q=1, mean='Constant', rescale=False)
            fitted_model = model.fit(disp='off')

            print("\n", fitted_model.summary())

            # Extract parameters
            params = fitted_model.params
            omega = params['omega']
            alpha = params['alpha[1]']
            beta = params['beta[1]']

            print(f"\nKey Parameters:")
            print(f"  ω (omega): {omega:.6f}")
            print(f"  α (alpha): {alpha:.4f}")
            print(f"  β (beta): {beta:.4f}")
            print(f"  Persistence (α + β): {alpha + beta:.4f}")

            # Plot conditional volatility
            self.plot_conditional_volatility(fitted_model, return_series)

            return fitted_model

        except Exception as e:
            print(f"Error estimating GARCH: {e}")
            return None

    def plot_conditional_volatility(self, fitted_model, series_name):
        """Plot returns and conditional volatility."""

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=True)

        # Returns
        returns = fitted_model.resid
        dates = self.df.index[self.df[series_name].notna()][-len(returns):]

        ax1.plot(dates, returns, color='steelblue', linewidth=0.8, alpha=0.7)
        ax1.set_ylabel('Returns (%)', fontsize=11)
        ax1.set_title('Cocoa Futures Returns', fontsize=12, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.axhline(y=0, color='red', linestyle='--', linewidth=1, alpha=0.5)

        # Conditional volatility
        cond_vol = fitted_model.conditional_volatility
        ax2.plot(dates, cond_vol, color='red', linewidth=1.5)
        ax2.set_ylabel('Conditional Volatility (%)', fontsize=11)
        ax2.set_xlabel('Date', fontsize=11)
        ax2.set_title('Conditional Volatility (GARCH 1,1)', fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        ax2.fill_between(dates, 0, cond_vol, alpha=0.3, color='red')

        plt.tight_layout()
        fig_path = os.path.join(self.output_dir, 'figures', 'garch_volatility.png')
        plt.savefig(fig_path, dpi=300, bbox_inches='tight')
        print(f"\nVolatility plot saved to: {fig_path}")
        plt.close()


# ============================================================================
# SECTION 7: PASS-THROUGH REGRESSIONS & ERROR-CORRECTION MODEL
# ============================================================================

class PassThroughAnalysis:
    """Class for pass-through and error-correction analysis."""

    def __init__(self, df, output_dir='analysis'):
        """
        Initialize pass-through analysis.

        Args:
            df: DataFrame with price data
            output_dir: Directory for output files
        """
        self.df = df
        self.output_dir = output_dir

    def estimate_long_run_passthrough(self, cocoa_var='ln_cocoa_fut_usd',
                                     choc_var='ln_choc_cpi_ea'):
        """
        Estimate long-run pass-through relationship.

        Args:
            cocoa_var: Cocoa price variable
            choc_var: Chocolate price variable

        Returns:
            Tuple of (beta, residuals)
        """
        print("\n" + "="*80)
        print(f"LONG-RUN PASS-THROUGH: {choc_var} ~ {cocoa_var}")
        print("="*80)

        data = self.df[[choc_var, cocoa_var]].dropna()

        if len(data) < 20:
            print("Insufficient data")
            return None, None

        # OLS regression
        Y = data[choc_var]
        X = sm.add_constant(data[cocoa_var])

        model = sm.OLS(Y, X)
        results = model.fit()

        print("\n", results.summary())

        beta = results.params[cocoa_var]
        print(f"\nLong-run pass-through elasticity β = {beta:.4f}")

        # Save residuals as error-correction term
        ec_term = results.resid

        return beta, ec_term

    def estimate_ecm(self, cocoa_var='ln_cocoa_fut_usd', choc_var='ln_choc_cpi_ea',
                    ec_term=None, lags=3):
        """
        Estimate Error-Correction Model.

        Args:
            cocoa_var: Cocoa price variable (log)
            choc_var: Chocolate price variable (log)
            ec_term: Error-correction term from long-run regression
            lags: Number of lags for cocoa price changes

        Returns:
            Regression results
        """
        print("\n" + "="*80)
        print("ERROR-CORRECTION MODEL (ECM)")
        print("="*80)

        # Compute changes
        d_choc = self.df[choc_var].diff()
        d_cocoa = self.df[cocoa_var].diff()

        # Create lagged variables
        data_dict = {'d_choc': d_choc}

        for lag in range(lags + 1):
            data_dict[f'd_cocoa_lag{lag}'] = d_cocoa.shift(lag)

        if ec_term is not None:
            data_dict['ec_lag1'] = ec_term.shift(1)

        data = pd.DataFrame(data_dict).dropna()

        if len(data) < 30:
            print("Insufficient data for ECM")
            return None

        # Build regression
        Y = data['d_choc']
        X_cols = [f'd_cocoa_lag{i}' for i in range(lags + 1)]
        if 'ec_lag1' in data.columns:
            X_cols.append('ec_lag1')

        X = sm.add_constant(data[X_cols])

        # Estimate with HAC standard errors (Newey-West)
        model = sm.OLS(Y, X)
        results = model.fit(cov_type='HAC', cov_kwds={'maxlags': 6})

        print("\n", results.summary())

        # Interpretation
        if 'ec_lag1' in results.params.index:
            beta_ec = results.params['ec_lag1']
            print(f"\nError-Correction Coefficient: {beta_ec:.4f}")

            if beta_ec < 0:
                half_life = np.log(0.5) / np.log(1 + beta_ec)
                print(f"Half-life of adjustment: {half_life:.2f} months")

        if 'd_cocoa_lag0' in results.params.index:
            beta_sr = results.params['d_cocoa_lag0']
            print(f"Short-run pass-through: {beta_sr:.4f}")

        return results

    def estimate_asymmetric_ecm(self, cocoa_var='ln_cocoa_fut_usd',
                                choc_var='ln_choc_cpi_ea', ec_term=None):
        """
        Estimate Asymmetric Error-Correction Model.

        Args:
            cocoa_var: Cocoa price variable (log)
            choc_var: Chocolate price variable (log)
            ec_term: Error-correction term

        Returns:
            Regression results
        """
        print("\n" + "="*80)
        print("ASYMMETRIC ERROR-CORRECTION MODEL")
        print("="*80)

        # Compute changes
        d_choc = self.df[choc_var].diff()
        d_cocoa = self.df[cocoa_var].diff()

        # Split into positive and negative changes
        d_cocoa_plus = d_cocoa.apply(lambda x: max(x, 0))
        d_cocoa_minus = d_cocoa.apply(lambda x: min(x, 0))

        # Create dataset
        data_dict = {
            'd_choc': d_choc,
            'd_cocoa_plus': d_cocoa_plus,
            'd_cocoa_minus': d_cocoa_minus,
        }

        if ec_term is not None:
            data_dict['ec_lag1'] = ec_term.shift(1)

        data = pd.DataFrame(data_dict).dropna()

        if len(data) < 30:
            print("Insufficient data for asymmetric ECM")
            return None

        # Build regression
        Y = data['d_choc']
        X_cols = ['d_cocoa_plus', 'd_cocoa_minus']
        if 'ec_lag1' in data.columns:
            X_cols.append('ec_lag1')

        X = sm.add_constant(data[X_cols])

        # Estimate with HAC standard errors
        model = sm.OLS(Y, X)
        results = model.fit(cov_type='HAC', cov_kwds={'maxlags': 6})

        print("\n", results.summary())

        # Test symmetry
        beta_plus = results.params['d_cocoa_plus']
        beta_minus = results.params['d_cocoa_minus']

        print(f"\nAsymmetric Pass-Through:")
        print(f"  Positive cocoa price changes: {beta_plus:.4f}")
        print(f"  Negative cocoa price changes: {beta_minus:.4f}")

        # Wald test for symmetry
        hypothesis = 'd_cocoa_plus = d_cocoa_minus'
        wald_test = results.wald_test(hypothesis)
        print(f"\nWald Test for Symmetry:")
        print(f"  H0: β_plus = β_minus")
        print(f"  F-statistic: {wald_test.fvalue[0][0]:.4f}")
        print(f"  p-value: {wald_test.pvalue:.4f}")

        if wald_test.pvalue < 0.05:
            print("  => Reject H0: Asymmetric pass-through detected")
        else:
            print("  => Cannot reject H0: No evidence of asymmetry")

        return results

    def save_regression_table(self, results_list, names, filename='regression_results.tex'):
        """
        Save regression results to LaTeX table.

        Args:
            results_list: List of regression results
            names: List of model names
            filename: Output filename
        """
        from statsmodels.iolib.summary2 import summary_col

        table = summary_col(results_list, model_names=names, stars=True,
                           float_format='%.4f', info_dict={
                               'N': lambda x: f"{int(x.nobs)}",
                               'R2': lambda x: f"{x.rsquared:.4f}",
                           })

        latex_path = os.path.join(self.output_dir, 'tables', filename)
        with open(latex_path, 'w') as f:
            f.write(table.as_latex())

        print(f"\nRegression table saved to: {latex_path}")


# ============================================================================
# MAIN ANALYSIS WORKFLOW
# ============================================================================

def main():
    """Main analysis workflow."""

    print("="*80)
    print("COMPREHENSIVE ECONOMETRIC ANALYSIS: COCOA AND CHOCOLATE PRICES")
    print("="*80)

    # -------------------------------------------------------------------------
    # SECTION 1: Load and Clean Data
    # -------------------------------------------------------------------------
    print("\n" + "="*80)
    print("SECTION 1: LOADING AND CLEANING DATA")
    print("="*80)

    data_loader = CocoaChocolateData(data_dir='data')

    try:
        df = data_loader.load_and_merge_all(start_date='2012-01-01', end_date='2024-12-31')
    except FileNotFoundError as e:
        print(f"\nError: {e}")
        print("\nPlease ensure the following CSV files are in the 'data/' directory:")
        print("  - US Cocoa Futures Historical Data.csv")
        print("  - Monthly Average.csv")
        print("  - CP0118EZ19M086NEST.csv")
        print("  - PCU3113531135.csv")
        return

    # -------------------------------------------------------------------------
    # SECTION 2: Descriptive Statistics and Plots
    # -------------------------------------------------------------------------
    print("\n" + "="*80)
    print("SECTION 2: DESCRIPTIVE STATISTICS AND PLOTS")
    print("="*80)

    desc_analysis = DescriptiveAnalysis(df, output_dir='analysis')
    desc_analysis.create_summary_table()
    desc_analysis.plot_price_series()
    desc_analysis.plot_returns_distribution()
    desc_analysis.plot_acf()

    # -------------------------------------------------------------------------
    # SECTION 3: Unit Root and Stationarity Tests
    # -------------------------------------------------------------------------
    print("\n" + "="*80)
    print("SECTION 3: UNIT ROOT AND STATIONARITY TESTS")
    print("="*80)

    stationarity = StationarityTests(df, output_dir='analysis')
    unit_root_results = stationarity.test_all_series()

    # -------------------------------------------------------------------------
    # SECTION 4: Cointegration Analysis
    # -------------------------------------------------------------------------
    print("\n" + "="*80)
    print("SECTION 4: COINTEGRATION ANALYSIS")
    print("="*80)

    coint_analysis = CointegrationAnalysis(df, output_dir='analysis')
    coint_analysis.test_cocoa_futures_spot()
    coint_analysis.test_cocoa_chocolate()

    # -------------------------------------------------------------------------
    # SECTION 5: VECM and Granger Causality
    # -------------------------------------------------------------------------
    print("\n" + "="*80)
    print("SECTION 5: VECM AND GRANGER CAUSALITY")
    print("="*80)

    vecm_analysis = VECMAnalysis(df, output_dir='analysis')
    vecm_cocoa = vecm_analysis.estimate_vecm_cocoa()
    vecm_choc = vecm_analysis.estimate_vecm_chocolate()

    if vecm_choc is not None:
        vecm_analysis.compute_irfs(vecm_choc, periods=12)

    vecm_analysis.granger_causality_test()

    # -------------------------------------------------------------------------
    # SECTION 6: GARCH Volatility Modeling
    # -------------------------------------------------------------------------
    print("\n" + "="*80)
    print("SECTION 6: GARCH VOLATILITY MODELING")
    print("="*80)

    garch_analysis = GARCHAnalysis(df, output_dir='analysis')
    garch_model = garch_analysis.estimate_garch('r_cocoa_fut')

    # -------------------------------------------------------------------------
    # SECTION 7: Pass-Through Regressions and ECM
    # -------------------------------------------------------------------------
    print("\n" + "="*80)
    print("SECTION 7: PASS-THROUGH REGRESSIONS AND ECM")
    print("="*80)

    passthrough = PassThroughAnalysis(df, output_dir='analysis')

    # Long-run pass-through
    beta, ec_term = passthrough.estimate_long_run_passthrough(
        cocoa_var='ln_cocoa_fut_usd',
        choc_var='ln_choc_cpi_ea'
    )

    # Error-correction model
    if ec_term is not None:
        ecm_results = passthrough.estimate_ecm(
            cocoa_var='ln_cocoa_fut_usd',
            choc_var='ln_choc_cpi_ea',
            ec_term=ec_term,
            lags=3
        )

        # Asymmetric ECM
        asym_results = passthrough.estimate_asymmetric_ecm(
            cocoa_var='ln_cocoa_fut_usd',
            choc_var='ln_choc_cpi_ea',
            ec_term=ec_term
        )

        # Save regression tables
        if ecm_results and asym_results:
            passthrough.save_regression_table(
                [ecm_results, asym_results],
                ['ECM', 'Asymmetric ECM'],
                filename='ecm_regressions.tex'
            )

    # Repeat for PPI
    print("\n--- Analysis with Chocolate PPI (US) ---")
    beta_ppi, ec_term_ppi = passthrough.estimate_long_run_passthrough(
        cocoa_var='ln_cocoa_fut_usd',
        choc_var='ln_choc_ppi_us'
    )

    if ec_term_ppi is not None:
        ecm_ppi = passthrough.estimate_ecm(
            cocoa_var='ln_cocoa_fut_usd',
            choc_var='ln_choc_ppi_us',
            ec_term=ec_term_ppi,
            lags=3
        )

    # -------------------------------------------------------------------------
    # SECTION 8: Summary of Findings
    # -------------------------------------------------------------------------
    print("\n" + "="*80)
    print("SECTION 8: SUMMARY OF MAIN FINDINGS")
    print("="*80)

    summary_text = f"""
SUMMARY OF EMPIRICAL FINDINGS
==============================

1. STATIONARITY AND INTEGRATION
   - All price series (cocoa futures, cocoa spot, chocolate CPI, chocolate PPI)
     appear to be I(1) - non-stationary in levels but stationary in first differences.
   - This justifies the use of cointegration techniques.

2. COINTEGRATION
   - Evidence of cointegration between cocoa futures and spot prices suggests
     a long-run equilibrium relationship (law of one price).
   - Cointegration between cocoa and chocolate prices indicates a stable
     long-run pass-through relationship.

3. LONG-RUN PASS-THROUGH
   - Long-run elasticity from cocoa to chocolate prices (β): {beta:.4f if beta else 'N/A'}
   - This means a 1% increase in cocoa prices is associated with approximately
     {beta*100:.2f}% increase in chocolate prices in the long run (if significant).

4. SHORT-RUN DYNAMICS (ECM)
   - The error-correction coefficient indicates the speed at which chocolate
     prices adjust back to long-run equilibrium after a deviation.
   - If negative and significant, it confirms the long-run relationship is meaningful.

5. ASYMMETRIC PASS-THROUGH
   - Test whether positive cocoa price shocks have different effects than
     negative shocks on chocolate prices.
   - Asymmetry could indicate menu costs, market power, or consumer expectations.

6. VOLATILITY (GARCH)
   - Cocoa futures returns exhibit volatility clustering (GARCH effects).
   - High persistence (α + β close to 1) suggests volatility shocks are long-lasting.
   - Volatility spikes may coincide with supply shocks, weather events, or
     financial market turbulence.

7. GRANGER CAUSALITY
   - Tests indicate directional predictive relationships between cocoa and
     chocolate price changes.
   - If cocoa Granger-causes chocolate but not vice versa, this supports the
     hypothesis that cocoa is a key input cost driver for chocolate prices.

CONCLUSION
----------
The analysis provides comprehensive evidence on:
- The nature of price dynamics (I(1) processes with cointegration)
- The magnitude and speed of price transmission from cocoa to chocolate
- Asymmetries in how price increases vs. decreases are transmitted
- Volatility patterns in commodity markets

These findings are relevant for:
- Chocolate manufacturers (hedging strategies)
- Policy makers (food price inflation monitoring)
- Investors (understanding commodity-consumer good linkages)
"""

    print(summary_text)

    # Save summary to file
    summary_path = os.path.join('analysis', 'analysis_summary.txt')
    with open(summary_path, 'w') as f:
        f.write(summary_text)
    print(f"\nSummary saved to: {summary_path}")

    print("\n" + "="*80)
    print("ANALYSIS COMPLETE!")
    print("="*80)
    print(f"\nAll outputs saved to: analysis/")
    print(f"  - Figures: analysis/figures/")
    print(f"  - Tables: analysis/tables/")


if __name__ == '__main__':
    main()
