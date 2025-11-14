"""
ENGIE Unlevered Beta Analysis - Beta Regression Module

This module computes equity betas via regression analysis against
the market index (STOXX Europe 600).

Author: Claude Code
Date: 2025-11-14
"""

import pandas as pd
import numpy as np
from scipy import stats
import statsmodels.api as sm
import os
import json


class BetaRegression:
    """Performs beta regression analysis."""

    def __init__(self, data_dir='../data'):
        """Initialize the beta regression analyzer.

        Args:
            data_dir: Directory containing return data
        """
        self.data_dir = data_dir
        self.results = {}

    def load_data(self, period='5Y'):
        """Load returns data for analysis.

        Args:
            period: '5Y' or '2Y'

        Returns:
            Tuple of (stock_returns_df, index_returns)
        """
        returns_file = os.path.join(self.data_dir, f'returns_{period}.csv')
        index_file = os.path.join(self.data_dir, f'index_returns_{period}.csv')

        stock_returns = pd.read_csv(returns_file, index_col=0, parse_dates=True)
        index_returns = pd.read_csv(index_file, index_col=0, parse_dates=True)

        return stock_returns, index_returns

    def compute_beta(self, stock_returns, market_returns, company_name):
        """Compute beta via OLS regression.

        Regression: R_i = alpha + beta * R_m + epsilon

        Args:
            stock_returns: Series of stock returns
            market_returns: Series of market returns
            company_name: Name of the company

        Returns:
            Dictionary with regression results
        """
        # Align data
        data = pd.DataFrame({
            'stock': stock_returns,
            'market': market_returns
        }).dropna()

        if len(data) < 30:
            print(f"Warning: Only {len(data)} observations for {company_name}")
            return None

        X = data['market'].values
        y = data['stock'].values

        # Add constant for OLS
        X_with_const = sm.add_constant(X)

        # Perform OLS regression
        model = sm.OLS(y, X_with_const)
        results = model.fit()

        # Extract results
        alpha = results.params[0]
        beta = results.params[1]
        alpha_se = results.bse[0]
        beta_se = results.bse[1]
        alpha_tstat = results.tvalues[0]
        beta_tstat = results.tvalues[1]
        alpha_pval = results.pvalues[0]
        beta_pval = results.pvalues[1]
        r_squared = results.rsquared
        n_obs = len(data)

        # Also compute with scipy for verification
        slope, intercept, r_value, p_value, std_err = stats.linregress(X, y)

        result = {
            'company': company_name,
            'beta': beta,
            'beta_se': beta_se,
            'beta_tstat': beta_tstat,
            'beta_pval': beta_pval,
            'alpha': alpha,
            'alpha_se': alpha_se,
            'alpha_tstat': alpha_tstat,
            'alpha_pval': alpha_pval,
            'r_squared': r_squared,
            'n_obs': n_obs,
            'beta_scipy': slope,  # Verification
            'r_squared_scipy': r_value**2,  # Verification
            'significant': abs(beta_tstat) >= 2.0,
            'weak_fit': r_squared < 0.05
        }

        return result

    def compute_blume_adjusted_beta(self, raw_beta):
        """Compute Blume-adjusted beta.

        Blume adjustment: beta_adj = 0.67 * beta_raw + 0.33 * 1.0

        Args:
            raw_beta: Raw regression beta

        Returns:
            Adjusted beta
        """
        return 0.67 * raw_beta + 0.33 * 1.0

    def analyze_all_companies(self, period='5Y', apply_blume=False):
        """Analyze all companies for given period.

        Args:
            period: '5Y' or '2Y'
            apply_blume: Whether to apply Blume adjustment

        Returns:
            DataFrame with beta results for all companies
        """
        print(f"\n{'='*60}")
        print(f"Computing Betas - {period} Period")
        print(f"{'='*60}")

        stock_returns, index_returns = self.load_data(period)

        results_list = []

        for company_code in stock_returns.columns:
            company_returns = stock_returns[company_code]

            # Align with market index
            if isinstance(index_returns, pd.DataFrame):
                market_returns = index_returns.iloc[:, 0]
            else:
                market_returns = index_returns

            result = self.compute_beta(company_returns, market_returns, company_code)

            if result is not None:
                if apply_blume:
                    result['beta_blume'] = self.compute_blume_adjusted_beta(result['beta'])
                results_list.append(result)

                print(f"\n{company_code}:")
                print(f"  Beta: {result['beta']:.4f} (t-stat: {result['beta_tstat']:.2f})")
                print(f"  R²: {result['r_squared']:.4f}")
                print(f"  N: {result['n_obs']}")
                if apply_blume:
                    print(f"  Blume-adjusted Beta: {result['beta_blume']:.4f}")
                if result['weak_fit']:
                    print(f"  ⚠️  WARNING: Weak fit (R² < 0.05)")
                if not result['significant']:
                    print(f"  ⚠️  WARNING: Beta not significant (|t-stat| < 2)")

        results_df = pd.DataFrame(results_list)
        results_df = results_df.set_index('company')

        # Save results
        output_file = os.path.join(self.data_dir, f'beta_results_{period}.csv')
        results_df.to_csv(output_file)
        print(f"\nResults saved to {output_file}")

        self.results[period] = results_df

        return results_df

    def generate_summary_statistics(self, period='5Y'):
        """Generate summary statistics for beta estimates.

        Args:
            period: '5Y' or '2Y'

        Returns:
            Dictionary with summary stats
        """
        if period not in self.results:
            print(f"No results for {period}. Run analyze_all_companies first.")
            return None

        df = self.results[period]

        summary = {
            'period': period,
            'n_companies': len(df),
            'beta_mean': df['beta'].mean(),
            'beta_median': df['beta'].median(),
            'beta_std': df['beta'].std(),
            'beta_min': df['beta'].min(),
            'beta_max': df['beta'].max(),
            'beta_25pct': df['beta'].quantile(0.25),
            'beta_75pct': df['beta'].quantile(0.75),
            'r_squared_mean': df['r_squared'].mean(),
            'r_squared_median': df['r_squared'].median(),
            'n_significant': df['significant'].sum(),
            'n_weak_fit': df['weak_fit'].sum()
        }

        print(f"\n{'='*60}")
        print(f"Beta Summary Statistics - {period}")
        print(f"{'='*60}")
        print(f"N Companies: {summary['n_companies']}")
        print(f"Beta - Mean: {summary['beta_mean']:.4f}, Median: {summary['beta_median']:.4f}")
        print(f"Beta - Std: {summary['beta_std']:.4f}")
        print(f"Beta - Range: [{summary['beta_min']:.4f}, {summary['beta_max']:.4f}]")
        print(f"Beta - IQR: [{summary['beta_25pct']:.4f}, {summary['beta_75pct']:.4f}]")
        print(f"R² - Mean: {summary['r_squared_mean']:.4f}, Median: {summary['r_squared_median']:.4f}")
        print(f"Significant betas (|t| >= 2): {summary['n_significant']}/{summary['n_companies']}")
        print(f"Weak fits (R² < 0.05): {summary['n_weak_fit']}/{summary['n_companies']}")

        return summary

    def compare_periods(self):
        """Compare 5Y and 2Y beta estimates."""
        if '5Y' not in self.results or '2Y' not in self.results:
            print("Need both 5Y and 2Y results. Run analyze_all_companies for both periods.")
            return None

        df_5y = self.results['5Y']
        df_2y = self.results['2Y']

        # Find common companies
        common = df_5y.index.intersection(df_2y.index)

        comparison = pd.DataFrame({
            'beta_5y': df_5y.loc[common, 'beta'],
            'beta_2y': df_2y.loc[common, 'beta'],
            'beta_diff': df_2y.loc[common, 'beta'] - df_5y.loc[common, 'beta'],
            'r2_5y': df_5y.loc[common, 'r_squared'],
            'r2_2y': df_2y.loc[common, 'r_squared']
        })

        print(f"\n{'='*60}")
        print("5Y vs 2Y Beta Comparison")
        print(f"{'='*60}")
        print(comparison)

        # Correlation between 5Y and 2Y betas
        corr = comparison['beta_5y'].corr(comparison['beta_2y'])
        print(f"\nCorrelation between 5Y and 2Y betas: {corr:.4f}")

        # Save comparison
        output_file = os.path.join(self.data_dir, 'beta_comparison_5y_vs_2y.csv')
        comparison.to_csv(output_file)

        return comparison


if __name__ == '__main__':
    # Run beta analysis
    analyzer = BetaRegression(data_dir='../data')

    # Analyze both periods
    results_5y = analyzer.analyze_all_companies('5Y', apply_blume=True)
    results_2y = analyzer.analyze_all_companies('2Y', apply_blume=True)

    # Generate summaries
    summary_5y = analyzer.generate_summary_statistics('5Y')
    summary_2y = analyzer.generate_summary_statistics('2Y')

    # Compare periods
    comparison = analyzer.compare_periods()

    print("\n" + "="*60)
    print("Beta Regression Analysis Complete!")
    print("="*60)
