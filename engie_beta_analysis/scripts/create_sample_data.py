"""
Create Sample Market Data for ENGIE Beta Analysis

This script creates synthetic market data for demonstration purposes
when real market data cannot be downloaded.

Note: For production analysis, use real market data from:
- Yahoo Finance (via yfinance)
- Bloomberg Terminal
- FactSet
- Refinitiv Eikon
- or other professional data sources

Author: Claude Code
Date: 2025-11-14
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta
import json


class SampleDataGenerator:
    """Generates realistic sample market data for demonstration."""

    def __init__(self, data_dir='../data'):
        """Initialize the sample data generator.

        Args:
            data_dir: Directory to save sample data
        """
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)

        # Set random seed for reproducibility
        np.random.seed(42)

        # Company codes
        self.companies = [
            'ENGIE', 'ENEL', 'IBERDROLA', 'RWE', 'EDP', 'SSE',
            'NATURGY', 'FORTUM', 'VERBUND', 'CENTRICA', 'ORSTED'
        ]

        # Realistic beta parameters for utilities
        # (true unlevered betas around 0.60-0.80 for European utilities)
        self.true_betas = {
            'ENGIE': 0.70,
            'ENEL': 0.75,
            'IBERDROLA': 0.65,
            'RWE': 0.80,
            'EDP': 0.72,
            'SSE': 0.68,
            'NATURGY': 0.73,
            'FORTUM': 0.77,
            'VERBUND': 0.60,
            'CENTRICA': 0.85,
            'ORSTED': 0.90  # Higher beta (renewables growth story)
        }

        # Leverage factors to get levered betas
        self.leverage_factors = {
            'ENGIE': 1.45,      # β_e ≈ 1.02
            'ENEL': 1.40,       # β_e ≈ 1.05
            'IBERDROLA': 1.35,  # β_e ≈ 0.88
            'RWE': 1.48,        # β_e ≈ 1.18
            'EDP': 1.42,        # β_e ≈ 1.02
            'SSE': 1.38,        # β_e ≈ 0.94
            'NATURGY': 1.40,    # β_e ≈ 1.02
            'FORTUM': 1.46,     # β_e ≈ 1.12
            'VERBUND': 1.28,    # β_e ≈ 0.77 (low leverage)
            'CENTRICA': 1.50,   # β_e ≈ 1.28
            'ORSTED': 1.55      # β_e ≈ 1.40 (high leverage + growth)
        }

    def generate_market_index(self, n_periods=260, annual_return=0.08, annual_vol=0.18):
        """Generate market index returns (STOXX 600).

        Args:
            n_periods: Number of weekly periods
            annual_return: Expected annual return
            annual_vol: Annual volatility

        Returns:
            Series of weekly returns
        """
        # Convert to weekly parameters
        weekly_return = (1 + annual_return) ** (1/52) - 1
        weekly_vol = annual_vol / np.sqrt(52)

        # Generate returns
        returns = np.random.normal(weekly_return, weekly_vol, n_periods)

        # Create dates (working backwards from today)
        end_date = datetime.now()
        dates = [end_date - timedelta(weeks=i) for i in range(n_periods)]
        dates.reverse()

        return pd.Series(returns, index=dates, name='market')

    def generate_stock_returns(self, market_returns, beta_levered, company_name,
                              r_squared=0.25, alpha_annual=0.0):
        """Generate stock returns correlated with market.

        Args:
            market_returns: Series of market returns
            beta_levered: Levered beta
            company_name: Name of company
            r_squared: Target R² for regression
            alpha_annual: Annual alpha (excess return)

        Returns:
            Series of stock returns
        """
        n_periods = len(market_returns)

        # Convert alpha to weekly
        alpha_weekly = (1 + alpha_annual) ** (1/52) - 1

        # Systematic component (correlation with market)
        systematic = beta_levered * market_returns

        # Idiosyncratic component (company-specific noise)
        # Adjust idiosyncratic vol to achieve target R²
        market_var = np.var(market_returns)
        systematic_var = (beta_levered ** 2) * market_var

        if r_squared >= 0.99:
            idio_vol = 0.001
        else:
            total_var = systematic_var / r_squared
            idio_var = total_var - systematic_var
            idio_vol = np.sqrt(idio_var)

        idiosyncratic = np.random.normal(0, idio_vol, n_periods)

        # Total returns = alpha + beta * market + idiosyncratic
        returns = alpha_weekly + systematic + idiosyncratic

        return pd.Series(returns, index=market_returns.index, name=company_name)

    def generate_all_data(self, n_periods_5y=260, n_periods_2y=104):
        """Generate complete sample dataset.

        Args:
            n_periods_5y: Number of weeks for 5Y data (~5 years)
            n_periods_2y: Number of weeks for 2Y data (~2 years)

        Returns:
            Dictionary with all data
        """
        print("="*60)
        print("Generating Sample Market Data")
        print("="*60)
        print("\nNOTE: This is SYNTHETIC data for demonstration only!")
        print("For production analysis, use real market data.\n")

        # Generate market index returns
        print("Generating market index (STOXX 600)...")
        market_5y = self.generate_market_index(n_periods=n_periods_5y)
        market_2y = market_5y.iloc[-n_periods_2y:]

        # Generate stock returns for each company
        returns_5y = pd.DataFrame()
        returns_2y = pd.DataFrame()

        print("\nGenerating stock returns for each company:")
        for company in self.companies:
            print(f"  {company}...", end='')

            beta_unlev = self.true_betas[company]
            lev_factor = self.leverage_factors[company]
            beta_lev = beta_unlev * lev_factor

            # Different R² for different companies (more realistic)
            r_squared = np.random.uniform(0.15, 0.35)

            # 5Y data
            stock_ret_5y = self.generate_stock_returns(
                market_5y, beta_lev, company, r_squared=r_squared
            )
            returns_5y[company] = stock_ret_5y

            # 2Y data (last 2 years of 5Y)
            returns_2y[company] = stock_ret_5y.iloc[-n_periods_2y:]

            print(f" β_e={beta_lev:.3f}, R²~{r_squared:.2f}")

        # Save data
        print("\nSaving data files...")

        # Returns
        returns_5y.to_csv(os.path.join(self.data_dir, 'returns_5Y.csv'))
        returns_2y.to_csv(os.path.join(self.data_dir, 'returns_2Y.csv'))

        # Index returns
        market_5y.to_csv(os.path.join(self.data_dir, 'index_returns_5Y.csv'))
        market_2y.to_csv(os.path.join(self.data_dir, 'index_returns_2Y.csv'))

        # Prices (construct from returns, starting at 100)
        prices_5y = pd.DataFrame()
        prices_2y = pd.DataFrame()

        for company in self.companies:
            price_5y = (1 + returns_5y[company]).cumprod() * 100
            prices_5y[company] = price_5y
            prices_2y[company] = price_5y.iloc[-n_periods_2y:]

        prices_5y.to_csv(os.path.join(self.data_dir, 'prices_5Y.csv'))
        prices_2y.to_csv(os.path.join(self.data_dir, 'prices_2Y.csv'))

        # Index prices
        index_price_5y = (1 + market_5y).cumprod() * 100
        index_price_2y = index_price_5y.iloc[-n_periods_2y:]

        index_price_5y.to_csv(os.path.join(self.data_dir, 'index_prices_5Y.csv'))
        index_price_2y.to_csv(os.path.join(self.data_dir, 'index_prices_2Y.csv'))

        # Save metadata
        metadata = {
            'data_type': 'SYNTHETIC - FOR DEMONSTRATION ONLY',
            'generation_date': datetime.now().isoformat(),
            'n_periods_5y': n_periods_5y,
            'n_periods_2y': n_periods_2y,
            'companies': self.companies,
            'true_unlevered_betas': self.true_betas,
            'leverage_factors': self.leverage_factors,
            'note': 'This is synthetic data. For production analysis, use real market data from Bloomberg, FactSet, or Yahoo Finance.'
        }

        with open(os.path.join(self.data_dir, 'metadata.json'), 'w') as f:
            json.dump(metadata, f, indent=2)

        print(f"\nSample data saved to {self.data_dir}/")
        print("\nFiles created:")
        print("  ✓ returns_5Y.csv / returns_2Y.csv")
        print("  ✓ prices_5Y.csv / prices_2Y.csv")
        print("  ✓ index_returns_5Y.csv / index_returns_2Y.csv")
        print("  ✓ index_prices_5Y.csv / index_prices_2Y.csv")
        print("  ✓ metadata.json")

        print("\n" + "="*60)
        print("Sample Data Generation Complete!")
        print("="*60)

        return {
            'returns_5y': returns_5y,
            'returns_2y': returns_2y,
            'market_5y': market_5y,
            'market_2y': market_2y
        }


if __name__ == '__main__':
    generator = SampleDataGenerator(data_dir='../data')
    data = generator.generate_all_data()
