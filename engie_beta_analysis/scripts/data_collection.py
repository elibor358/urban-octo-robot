"""
ENGIE Unlevered Beta Analysis - Data Collection Module

This module handles downloading market data (stock prices and index data)
for the peer group analysis.

Author: Claude Code
Date: 2025-11-14
"""

try:
    import yfinance as yf
    YFINANCE_AVAILABLE = True
except ImportError:
    YFINANCE_AVAILABLE = False
    print("Warning: yfinance not available. Use create_sample_data.py or manual data import.")

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
import os


class MarketDataCollector:
    """Collects market data for beta calculation."""

    # Peer company definitions with Yahoo Finance tickers
    PEERS = {
        'ENGIE': {
            'ticker': 'ENGI.PA',
            'name': 'ENGIE SA',
            'country': 'France'
        },
        'ENEL': {
            'ticker': 'ENEL.MI',
            'name': 'Enel SpA',
            'country': 'Italy'
        },
        'IBERDROLA': {
            'ticker': 'IBE.MC',
            'name': 'Iberdrola SA',
            'country': 'Spain'
        },
        'RWE': {
            'ticker': 'RWE.DE',
            'name': 'RWE AG',
            'country': 'Germany'
        },
        'EDP': {
            'ticker': 'EDP.LS',
            'name': 'EDP - Energias de Portugal SA',
            'country': 'Portugal'
        },
        'SSE': {
            'ticker': 'SSE.L',
            'name': 'SSE plc',
            'country': 'United Kingdom'
        },
        'NATURGY': {
            'ticker': 'NTGY.MC',
            'name': 'Naturgy Energy Group SA',
            'country': 'Spain'
        },
        'FORTUM': {
            'ticker': 'FORTUM.HE',
            'name': 'Fortum Oyj',
            'country': 'Finland'
        },
        'VERBUND': {
            'ticker': 'VER.VI',
            'name': 'Verbund AG',
            'country': 'Austria'
        },
        'CENTRICA': {
            'ticker': 'CNA.L',
            'name': 'Centrica plc',
            'country': 'United Kingdom'
        },
        'ORSTED': {
            'ticker': 'ORSTED.CO',
            'name': 'Ørsted A/S',
            'country': 'Denmark'
        }
    }

    # Market index - STOXX Europe 600
    INDEX_TICKER = '^STOXX'  # Alternative: 'SXXP.DE' or '^STOXX600E'

    def __init__(self, data_dir='../data'):
        """Initialize the data collector.

        Args:
            data_dir: Directory to save downloaded data
        """
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)

    def download_price_data(self, ticker, start_date, end_date, interval='1wk'):
        """Download price data for a single ticker.

        Args:
            ticker: Yahoo Finance ticker symbol
            start_date: Start date (datetime or string)
            end_date: End date (datetime or string)
            interval: Data frequency ('1d', '1wk', '1mo')

        Returns:
            DataFrame with adjusted close prices
        """
        if not YFINANCE_AVAILABLE:
            print("Error: yfinance not installed. Cannot download data.")
            print("Use: python scripts/create_sample_data.py to generate sample data")
            return None

        try:
            print(f"Downloading {ticker}...")
            data = yf.download(ticker, start=start_date, end=end_date,
                             interval=interval, progress=False)

            if data.empty:
                print(f"Warning: No data found for {ticker}")
                return None

            # Use adjusted close prices for total return calculation
            if 'Adj Close' in data.columns:
                prices = data['Adj Close']
            else:
                prices = data['Close']

            return prices

        except Exception as e:
            print(f"Error downloading {ticker}: {e}")
            return None

    def calculate_returns(self, prices):
        """Calculate weekly returns from price series.

        Args:
            prices: Series of prices

        Returns:
            Series of returns (percentage change)
        """
        if prices is None or len(prices) < 2:
            return None
        return prices.pct_change().dropna()

    def collect_all_data(self, lookback_years_5y=5, lookback_years_2y=2):
        """Collect all market data for the analysis.

        Args:
            lookback_years_5y: Years of history for 5Y analysis
            lookback_years_2y: Years of history for 2Y analysis

        Returns:
            Dictionary with DataFrames for prices and returns
        """
        end_date = datetime.now()
        start_date_5y = end_date - timedelta(days=lookback_years_5y*365)
        start_date_2y = end_date - timedelta(days=lookback_years_2y*365)

        results = {
            '5Y': {'prices': {}, 'returns': {}},
            '2Y': {'prices': {}, 'returns': {}}
        }

        # Download index data first
        print("\n" + "="*60)
        print("Downloading STOXX Europe 600 Index Data")
        print("="*60)

        # Try multiple ticker symbols for STOXX 600
        index_tickers = ['^STOXX', 'SXXP.DE', '^STOXX600E', 'STOXX.INDX']
        index_prices_5y = None
        index_prices_2y = None

        for idx_ticker in index_tickers:
            try:
                index_prices_5y = self.download_price_data(
                    idx_ticker, start_date_5y, end_date, '1wk'
                )
                if index_prices_5y is not None and len(index_prices_5y) > 50:
                    print(f"Successfully downloaded index data using {idx_ticker}")
                    break
            except:
                continue

        if index_prices_5y is None or len(index_prices_5y) < 50:
            print("Warning: Could not download STOXX 600. Trying MSCI Europe as backup...")
            # Backup: Use MSCI Europe or S&P Europe 350
            backup_tickers = ['IMEU.L', '^SP350EUR', 'MSEUP.INDX']
            for backup in backup_tickers:
                try:
                    index_prices_5y = self.download_price_data(
                        backup, start_date_5y, end_date, '1wk'
                    )
                    if index_prices_5y is not None and len(index_prices_5y) > 50:
                        print(f"Using {backup} as market index")
                        break
                except:
                    continue

        index_prices_2y = index_prices_5y[index_prices_5y.index >= start_date_2y] if index_prices_5y is not None else None

        results['5Y']['index_prices'] = index_prices_5y
        results['5Y']['index_returns'] = self.calculate_returns(index_prices_5y)
        results['2Y']['index_prices'] = index_prices_2y
        results['2Y']['index_returns'] = self.calculate_returns(index_prices_2y)

        # Download peer data
        print("\n" + "="*60)
        print("Downloading Peer Company Data")
        print("="*60)

        for company_code, company_info in self.PEERS.items():
            ticker = company_info['ticker']
            name = company_info['name']

            print(f"\n{company_code} ({name})")

            # 5Y data
            prices_5y = self.download_price_data(ticker, start_date_5y, end_date, '1wk')
            if prices_5y is not None:
                results['5Y']['prices'][company_code] = prices_5y
                results['5Y']['returns'][company_code] = self.calculate_returns(prices_5y)

            # 2Y data
            prices_2y = self.download_price_data(ticker, start_date_2y, end_date, '1wk')
            if prices_2y is not None:
                results['2Y']['prices'][company_code] = prices_2y
                results['2Y']['returns'][company_code] = self.calculate_returns(prices_2y)

        # Save metadata
        metadata = {
            'download_date': datetime.now().isoformat(),
            'start_date_5y': start_date_5y.isoformat(),
            'start_date_2y': start_date_2y.isoformat(),
            'end_date': end_date.isoformat(),
            'interval': 'weekly',
            'index_used': 'STOXX Europe 600 (or backup)',
            'peers': self.PEERS
        }

        with open(os.path.join(self.data_dir, 'metadata.json'), 'w') as f:
            json.dump(metadata, f, indent=2, default=str)

        # Save data to CSV
        self._save_data_to_csv(results, '5Y')
        self._save_data_to_csv(results, '2Y')

        return results

    def _save_data_to_csv(self, results, period):
        """Save collected data to CSV files.

        Args:
            results: Dictionary with collected data
            period: '5Y' or '2Y'
        """
        # Save prices
        if results[period]['prices']:
            prices_df = pd.DataFrame(results[period]['prices'])
            prices_df.to_csv(os.path.join(self.data_dir, f'prices_{period}.csv'))

        # Save returns
        if results[period]['returns']:
            returns_df = pd.DataFrame(results[period]['returns'])
            returns_df.to_csv(os.path.join(self.data_dir, f'returns_{period}.csv'))

        # Save index
        if results[period].get('index_prices') is not None:
            results[period]['index_prices'].to_csv(
                os.path.join(self.data_dir, f'index_prices_{period}.csv')
            )
        if results[period].get('index_returns') is not None:
            results[period]['index_returns'].to_csv(
                os.path.join(self.data_dir, f'index_returns_{period}.csv')
            )

        print(f"\n{period} data saved to {self.data_dir}/")


if __name__ == '__main__':
    # Run data collection
    collector = MarketDataCollector(data_dir='../data')
    data = collector.collect_all_data()

    print("\n" + "="*60)
    print("Data Collection Complete!")
    print("="*60)

    # Print summary
    for period in ['5Y', '2Y']:
        print(f"\n{period} Period:")
        print(f"  Companies with data: {len(data[period]['returns'])}")
        if data[period].get('index_returns') is not None:
            print(f"  Index observations: {len(data[period]['index_returns'])}")
