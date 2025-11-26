"""
Data Collection Module
Collects commodity pricing data from FRED, Yahoo Finance, and CFTC
"""

import pandas as pd
import numpy as np
from fredapi import Fred
import yfinance as yf
import requests
from datetime import datetime, timedelta
import logging
from typing import Dict, List, Optional
import time

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FREDCollector:
    """Collects data from Federal Reserve Economic Data (FRED)"""

    def __init__(self, api_key: str):
        """
        Initialize FRED collector

        Parameters:
        -----------
        api_key : str
            FRED API key (get free at https://fred.stlouisfed.org/docs/api/api_key.html)
        """
        self.fred = Fred(api_key=api_key)
        logger.info("FRED collector initialized")

    def get_series(
        self,
        series_id: str,
        start_date: str,
        end_date: str,
        name: Optional[str] = None
    ) -> pd.Series:
        """
        Download a single series from FRED

        Parameters:
        -----------
        series_id : str
            FRED series identifier
        start_date : str
            Start date in YYYY-MM-DD format
        end_date : str
            End date in YYYY-MM-DD format
        name : str, optional
            Name for the series (defaults to series_id)

        Returns:
        --------
        pd.Series
            Time series data
        """
        try:
            logger.info(f"Downloading FRED series: {series_id}")
            series = self.fred.get_series(
                series_id,
                observation_start=start_date,
                observation_end=end_date
            )
            series.name = name or series_id
            logger.info(f"Successfully downloaded {len(series)} observations for {series_id}")
            return series
        except Exception as e:
            logger.error(f"Error downloading {series_id}: {str(e)}")
            raise

    def get_multiple_series(
        self,
        series_dict: Dict[str, str],
        start_date: str,
        end_date: str
    ) -> pd.DataFrame:
        """
        Download multiple series from FRED

        Parameters:
        -----------
        series_dict : dict
            Dictionary mapping column names to FRED series IDs
        start_date : str
            Start date in YYYY-MM-DD format
        end_date : str
            End date in YYYY-MM-DD format

        Returns:
        --------
        pd.DataFrame
            DataFrame with all requested series
        """
        data = {}
        for name, series_id in series_dict.items():
            try:
                data[name] = self.get_series(series_id, start_date, end_date, name)
                time.sleep(0.1)  # Be polite to the API
            except Exception as e:
                logger.warning(f"Skipping {name}: {str(e)}")
                continue

        df = pd.DataFrame(data)
        logger.info(f"Downloaded {len(df.columns)} series with {len(df)} observations")
        return df


class YahooFinanceCollector:
    """Collects futures and financial data from Yahoo Finance"""

    def __init__(self):
        logger.info("Yahoo Finance collector initialized")

    def get_futures_data(
        self,
        ticker: str,
        start_date: str,
        end_date: str,
        interval: str = "1d"
    ) -> pd.DataFrame:
        """
        Download futures data from Yahoo Finance

        Parameters:
        -----------
        ticker : str
            Yahoo Finance ticker symbol (e.g., 'CC=F' for cocoa futures)
        start_date : str
            Start date in YYYY-MM-DD format
        end_date : str
            End date in YYYY-MM-DD format
        interval : str
            Data interval: '1d', '1wk', '1mo'

        Returns:
        --------
        pd.DataFrame
            OHLCV data with returns and log returns
        """
        try:
            logger.info(f"Downloading Yahoo Finance data for {ticker}")
            data = yf.download(
                ticker,
                start=start_date,
                end=end_date,
                interval=interval,
                progress=False
            )

            if data.empty:
                raise ValueError(f"No data returned for {ticker}")

            # Calculate returns
            data['Returns'] = data['Close'].pct_change()
            data['Log_Returns'] = np.log(data['Close'] / data['Close'].shift(1))

            # Calculate realized volatility (rolling 21-day std of returns)
            data['Realized_Vol'] = data['Returns'].rolling(window=21).std() * np.sqrt(252)

            logger.info(f"Successfully downloaded {len(data)} observations for {ticker}")
            return data

        except Exception as e:
            logger.error(f"Error downloading {ticker}: {str(e)}")
            raise

    def get_monthly_aggregated(
        self,
        ticker: str,
        start_date: str,
        end_date: str
    ) -> pd.Series:
        """
        Get monthly average prices from daily data

        Parameters:
        -----------
        ticker : str
            Yahoo Finance ticker symbol
        start_date : str
            Start date
        end_date : str
            End date

        Returns:
        --------
        pd.Series
            Monthly averaged closing prices
        """
        daily_data = self.get_futures_data(ticker, start_date, end_date)
        monthly = daily_data['Close'].resample('M').mean()
        logger.info(f"Aggregated to {len(monthly)} monthly observations")
        return monthly


class CFTCCollector:
    """Collects Commitments of Traders (COT) data from CFTC"""

    def __init__(self):
        self.base_url = "https://www.cftc.gov/files/dea/history/"
        logger.info("CFTC collector initialized")

    def download_cot_report(
        self,
        year: int,
        report_type: str = "deacot"
    ) -> pd.DataFrame:
        """
        Download annual COT report file

        Parameters:
        -----------
        year : int
            Year of the report
        report_type : str
            Type of report ('deacot' for legacy futures)

        Returns:
        --------
        pd.DataFrame
            Raw COT data for the year
        """
        url = f"{self.base_url}{report_type}{year}.txt"

        try:
            logger.info(f"Downloading CFTC COT report for {year}")
            df = pd.read_csv(url, low_memory=False)
            logger.info(f"Downloaded {len(df)} records for {year}")
            return df
        except Exception as e:
            logger.error(f"Error downloading COT data for {year}: {str(e)}")
            raise

    def get_cocoa_cot_data(
        self,
        start_year: int,
        end_year: int,
        cocoa_code: str = "073732"
    ) -> pd.DataFrame:
        """
        Extract cocoa-specific COT data

        Parameters:
        -----------
        start_year : int
            Starting year
        end_year : int
            Ending year
        cocoa_code : str
            CFTC commodity code for cocoa

        Returns:
        --------
        pd.DataFrame
            Processed cocoa COT data with key position metrics
        """
        all_data = []

        for year in range(start_year, end_year + 1):
            try:
                df = self.download_cot_report(year)

                # Filter for cocoa
                cocoa_df = df[df['CFTC_Contract_Market_Code'] == cocoa_code].copy()

                if not cocoa_df.empty:
                    all_data.append(cocoa_df)
                    time.sleep(0.5)  # Be polite to the server

            except Exception as e:
                logger.warning(f"Could not download data for {year}: {str(e)}")
                continue

        if not all_data:
            raise ValueError("No COT data retrieved")

        combined = pd.concat(all_data, ignore_index=True)

        # Convert date column
        combined['Report_Date_as_YYYY-MM-DD'] = pd.to_datetime(
            combined['Report_Date_as_YYYY-MM-DD']
        )
        combined = combined.set_index('Report_Date_as_YYYY-MM-DD')
        combined = combined.sort_index()

        # Extract key columns
        key_columns = [
            'Open_Interest_All',
            'NonComm_Positions_Long_All',
            'NonComm_Positions_Short_All',
            'Comm_Positions_Long_All',
            'Comm_Positions_Short_All',
            'NonRept_Positions_Long_All',
            'NonRept_Positions_Short_All'
        ]

        result = combined[key_columns].copy()

        # Calculate net positions
        result['NonComm_Net'] = (
            result['NonComm_Positions_Long_All'] -
            result['NonComm_Positions_Short_All']
        )
        result['Comm_Net'] = (
            result['Comm_Positions_Long_All'] -
            result['Comm_Positions_Short_All']
        )

        # Calculate speculative ratio
        result['Spec_Ratio'] = (
            result['NonComm_Positions_Long_All'] /
            result['Open_Interest_All']
        )

        logger.info(f"Extracted {len(result)} weekly COT observations for cocoa")
        return result


class WorldBankCollector:
    """Collects commodity price data from World Bank Pink Sheet"""

    def __init__(self):
        self.url = "https://thedocs.worldbank.org/en/doc/18675f1d1639c7a34d463f59263ba0a2-0050012025/related/CMO-Historical-Data-Monthly.xlsx"
        logger.info("World Bank collector initialized")

    def get_commodity_prices(
        self,
        commodity: str = "COCOA",
        start_date: Optional[str] = None,
        end_date: Optional[str] = None
    ) -> pd.Series:
        """
        Download commodity price from World Bank Pink Sheet

        Parameters:
        -----------
        commodity : str
            Commodity name (e.g., 'COCOA')
        start_date : str, optional
            Start date filter
        end_date : str, optional
            End date filter

        Returns:
        --------
        pd.Series
            Monthly commodity prices
        """
        try:
            logger.info(f"Downloading World Bank data for {commodity}")

            # Download the Excel file
            df = pd.read_excel(self.url, sheet_name='Monthly Prices', skiprows=6)

            # Find the commodity column
            commodity_cols = [col for col in df.columns if commodity in str(col).upper()]

            if not commodity_cols:
                raise ValueError(f"Commodity {commodity} not found in data")

            # Extract date and price columns
            dates = pd.to_datetime(df.iloc[:, 0])
            prices = df[commodity_cols[0]]

            series = pd.Series(prices.values, index=dates, name=commodity)
            series = series.dropna()

            # Apply date filters if provided
            if start_date:
                series = series[series.index >= start_date]
            if end_date:
                series = series[series.index <= end_date]

            logger.info(f"Downloaded {len(series)} monthly observations for {commodity}")
            return series

        except Exception as e:
            logger.error(f"Error downloading World Bank data: {str(e)}")
            raise


def collect_all_data(config: Dict) -> Dict[str, pd.DataFrame]:
    """
    Main function to collect all data sources

    Parameters:
    -----------
    config : dict
        Configuration dictionary with API keys and parameters

    Returns:
    --------
    dict
        Dictionary containing all collected datasets
    """
    data = {}

    # 1. Collect FRED data
    fred = FREDCollector(config['data']['fred_api_key'])
    data['fred'] = fred.get_multiple_series(
        config['data']['fred_series'],
        config['data']['start_date'],
        config['data']['end_date']
    )

    # 2. Collect Yahoo Finance futures data
    yahoo = YahooFinanceCollector()
    ticker = config['data']['yahoo_tickers']['cocoa_futures']
    data['cocoa_futures_daily'] = yahoo.get_futures_data(
        ticker,
        config['data']['start_date'],
        config['data']['end_date']
    )
    data['cocoa_futures_monthly'] = yahoo.get_monthly_aggregated(
        ticker,
        config['data']['start_date'],
        config['data']['end_date']
    )

    # 3. Collect CFTC COT data
    start_year = int(config['data']['start_date'][:4])
    end_year = int(config['data']['end_date'][:4])

    try:
        cftc = CFTCCollector()
        data['cot'] = cftc.get_cocoa_cot_data(
            start_year,
            end_year,
            config['data']['cftc']['cocoa_code']
        )
    except Exception as e:
        logger.warning(f"Could not collect CFTC data: {str(e)}")
        data['cot'] = pd.DataFrame()

    # 4. Collect World Bank data (as backup/validation)
    try:
        wb = WorldBankCollector()
        data['world_bank_cocoa'] = wb.get_commodity_prices(
            'COCOA',
            config['data']['start_date'],
            config['data']['end_date']
        )
    except Exception as e:
        logger.warning(f"Could not collect World Bank data: {str(e)}")
        data['world_bank_cocoa'] = pd.Series()

    logger.info("Data collection complete")
    return data
