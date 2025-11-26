"""
Data Preprocessing and Cleaning Module
Handles data merging, cleaning, and transformation
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class DataPreprocessor:
    """Preprocesses and merges commodity pricing data"""

    def __init__(self, data_dict: Dict[str, pd.DataFrame]):
        """
        Initialize with collected data

        Parameters:
        -----------
        data_dict : dict
            Dictionary of DataFrames from data collection
        """
        self.raw_data = data_dict
        logger.info("Data preprocessor initialized")

    def align_frequencies(
        self,
        monthly_df: pd.DataFrame,
        weekly_series: Optional[pd.Series] = None,
        daily_df: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        """
        Align different frequency data to monthly

        Parameters:
        -----------
        monthly_df : pd.DataFrame
            Base monthly data
        weekly_series : pd.Series, optional
            Weekly data to aggregate
        daily_df : pd.DataFrame, optional
            Daily data to aggregate

        Returns:
        --------
        pd.DataFrame
            Aligned monthly dataset
        """
        result = monthly_df.copy()

        # Aggregate weekly data to monthly (end-of-month values)
        if weekly_series is not None and not weekly_series.empty:
            weekly_monthly = weekly_series.resample('M').last()
            result = result.join(weekly_monthly, how='left')

        # Aggregate daily data to monthly (average)
        if daily_df is not None and not daily_df.empty:
            daily_monthly = daily_df.resample('M').mean()
            result = result.join(daily_monthly, how='left')

        logger.info(f"Aligned data to monthly frequency: {len(result)} observations")
        return result

    def handle_missing_data(
        self,
        df: pd.DataFrame,
        method: str = 'forward_fill',
        max_gap: int = 3
    ) -> pd.DataFrame:
        """
        Handle missing values in the dataset

        Parameters:
        -----------
        df : pd.DataFrame
            DataFrame with potential missing values
        method : str
            Method for handling missing data:
            - 'forward_fill': forward fill
            - 'interpolate': linear interpolation
            - 'drop': drop rows with missing values
        max_gap : int
            Maximum number of consecutive NaNs to fill

        Returns:
        --------
        pd.DataFrame
            DataFrame with missing values handled
        """
        df_clean = df.copy()

        # Log missing data info
        missing_counts = df_clean.isnull().sum()
        if missing_counts.sum() > 0:
            logger.info(f"Missing values before cleaning:\n{missing_counts[missing_counts > 0]}")

        if method == 'forward_fill':
            # Forward fill with maximum gap limit
            df_clean = df_clean.fillna(method='ffill', limit=max_gap)
        elif method == 'interpolate':
            # Linear interpolation
            df_clean = df_clean.interpolate(method='linear', limit=max_gap)
        elif method == 'drop':
            # Drop rows with any missing values
            df_clean = df_clean.dropna()
        else:
            raise ValueError(f"Unknown method: {method}")

        # Log remaining missing data
        remaining_missing = df_clean.isnull().sum()
        if remaining_missing.sum() > 0:
            logger.warning(f"Remaining missing values:\n{remaining_missing[remaining_missing > 0]}")
        else:
            logger.info("All missing values handled successfully")

        return df_clean

    def create_returns(
        self,
        df: pd.DataFrame,
        price_columns: List[str],
        log_returns: bool = True
    ) -> pd.DataFrame:
        """
        Calculate returns for price series

        Parameters:
        -----------
        df : pd.DataFrame
            DataFrame with price columns
        price_columns : list
            List of column names containing prices
        log_returns : bool
            If True, calculate log returns; else simple returns

        Returns:
        --------
        pd.DataFrame
            DataFrame with added return columns
        """
        df_with_returns = df.copy()

        for col in price_columns:
            if col in df.columns:
                if log_returns:
                    df_with_returns[f'{col}_logret'] = np.log(
                        df[col] / df[col].shift(1)
                    )
                else:
                    df_with_returns[f'{col}_return'] = (
                        df[col].pct_change()
                    )

        logger.info(f"Calculated returns for {len(price_columns)} price series")
        return df_with_returns

    def create_lags(
        self,
        df: pd.DataFrame,
        columns: List[str],
        lags: int = 12
    ) -> pd.DataFrame:
        """
        Create lagged variables

        Parameters:
        -----------
        df : pd.DataFrame
            Input DataFrame
        columns : list
            Columns to create lags for
        lags : int
            Number of lags to create

        Returns:
        --------
        pd.DataFrame
            DataFrame with lagged columns
        """
        df_with_lags = df.copy()

        for col in columns:
            if col in df.columns:
                for lag in range(1, lags + 1):
                    df_with_lags[f'{col}_lag{lag}'] = df[col].shift(lag)

        logger.info(f"Created {lags} lags for {len(columns)} variables")
        return df_with_lags

    def create_price_spreads(
        self,
        df: pd.DataFrame,
        spot_col: str,
        futures_col: str
    ) -> pd.DataFrame:
        """
        Calculate basis and convenience yield proxies

        Parameters:
        -----------
        df : pd.DataFrame
            DataFrame with spot and futures prices
        spot_col : str
            Name of spot price column
        futures_col : str
            Name of futures price column

        Returns:
        --------
        pd.DataFrame
            DataFrame with spread measures
        """
        df_with_spreads = df.copy()

        # Basis (futures - spot)
        df_with_spreads['basis'] = df[futures_col] - df[spot_col]

        # Basis percentage
        df_with_spreads['basis_pct'] = (
            (df[futures_col] - df[spot_col]) / df[spot_col] * 100
        )

        # Log spread (proxy for convenience yield)
        df_with_spreads['log_spread'] = (
            np.log(df[futures_col]) - np.log(df[spot_col])
        )

        # Identify contango vs backwardation
        df_with_spreads['market_state'] = np.where(
            df_with_spreads['basis'] > 0,
            'contango',
            'backwardation'
        )

        logger.info("Created price spread measures")
        return df_with_spreads

    def normalize_series(
        self,
        df: pd.DataFrame,
        columns: List[str],
        method: str = 'zscore'
    ) -> pd.DataFrame:
        """
        Normalize/standardize series

        Parameters:
        -----------
        df : pd.DataFrame
            Input DataFrame
        columns : list
            Columns to normalize
        method : str
            Normalization method: 'zscore', 'minmax', or 'index'

        Returns:
        --------
        pd.DataFrame
            DataFrame with normalized columns
        """
        df_normalized = df.copy()

        for col in columns:
            if col in df.columns:
                if method == 'zscore':
                    # Z-score normalization
                    df_normalized[f'{col}_norm'] = (
                        (df[col] - df[col].mean()) / df[col].std()
                    )
                elif method == 'minmax':
                    # Min-max scaling to [0, 1]
                    df_normalized[f'{col}_norm'] = (
                        (df[col] - df[col].min()) /
                        (df[col].max() - df[col].min())
                    )
                elif method == 'index':
                    # Index to 100 at first observation
                    df_normalized[f'{col}_index'] = (
                        df[col] / df[col].iloc[0] * 100
                    )
                else:
                    raise ValueError(f"Unknown normalization method: {method}")

        logger.info(f"Normalized {len(columns)} series using {method}")
        return df_normalized

    def create_master_dataset(self) -> pd.DataFrame:
        """
        Create the master analysis dataset by merging all sources

        Returns:
        --------
        pd.DataFrame
            Complete merged dataset ready for analysis
        """
        logger.info("Creating master dataset...")

        # Start with FRED monthly data as base
        master = self.raw_data['fred'].copy()

        # Add monthly aggregated futures data
        if 'cocoa_futures_monthly' in self.raw_data:
            futures_monthly = self.raw_data['cocoa_futures_monthly'].to_frame('cocoa_futures')
            master = master.join(futures_monthly, how='left')

        # Add monthly aggregated COT data (end-of-month values)
        if 'cot' in self.raw_data and not self.raw_data['cot'].empty:
            cot_monthly = self.raw_data['cot'].resample('M').last()
            # Select key COT variables
            cot_cols = ['NonComm_Net', 'Spec_Ratio', 'Open_Interest_All']
            for col in cot_cols:
                if col in cot_monthly.columns:
                    master = master.join(cot_monthly[[col]], how='left')

        # Add World Bank data as alternative spot price
        if 'world_bank_cocoa' in self.raw_data and not self.raw_data['world_bank_cocoa'].empty:
            wb_series = self.raw_data['world_bank_cocoa'].to_frame('cocoa_wb')
            master = master.join(wb_series, how='left')

        # Handle missing data
        master = self.handle_missing_data(master, method='interpolate', max_gap=2)

        # Create returns for price series
        price_cols = ['cocoa_spot', 'cocoa_futures', 'us_candy_cpi',
                      'us_chocolate_ppi', 'eu_chocolate_hicp']
        price_cols_available = [col for col in price_cols if col in master.columns]
        master = self.create_returns(master, price_cols_available, log_returns=True)

        # Create price spreads if both spot and futures available
        if 'cocoa_spot' in master.columns and 'cocoa_futures' in master.columns:
            master = self.create_price_spreads(master, 'cocoa_spot', 'cocoa_futures')

        # Normalize key price series for visualization
        master = self.normalize_series(
            master,
            price_cols_available,
            method='index'
        )

        logger.info(f"Master dataset created: {len(master)} observations, {len(master.columns)} variables")
        logger.info(f"Date range: {master.index.min()} to {master.index.max()}")

        return master

    def create_subsamples(
        self,
        df: pd.DataFrame,
        break_date: str
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Split dataset into pre- and post-financialization periods

        Parameters:
        -----------
        df : pd.DataFrame
            Full dataset
        break_date : str
            Break date in YYYY-MM-DD format

        Returns:
        --------
        tuple
            (pre_period, post_period) DataFrames
        """
        break_date = pd.to_datetime(break_date)

        pre = df[df.index < break_date].copy()
        post = df[df.index >= break_date].copy()

        logger.info(f"Created subsamples:")
        logger.info(f"  Pre-period: {len(pre)} obs ({pre.index.min()} to {pre.index.max()})")
        logger.info(f"  Post-period: {len(post)} obs ({post.index.min()} to {post.index.max()})")

        return pre, post


def load_and_preprocess(data_dict: Dict, config: Dict) -> Dict[str, pd.DataFrame]:
    """
    Main preprocessing pipeline

    Parameters:
    -----------
    data_dict : dict
        Raw collected data
    config : dict
        Configuration dictionary

    Returns:
    --------
    dict
        Dictionary with processed datasets:
        - 'master': full monthly dataset
        - 'daily': daily futures data
        - 'pre': pre-financialization subsample
        - 'post': post-financialization subsample
    """
    preprocessor = DataPreprocessor(data_dict)

    # Create master monthly dataset
    master = preprocessor.create_master_dataset()

    # Create subsamples
    break_date = config['analysis']['financialization_break']
    pre, post = preprocessor.create_subsamples(master, break_date)

    # Keep daily data separate for volatility analysis
    daily = data_dict.get('cocoa_futures_daily', pd.DataFrame())

    processed = {
        'master': master,
        'daily': daily,
        'pre_financialization': pre,
        'post_financialization': post
    }

    return processed
