"""
Descriptive Statistics Module
Generates summary statistics and stylized facts
"""

import pandas as pd
import numpy as np
from scipy import stats
from typing import Dict, List, Optional
import logging

logger = logging.getLogger(__name__)


class DescriptiveAnalyzer:
    """Generates descriptive statistics and stylized facts"""

    def __init__(self, df: pd.DataFrame):
        """
        Initialize with dataset

        Parameters:
        -----------
        df : pd.DataFrame
            Analysis dataset
        """
        self.df = df
        logger.info("Descriptive analyzer initialized")

    def summary_statistics(
        self,
        columns: Optional[List[str]] = None,
        percentiles: List[float] = [0.25, 0.5, 0.75]
    ) -> pd.DataFrame:
        """
        Generate comprehensive summary statistics

        Parameters:
        -----------
        columns : list, optional
            Specific columns to analyze (default: all numeric)
        percentiles : list
            Percentiles to compute

        Returns:
        --------
        pd.DataFrame
            Summary statistics table
        """
        if columns is None:
            columns = self.df.select_dtypes(include=[np.number]).columns.tolist()

        stats_dict = {}

        for col in columns:
            if col in self.df.columns:
                series = self.df[col].dropna()

                stats_dict[col] = {
                    'Count': len(series),
                    'Mean': series.mean(),
                    'Std Dev': series.std(),
                    'Min': series.min(),
                    'Max': series.max(),
                    'Median': series.median(),
                    'Skewness': stats.skew(series),
                    'Kurtosis': stats.kurtosis(series),
                    'CV': series.std() / series.mean() if series.mean() != 0 else np.nan,
                    'Q1': series.quantile(0.25),
                    'Q3': series.quantile(0.75)
                }

                # Jarque-Bera test for normality
                jb_stat, jb_pvalue = stats.jarque_bera(series)
                stats_dict[col]['JB Statistic'] = jb_stat
                stats_dict[col]['JB p-value'] = jb_pvalue

        summary_df = pd.DataFrame(stats_dict).T
        logger.info(f"Generated summary statistics for {len(columns)} variables")

        return summary_df

    def correlation_matrix(
        self,
        columns: Optional[List[str]] = None,
        method: str = 'pearson'
    ) -> pd.DataFrame:
        """
        Calculate correlation matrix

        Parameters:
        -----------
        columns : list, optional
            Columns to include
        method : str
            Correlation method: 'pearson', 'spearman', 'kendall'

        Returns:
        --------
        pd.DataFrame
            Correlation matrix
        """
        if columns is None:
            columns = self.df.select_dtypes(include=[np.number]).columns.tolist()

        corr_matrix = self.df[columns].corr(method=method)
        logger.info(f"Calculated {method} correlation matrix")

        return corr_matrix

    def autocorrelation_stats(
        self,
        column: str,
        lags: int = 12
    ) -> Dict:
        """
        Calculate autocorrelation statistics

        Parameters:
        -----------
        column : str
            Column name
        lags : int
            Number of lags

        Returns:
        --------
        dict
            Dictionary with ACF and PACF values
        """
        from statsmodels.tsa.stattools import acf, pacf

        series = self.df[column].dropna()

        acf_values = acf(series, nlags=lags, fft=False)
        pacf_values = pacf(series, nlags=lags, method='ols')

        result = {
            'acf': acf_values,
            'pacf': pacf_values,
            'lags': list(range(lags + 1))
        }

        logger.info(f"Calculated autocorrelation for {column} with {lags} lags")
        return result

    def volatility_clustering_stats(
        self,
        returns_column: str,
        window: int = 21
    ) -> Dict:
        """
        Test for volatility clustering (ARCH effects)

        Parameters:
        -----------
        returns_column : str
            Column containing returns
        window : int
            Rolling window for volatility estimation

        Returns:
        --------
        dict
            Dictionary with volatility statistics
        """
        from statsmodels.stats.diagnostic import het_arch

        returns = self.df[returns_column].dropna()

        # Calculate rolling volatility
        rolling_vol = returns.rolling(window=window).std()

        # ARCH test (Engle's test)
        arch_test = het_arch(returns, nlags=12)

        result = {
            'rolling_volatility': rolling_vol,
            'mean_volatility': rolling_vol.mean(),
            'volatility_std': rolling_vol.std(),
            'arch_lm_stat': arch_test[0],
            'arch_lm_pvalue': arch_test[1],
            'arch_f_stat': arch_test[2],
            'arch_f_pvalue': arch_test[3]
        }

        logger.info(f"Calculated volatility clustering statistics for {returns_column}")
        return result

    def structural_break_detection(
        self,
        column: str,
        break_date: Optional[str] = None
    ) -> Dict:
        """
        Test for structural breaks using Chow test

        Parameters:
        -----------
        column : str
            Column to test
        break_date : str, optional
            Known break date; if None, use sup-Wald test

        Returns:
        --------
        dict
            Test results
        """
        from statsmodels.formula.api import ols
        from statsmodels.stats.diagnostic import breaks_cusumolsresid

        series = self.df[[column]].dropna()
        series['trend'] = range(len(series))

        if break_date:
            # Known break point (Chow test)
            break_date = pd.to_datetime(break_date)
            pre = series[series.index < break_date]
            post = series[series.index >= break_date]

            # Fit models
            model_full = ols(f'{column} ~ trend', data=series).fit()
            model_pre = ols(f'{column} ~ trend', data=pre).fit()
            model_post = ols(f'{column} ~ trend', data=post).fit()

            # Chow statistic
            rss_full = model_full.ssr
            rss_pre = model_pre.ssr
            rss_post = model_post.ssr
            rss_restricted = rss_pre + rss_post

            k = 2  # number of parameters
            n1 = len(pre)
            n2 = len(post)

            chow_stat = ((rss_full - rss_restricted) / k) / (rss_restricted / (n1 + n2 - 2 * k))
            chow_pvalue = 1 - stats.f.cdf(chow_stat, k, n1 + n2 - 2 * k)

            result = {
                'test_type': 'Chow',
                'break_date': break_date,
                'statistic': chow_stat,
                'p_value': chow_pvalue,
                'significant': chow_pvalue < 0.05
            }

        else:
            # Unknown break point (CUSUM test)
            model = ols(f'{column} ~ trend', data=series).fit()
            cusum_stat, cusum_pvalue = breaks_cusumolsresid(model.resid)

            result = {
                'test_type': 'CUSUM',
                'statistic': cusum_stat,
                'p_value': cusum_pvalue,
                'significant': cusum_pvalue < 0.05
            }

        logger.info(f"Structural break test for {column}: {result}")
        return result

    def distributional_analysis(
        self,
        column: str
    ) -> Dict:
        """
        Detailed distributional analysis

        Parameters:
        -----------
        column : str
            Column to analyze

        Returns:
        --------
        dict
            Comprehensive distribution statistics
        """
        series = self.df[column].dropna()

        # Basic moments
        result = {
            'mean': series.mean(),
            'variance': series.var(),
            'std': series.std(),
            'skewness': stats.skew(series),
            'excess_kurtosis': stats.kurtosis(series),
            'min': series.min(),
            'max': series.max(),
            'range': series.max() - series.min()
        }

        # Normality tests
        jb_stat, jb_pvalue = stats.jarque_bera(series)
        ks_stat, ks_pvalue = stats.kstest(series, 'norm', args=(series.mean(), series.std()))
        sw_stat, sw_pvalue = stats.shapiro(series) if len(series) <= 5000 else (np.nan, np.nan)

        result.update({
            'jarque_bera_stat': jb_stat,
            'jarque_bera_pvalue': jb_pvalue,
            'ks_stat': ks_stat,
            'ks_pvalue': ks_pvalue,
            'shapiro_wilk_stat': sw_stat,
            'shapiro_wilk_pvalue': sw_pvalue,
            'is_normal': jb_pvalue > 0.05
        })

        # Percentiles
        percentiles = [1, 5, 10, 25, 50, 75, 90, 95, 99]
        for p in percentiles:
            result[f'p{p}'] = series.quantile(p / 100)

        logger.info(f"Distributional analysis completed for {column}")
        return result

    def comovement_analysis(
        self,
        col1: str,
        col2: str
    ) -> Dict:
        """
        Analyze comovement between two series

        Parameters:
        -----------
        col1, col2 : str
            Column names

        Returns:
        --------
        dict
            Comovement statistics
        """
        df_clean = self.df[[col1, col2]].dropna()

        # Correlation
        pearson_corr, pearson_pvalue = stats.pearsonr(df_clean[col1], df_clean[col2])
        spearman_corr, spearman_pvalue = stats.spearmanr(df_clean[col1], df_clean[col2])

        # Lead-lag correlations
        lead_lags = {}
        for lag in range(-6, 7):
            if lag < 0:
                corr = df_clean[col1].corr(df_clean[col2].shift(-lag))
            elif lag > 0:
                corr = df_clean[col1].shift(lag).corr(df_clean[col2])
            else:
                corr = df_clean[col1].corr(df_clean[col2])
            lead_lags[lag] = corr

        result = {
            'pearson_correlation': pearson_corr,
            'pearson_pvalue': pearson_pvalue,
            'spearman_correlation': spearman_corr,
            'spearman_pvalue': spearman_pvalue,
            'lead_lag_correlations': lead_lags,
            'max_correlation': max(lead_lags.values()),
            'optimal_lag': max(lead_lags, key=lead_lags.get)
        }

        logger.info(f"Comovement analysis between {col1} and {col2}")
        return result

    def generate_stylized_facts(
        self,
        price_columns: List[str],
        return_columns: List[str]
    ) -> Dict:
        """
        Generate stylized facts for commodity markets

        Parameters:
        -----------
        price_columns : list
            Price series columns
        return_columns : list
            Return series columns

        Returns:
        --------
        dict
            Dictionary of stylized facts
        """
        facts = {
            'price_statistics': {},
            'return_statistics': {},
            'volatility_clustering': {},
            'distributional_properties': {}
        }

        # Price level statistics
        for col in price_columns:
            if col in self.df.columns:
                facts['price_statistics'][col] = {
                    'mean': self.df[col].mean(),
                    'cv': self.df[col].std() / self.df[col].mean(),
                    'trend': stats.linregress(range(len(self.df[col].dropna())),
                                             self.df[col].dropna())[0]
                }

        # Return statistics
        for col in return_columns:
            if col in self.df.columns:
                returns = self.df[col].dropna()

                facts['return_statistics'][col] = {
                    'mean': returns.mean(),
                    'volatility': returns.std(),
                    'sharpe_ratio': returns.mean() / returns.std() if returns.std() != 0 else np.nan,
                    'skewness': stats.skew(returns),
                    'kurtosis': stats.kurtosis(returns)
                }

                # Test for volatility clustering
                facts['volatility_clustering'][col] = self.volatility_clustering_stats(col)

                # Distributional properties
                facts['distributional_properties'][col] = self.distributional_analysis(col)

        logger.info("Generated stylized facts for commodity markets")
        return facts


def generate_table_4_1(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate Table 4.1: Variable definitions, sources, and sample periods

    Parameters:
    -----------
    df : pd.DataFrame
        Master dataset

    Returns:
    --------
    pd.DataFrame
        Formatted table for thesis
    """
    variable_info = {
        'Variable': [],
        'Description': [],
        'Source': [],
        'Frequency': [],
        'Sample Start': [],
        'Sample End': [],
        'Observations': []
    }

    # Define variables
    var_definitions = {
        'cocoa_spot': ('Global Cocoa Price ($/MT)', 'FRED (IMF)', 'Monthly'),
        'cocoa_futures': ('ICE Cocoa Futures ($/MT)', 'Yahoo Finance', 'Daily/Monthly'),
        'us_candy_cpi': ('US CPI: Candy & Chewing Gum', 'BLS via FRED', 'Monthly'),
        'us_chocolate_ppi': ('US PPI: Chocolate Manufacturing', 'BLS via FRED', 'Monthly'),
        'eu_chocolate_hicp': ('Euro Area HICP: Chocolate & Confectionery', 'Eurostat via FRED', 'Monthly'),
        'usd_eur': ('USD/EUR Exchange Rate', 'FRED', 'Daily'),
        'brent_oil': ('Brent Crude Oil Price ($/barrel)', 'FRED', 'Daily'),
        'NonComm_Net': ('CFTC Non-Commercial Net Positions', 'CFTC COT', 'Weekly'),
        'Spec_Ratio': ('Speculative Position Ratio', 'CFTC COT', 'Weekly')
    }

    for var, (desc, source, freq) in var_definitions.items():
        if var in df.columns:
            series = df[var].dropna()
            if len(series) > 0:
                variable_info['Variable'].append(var)
                variable_info['Description'].append(desc)
                variable_info['Source'].append(source)
                variable_info['Frequency'].append(freq)
                variable_info['Sample Start'].append(series.index.min().strftime('%Y-%m'))
                variable_info['Sample End'].append(series.index.max().strftime('%Y-%m'))
                variable_info['Observations'].append(len(series))

    table_df = pd.DataFrame(variable_info)
    return table_df


def generate_table_4_2(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """
    Generate Table 4.2: Descriptive statistics

    Parameters:
    -----------
    df : pd.DataFrame
        Dataset
    columns : list
        Columns to include

    Returns:
    --------
    pd.DataFrame
        Formatted descriptive statistics table
    """
    analyzer = DescriptiveAnalyzer(df)
    summary = analyzer.summary_statistics(columns)

    # Format for thesis presentation
    formatted = summary[['Count', 'Mean', 'Std Dev', 'Min', 'Max',
                         'Skewness', 'Kurtosis']].copy()
    formatted = formatted.round(3)

    return formatted
