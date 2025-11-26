"""
Econometric Testing Module
Implements unit root tests, cointegration analysis, and Granger causality
"""

import pandas as pd
import numpy as np
from statsmodels.tsa.stattools import (
    adfuller, kpss, acf, pacf, grangercausalitytests
)
from statsmodels.tsa.vector_ar.vecm import coint_johansen
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class UnitRootTests:
    """Performs unit root and stationarity tests"""

    def __init__(self, series: pd.Series):
        """
        Parameters:
        -----------
        series : pd.Series
            Time series to test
        """
        self.series = series.dropna()
        self.name = series.name or "Series"
        logger.info(f"Unit root tester initialized for {self.name}")

    def adf_test(
        self,
        regression: str = 'c',
        maxlag: Optional[int] = None,
        autolag: str = 'AIC'
    ) -> Dict:
        """
        Augmented Dickey-Fuller test

        Parameters:
        -----------
        regression : str
            Deterministic terms: 'c' (constant), 'ct' (constant and trend), 'nc' (none)
        maxlag : int, optional
            Maximum number of lags
        autolag : str
            Lag selection method: 'AIC', 'BIC', 't-stat'

        Returns:
        --------
        dict
            Test results
        """
        result = adfuller(
            self.series,
            regression=regression,
            maxlag=maxlag,
            autolag=autolag
        )

        output = {
            'test_statistic': result[0],
            'p_value': result[1],
            'lags_used': result[2],
            'n_obs': result[3],
            'critical_values': result[4],
            'ic_best': result[5],
            'regression': regression,
            'stationary': result[1] < 0.05
        }

        logger.info(f"ADF test for {self.name}: statistic={result[0]:.4f}, "
                   f"p-value={result[1]:.4f}, stationary={output['stationary']}")

        return output

    def kpss_test(
        self,
        regression: str = 'c',
        nlags: str = 'auto'
    ) -> Dict:
        """
        Kwiatkowski-Phillips-Schmidt-Shin test

        Parameters:
        -----------
        regression : str
            'c' (level stationarity) or 'ct' (trend stationarity)
        nlags : str or int
            Number of lags for Newey-West

        Returns:
        --------
        dict
            Test results
        """
        result = kpss(self.series, regression=regression, nlags=nlags)

        output = {
            'test_statistic': result[0],
            'p_value': result[1],
            'lags_used': result[2],
            'critical_values': result[3],
            'regression': regression,
            'stationary': result[1] > 0.05  # KPSS null is stationarity
        }

        logger.info(f"KPSS test for {self.name}: statistic={result[0]:.4f}, "
                   f"p-value={result[1]:.4f}, stationary={output['stationary']}")

        return output

    def pp_test(self) -> Dict:
        """
        Phillips-Perron test (using ADF with different correction)

        Returns:
        --------
        dict
            Test results
        """
        # Use ADF with automatic lag selection
        result = adfuller(self.series, regression='c', autolag='AIC')

        output = {
            'test_statistic': result[0],
            'p_value': result[1],
            'critical_values': result[4],
            'stationary': result[1] < 0.05
        }

        logger.info(f"PP test for {self.name}: statistic={result[0]:.4f}, "
                   f"p-value={result[1]:.4f}")

        return output

    def run_all_tests(self) -> Dict:
        """
        Run comprehensive battery of unit root tests

        Returns:
        --------
        dict
            All test results
        """
        results = {
            'series_name': self.name,
            'n_obs': len(self.series),
            'adf_level': self.adf_test(regression='c'),
            'adf_trend': self.adf_test(regression='ct'),
            'kpss_level': self.kpss_test(regression='c'),
            'kpss_trend': self.kpss_test(regression='ct'),
            'pp': self.pp_test()
        }

        # Test first difference
        diff_series = self.series.diff().dropna()
        diff_tester = UnitRootTests(diff_series)
        results['adf_first_diff'] = diff_tester.adf_test(regression='c')

        # Conclusion
        adf_stat = results['adf_level']['stationary']
        kpss_stat = results['kpss_level']['stationary']

        if adf_stat and kpss_stat:
            results['conclusion'] = 'Stationary (I(0))'
        elif not adf_stat and not kpss_stat:
            results['conclusion'] = 'Unit root (I(1))'
        elif not adf_stat and results['adf_first_diff']['stationary']:
            results['conclusion'] = 'Integrated of order 1 (I(1))'
        else:
            results['conclusion'] = 'Inconclusive'

        logger.info(f"Unit root tests for {self.name}: {results['conclusion']}")
        return results


class CointegrationTests:
    """Performs cointegration analysis"""

    def __init__(self, df: pd.DataFrame):
        """
        Parameters:
        -----------
        df : pd.DataFrame
            DataFrame with multiple time series
        """
        self.df = df.dropna()
        logger.info(f"Cointegration tester initialized with {len(df.columns)} series")

    def johansen_test(
        self,
        det_order: int = 0,
        k_ar_diff: int = 1
    ) -> Dict:
        """
        Johansen cointegration test

        Parameters:
        -----------
        det_order : int
            Deterministic trend order:
            -1: no deterministic terms
            0: constant term
            1: linear trend
        k_ar_diff : int
            Number of lagged differences in the model

        Returns:
        --------
        dict
            Test results including cointegration rank
        """
        result = coint_johansen(self.df, det_order=det_order, k_ar_diff=k_ar_diff)

        # Extract trace statistics and critical values
        n_vars = len(self.df.columns)
        trace_stats = result.lr1
        trace_crit = result.cvt

        # Determine cointegration rank
        coint_rank = 0
        for i in range(n_vars):
            if trace_stats[i] > trace_crit[i, 1]:  # 5% critical value
                coint_rank = i + 1

        output = {
            'n_vars': n_vars,
            'det_order': det_order,
            'k_ar_diff': k_ar_diff,
            'trace_statistics': trace_stats,
            'trace_critical_values_90': trace_crit[:, 0],
            'trace_critical_values_95': trace_crit[:, 1],
            'trace_critical_values_99': trace_crit[:, 2],
            'max_eigenvalue_statistics': result.lr2,
            'max_eig_critical_values_95': result.cvm[:, 1],
            'cointegration_rank': coint_rank,
            'eigenvectors': result.evec,
            'eigenvalues': result.eig
        }

        logger.info(f"Johansen test: cointegration rank = {coint_rank}")
        return output

    def engle_granger_test(
        self,
        y: str,
        x: str,
        trend: str = 'c'
    ) -> Dict:
        """
        Engle-Granger two-step cointegration test

        Parameters:
        -----------
        y : str
            Dependent variable column name
        x : str
            Independent variable column name
        trend : str
            Trend specification for residual test

        Returns:
        --------
        dict
            Test results
        """
        from statsmodels.regression.linear_model import OLS

        # Step 1: Run cointegrating regression
        Y = self.df[y].values
        X = self.df[x].values
        X_with_const = np.column_stack([np.ones(len(X)), X])

        model = OLS(Y, X_with_const).fit()
        residuals = model.resid

        # Step 2: Test residuals for unit root
        resid_series = pd.Series(residuals, name='residuals')
        resid_test = UnitRootTests(resid_series)
        adf_result = resid_test.adf_test(regression=trend)

        output = {
            'dependent_var': y,
            'independent_var': x,
            'coef_const': model.params[0],
            'coef_x': model.params[1],
            'r_squared': model.rsquared,
            'residual_adf_stat': adf_result['test_statistic'],
            'residual_adf_pvalue': adf_result['p_value'],
            'cointegrated': adf_result['stationary']
        }

        logger.info(f"Engle-Granger test ({y} ~ {x}): "
                   f"cointegrated={output['cointegrated']}")

        return output

    def test_all_pairs(self) -> pd.DataFrame:
        """
        Test all pairwise cointegration relationships

        Returns:
        --------
        pd.DataFrame
            Matrix of cointegration test results
        """
        cols = self.df.columns
        n = len(cols)

        results_matrix = pd.DataFrame(
            index=cols,
            columns=cols,
            dtype=float
        )

        for i, col1 in enumerate(cols):
            for j, col2 in enumerate(cols):
                if i != j:
                    try:
                        result = self.engle_granger_test(col1, col2)
                        results_matrix.loc[col1, col2] = result['residual_adf_stat']
                    except Exception as e:
                        logger.warning(f"Could not test {col1} ~ {col2}: {str(e)}")
                        results_matrix.loc[col1, col2] = np.nan

        logger.info("Completed pairwise cointegration tests")
        return results_matrix


class GrangerCausalityTests:
    """Tests for Granger causality"""

    def __init__(self, df: pd.DataFrame):
        """
        Parameters:
        -----------
        df : pd.DataFrame
            DataFrame with time series
        """
        self.df = df
        logger.info("Granger causality tester initialized")

    def test_causality(
        self,
        cause: str,
        effect: str,
        maxlag: int = 12,
        test: str = 'ssr_ftest'
    ) -> Dict:
        """
        Test if 'cause' Granger-causes 'effect'

        Parameters:
        -----------
        cause : str
            Causing variable
        effect : str
            Effect variable
        maxlag : int
            Maximum lag to test
        test : str
            Test to use: 'ssr_ftest', 'ssr_chi2test', 'lrtest', 'params_ftest'

        Returns:
        --------
        dict
            Test results for all lags
        """
        test_data = self.df[[effect, cause]].dropna()

        try:
            gc_result = grangercausalitytests(
                test_data,
                maxlag=maxlag,
                verbose=False
            )

            # Extract results
            lags = []
            test_stats = []
            p_values = []

            for lag in range(1, maxlag + 1):
                lags.append(lag)
                test_stats.append(gc_result[lag][0][test][0])
                p_values.append(gc_result[lag][0][test][1])

            # Find optimal lag (minimum p-value)
            optimal_lag = np.argmin(p_values) + 1
            min_pvalue = min(p_values)

            output = {
                'cause': cause,
                'effect': effect,
                'max_lag': maxlag,
                'test_type': test,
                'lags': lags,
                'test_statistics': test_stats,
                'p_values': p_values,
                'optimal_lag': optimal_lag,
                'min_p_value': min_pvalue,
                'granger_causes': min_pvalue < 0.05
            }

            logger.info(f"Granger causality: {cause} -> {effect}, "
                       f"optimal lag={optimal_lag}, p={min_pvalue:.4f}")

            return output

        except Exception as e:
            logger.error(f"Granger causality test failed: {str(e)}")
            raise

    def test_all_directions(
        self,
        var1: str,
        var2: str,
        maxlag: int = 12
    ) -> Dict:
        """
        Test causality in both directions

        Parameters:
        -----------
        var1, var2 : str
            Variable names
        maxlag : int
            Maximum lag

        Returns:
        --------
        dict
            Bidirectional test results
        """
        forward = self.test_causality(var1, var2, maxlag)
        backward = self.test_causality(var2, var1, maxlag)

        result = {
            'forward': forward,
            'backward': backward,
            'bidirectional': (forward['granger_causes'] and
                            backward['granger_causes']),
            'unidirectional_forward': (forward['granger_causes'] and
                                      not backward['granger_causes']),
            'unidirectional_backward': (backward['granger_causes'] and
                                       not forward['granger_causes']),
            'no_causality': (not forward['granger_causes'] and
                           not backward['granger_causes'])
        }

        return result


def generate_table_5_1(df: pd.DataFrame, variables: List[str]) -> pd.DataFrame:
    """
    Generate Table 5.1: Unit root test results

    Parameters:
    -----------
    df : pd.DataFrame
        Dataset
    variables : list
        Variables to test

    Returns:
    --------
    pd.DataFrame
        Formatted table of unit root test results
    """
    results = []

    for var in variables:
        if var in df.columns:
            series = df[var].dropna()
            tester = UnitRootTests(series)
            test_results = tester.run_all_tests()

            results.append({
                'Variable': var,
                'ADF Statistic': test_results['adf_level']['test_statistic'],
                'ADF p-value': test_results['adf_level']['p_value'],
                'KPSS Statistic': test_results['kpss_level']['test_statistic'],
                'KPSS p-value': test_results['kpss_level']['p_value'],
                'First Diff ADF': test_results['adf_first_diff']['test_statistic'],
                'First Diff p-value': test_results['adf_first_diff']['p_value'],
                'Conclusion': test_results['conclusion']
            })

    table = pd.DataFrame(results)
    table = table.round(4)

    logger.info("Generated Table 5.1: Unit root test results")
    return table


def generate_table_5_2(df: pd.DataFrame, variables: List[str]) -> pd.DataFrame:
    """
    Generate Table 5.2: Johansen cointegration test results

    Parameters:
    -----------
    df : pd.DataFrame
        Dataset
    variables : list
        Variables to include

    Returns:
    --------
    pd.DataFrame
        Formatted cointegration test table
    """
    coint_data = df[variables].dropna()
    tester = CointegrationTests(coint_data)

    johansen_result = tester.johansen_test(det_order=0, k_ar_diff=1)

    # Format results
    n_vars = len(variables)
    rows = []

    for r in range(n_vars):
        rows.append({
            'H0: rank ≤': r,
            'Trace Statistic': johansen_result['trace_statistics'][r],
            '5% Critical Value': johansen_result['trace_critical_values_95'][r],
            'Max Eigenvalue': johansen_result['max_eigenvalue_statistics'][r],
            'Max Eig 5% CV': johansen_result['max_eig_critical_values_95'][r]
        })

    table = pd.DataFrame(rows)
    table = table.round(3)

    logger.info(f"Generated Table 5.2: Johansen cointegration results, "
               f"rank={johansen_result['cointegration_rank']}")

    return table
