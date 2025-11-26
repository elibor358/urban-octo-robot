"""
Vector Error Correction Model (VECM) and VAR Analysis
Implements VECM, VAR, and impulse response functions
"""

import pandas as pd
import numpy as np
from statsmodels.tsa.vector_ar.vecm import VECM
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller
from typing import Dict, List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class VECMAnalysis:
    """Vector Error Correction Model estimation and analysis"""

    def __init__(self, df: pd.DataFrame, endog_vars: List[str]):
        """
        Parameters:
        -----------
        df : pd.DataFrame
            Dataset with time series
        endog_vars : list
            List of endogenous variable names
        """
        self.df = df[endog_vars].dropna()
        self.endog_vars = endog_vars
        self.model = None
        self.results = None

        logger.info(f"VECM analyzer initialized with {len(endog_vars)} variables")

    def estimate(
        self,
        k_ar_diff: int = 1,
        coint_rank: int = 1,
        deterministic: str = 'ci'
    ) -> 'VECMResultsWrapper':
        """
        Estimate VECM

        Parameters:
        -----------
        k_ar_diff : int
            Number of lagged differences
        coint_rank : int
            Cointegration rank
        deterministic : str
            Deterministic terms:
            'nc' - no deterministic terms
            'co' - constant outside the cointegration relation
            'ci' - constant inside the cointegration relation
            'lo' - linear trend outside
            'li' - linear trend inside

        Returns:
        --------
        VECMResultsWrapper
            Fitted VECM model
        """
        self.model = VECM(
            self.df,
            k_ar_diff=k_ar_diff,
            coint_rank=coint_rank,
            deterministic=deterministic
        )

        self.results = self.model.fit()

        logger.info(f"VECM estimated: k_ar_diff={k_ar_diff}, "
                   f"coint_rank={coint_rank}, deterministic={deterministic}")

        return self.results

    def get_cointegration_vectors(self) -> pd.DataFrame:
        """
        Extract cointegration vectors (beta)

        Returns:
        --------
        pd.DataFrame
            Cointegration vectors
        """
        if self.results is None:
            raise ValueError("Model not estimated. Call estimate() first.")

        beta = self.results.beta
        beta_df = pd.DataFrame(
            beta,
            index=self.endog_vars,
            columns=[f'CE{i+1}' for i in range(beta.shape[1])]
        )

        return beta_df

    def get_adjustment_coefficients(self) -> pd.DataFrame:
        """
        Extract adjustment coefficients (alpha)

        Returns:
        --------
        pd.DataFrame
            Adjustment coefficients
        """
        if self.results is None:
            raise ValueError("Model not estimated. Call estimate() first.")

        alpha = self.results.alpha
        alpha_df = pd.DataFrame(
            alpha,
            index=self.endog_vars,
            columns=[f'CE{i+1}' for i in range(alpha.shape[1])]
        )

        return alpha_df

    def get_short_run_coefficients(self) -> Dict[str, pd.DataFrame]:
        """
        Extract short-run coefficients (Gamma matrices)

        Returns:
        --------
        dict
            Dictionary of coefficient matrices for each lag
        """
        if self.results is None:
            raise ValueError("Model not estimated. Call estimate() first.")

        gamma = self.results.gamma
        n_lags = gamma.shape[0] // len(self.endog_vars)

        gamma_dict = {}
        for lag in range(n_lags):
            start_idx = lag * len(self.endog_vars)
            end_idx = (lag + 1) * len(self.endog_vars)

            gamma_dict[f'Lag_{lag+1}'] = pd.DataFrame(
                gamma[start_idx:end_idx, :].T,
                index=self.endog_vars,
                columns=self.endog_vars
            )

        return gamma_dict

    def impulse_response_analysis(
        self,
        periods: int = 24,
        impulse: Optional[str] = None,
        response: Optional[str] = None,
        ortho: bool = True
    ) -> Dict:
        """
        Compute impulse response functions

        Parameters:
        -----------
        periods : int
            Number of periods for IRF
        impulse : str, optional
            Impulse variable (None for all)
        response : str, optional
            Response variable (None for all)
        ortho : bool
            Use orthogonalized IRF (Cholesky decomposition)

        Returns:
        --------
        dict
            IRF results
        """
        if self.results is None:
            raise ValueError("Model not estimated. Call estimate() first.")

        irf = self.results.irf(periods=periods)

        if ortho:
            irf_values = irf.orth_irfs
        else:
            irf_values = irf.irfs

        # Create DataFrame for each impulse-response pair
        irf_dict = {}

        for i, imp_var in enumerate(self.endog_vars):
            for j, resp_var in enumerate(self.endog_vars):
                if (impulse is None or imp_var == impulse) and \
                   (response is None or resp_var == response):
                    key = f'{imp_var}_to_{resp_var}'
                    irf_dict[key] = irf_values[:, j, i]

        # Also store lower and upper bounds if available
        if ortho:
            stderr = irf.orth_stderr()
            lower = irf_values - 1.96 * stderr
            upper = irf_values + 1.96 * stderr

            irf_dict['confidence_intervals'] = {
                'lower': lower,
                'upper': upper
            }

        logger.info(f"Computed IRFs for {periods} periods")
        return irf_dict

    def forecast_error_variance_decomposition(
        self,
        periods: int = 24
    ) -> Dict[str, pd.DataFrame]:
        """
        Compute forecast error variance decomposition

        Parameters:
        -----------
        periods : int
            Number of periods

        Returns:
        --------
        dict
            FEVD for each variable
        """
        if self.results is None:
            raise ValueError("Model not estimated. Call estimate() first.")

        fevd = self.results.fevd(periods=periods)

        fevd_dict = {}
        for i, var in enumerate(self.endog_vars):
            fevd_dict[var] = pd.DataFrame(
                fevd.decomp[:, i, :],
                columns=self.endog_vars,
                index=range(periods)
            )

        logger.info(f"Computed FEVD for {periods} periods")
        return fevd_dict

    def diagnostic_tests(self) -> Dict:
        """
        Perform diagnostic tests on residuals

        Returns:
        --------
        dict
            Diagnostic test results
        """
        if self.results is None:
            raise ValueError("Model not estimated. Call estimate() first.")

        from statsmodels.stats.diagnostic import acorr_ljungbox

        resid = self.results.resid

        diagnostics = {}

        # Ljung-Box test for residual autocorrelation
        for i, var in enumerate(self.endog_vars):
            lb_test = acorr_ljungbox(resid[:, i], lags=10, return_df=True)
            diagnostics[f'{var}_ljungbox'] = {
                'statistics': lb_test['lb_stat'].values,
                'p_values': lb_test['lb_pvalue'].values
            }

        # Jarque-Bera test for normality
        from scipy.stats import jarque_bera
        for i, var in enumerate(self.endog_vars):
            jb_stat, jb_pval = jarque_bera(resid[:, i])
            diagnostics[f'{var}_jarque_bera'] = {
                'statistic': jb_stat,
                'p_value': jb_pval
            }

        logger.info("Diagnostic tests completed")
        return diagnostics


class VARAnalysis:
    """Vector Autoregression analysis"""

    def __init__(self, df: pd.DataFrame, endog_vars: List[str]):
        """
        Parameters:
        -----------
        df : pd.DataFrame
            Dataset
        endog_vars : list
            Endogenous variables
        """
        self.df = df[endog_vars].dropna()
        self.endog_vars = endog_vars
        self.model = None
        self.results = None

        logger.info(f"VAR analyzer initialized with {len(endog_vars)} variables")

    def select_lag_order(
        self,
        maxlags: int = 12,
        ic: str = 'aic'
    ) -> Dict:
        """
        Select optimal lag order using information criteria

        Parameters:
        -----------
        maxlags : int
            Maximum lags to consider
        ic : str
            Information criterion: 'aic', 'bic', 'hqic', 'fpe'

        Returns:
        --------
        dict
            Lag selection results
        """
        model = VAR(self.df)
        lag_order = model.select_order(maxlags=maxlags)

        result = {
            'aic': lag_order.aic,
            'bic': lag_order.bic,
            'fpe': lag_order.fpe,
            'hqic': lag_order.hqic,
            'selected_order': getattr(lag_order, ic.lower())
        }

        logger.info(f"Optimal lag order ({ic.upper()}): {result['selected_order']}")
        return result

    def estimate(
        self,
        lags: Optional[int] = None,
        ic: str = 'aic',
        trend: str = 'c'
    ) -> 'VARResultsWrapper':
        """
        Estimate VAR model

        Parameters:
        -----------
        lags : int, optional
            Number of lags (if None, uses IC selection)
        ic : str
            Information criterion for lag selection
        trend : str
            Trend specification: 'c', 'ct', 'ctt', 'nc'

        Returns:
        --------
        VARResultsWrapper
            Fitted VAR model
        """
        self.model = VAR(self.df)

        if lags is None:
            lag_selection = self.select_lag_order(ic=ic)
            lags = lag_selection['selected_order']

        self.results = self.model.fit(lags, trend=trend)

        logger.info(f"VAR({lags}) estimated with trend={trend}")
        return self.results

    def impulse_response_analysis(
        self,
        periods: int = 24,
        ortho: bool = True
    ) -> Dict:
        """
        Compute impulse response functions

        Similar to VECM IRF
        """
        if self.results is None:
            raise ValueError("Model not estimated. Call estimate() first.")

        irf = self.results.irf(periods=periods)

        if ortho:
            irf_values = irf.orth_irfs
        else:
            irf_values = irf.irfs

        irf_dict = {}
        for i, imp_var in enumerate(self.endog_vars):
            for j, resp_var in enumerate(self.endog_vars):
                key = f'{imp_var}_to_{resp_var}'
                irf_dict[key] = irf_values[:, j, i]

        logger.info(f"Computed VAR IRFs for {periods} periods")
        return irf_dict

    def granger_causality_test(
        self,
        caused: str,
        causing: Optional[List[str]] = None
    ) -> Dict:
        """
        Test Granger causality within VAR framework

        Parameters:
        -----------
        caused : str
            Caused variable
        causing : list, optional
            Causing variables (if None, tests all others)

        Returns:
        --------
        dict
            Test results
        """
        if self.results is None:
            raise ValueError("Model not estimated. Call estimate() first.")

        if causing is None:
            causing = [v for v in self.endog_vars if v != caused]

        test_result = self.results.test_causality(caused, causing)

        output = {
            'caused': caused,
            'causing': causing,
            'test_statistic': test_result.test_statistic,
            'p_value': test_result.pvalue,
            'df': test_result.df,
            'conclusion': 'Causes' if test_result.pvalue < 0.05 else 'Does not cause'
        }

        logger.info(f"Granger causality: {causing} -> {caused}: {output['conclusion']}")
        return output


def generate_table_5_3(
    vecm_results,
    endog_vars: List[str]
) -> Dict[str, pd.DataFrame]:
    """
    Generate Table 5.3: VECM parameter estimates

    Parameters:
    -----------
    vecm_results : VECMResultsWrapper
        Fitted VECM model
    endog_vars : list
        Variable names

    Returns:
    --------
    dict
        Dictionary of formatted tables
    """
    # Cointegration vector
    beta = pd.DataFrame(
        vecm_results.beta,
        index=endog_vars,
        columns=[f'CE{i+1}' for i in range(vecm_results.beta.shape[1])]
    )

    # Adjustment coefficients
    alpha = pd.DataFrame(
        vecm_results.alpha,
        index=endog_vars,
        columns=[f'CE{i+1}' for i in range(vecm_results.alpha.shape[1])]
    )

    # Standard errors for alpha
    alpha_stderr = pd.DataFrame(
        vecm_results.stderr_alpha,
        index=endog_vars,
        columns=[f'CE{i+1}' for i in range(vecm_results.alpha.shape[1])]
    )

    # T-statistics
    alpha_tstat = alpha / alpha_stderr

    tables = {
        'cointegration_vector': beta.round(4),
        'adjustment_coefficients': alpha.round(4),
        'adjustment_std_errors': alpha_stderr.round(4),
        'adjustment_t_statistics': alpha_tstat.round(2)
    }

    logger.info("Generated Table 5.3: VECM parameter estimates")
    return tables


def plot_impulse_responses(
    irf_dict: Dict,
    periods: int,
    variables: List[str],
    save_path: Optional[str] = None
) -> None:
    """
    Plot impulse response functions

    Parameters:
    -----------
    irf_dict : dict
        IRF results from VECM or VAR
    periods : int
        Number of periods
    variables : list
        Variable names
    save_path : str, optional
        Path to save figure
    """
    import matplotlib.pyplot as plt

    n_vars = len(variables)
    fig, axes = plt.subplots(n_vars, n_vars, figsize=(15, 15))

    for i, resp_var in enumerate(variables):
        for j, imp_var in enumerate(variables):
            ax = axes[i, j] if n_vars > 1 else axes

            key = f'{imp_var}_to_{resp_var}'
            if key in irf_dict:
                irf_values = irf_dict[key]
                ax.plot(range(periods), irf_values, 'b-', linewidth=2)
                ax.axhline(y=0, color='k', linestyle='--', linewidth=0.5)
                ax.set_title(f'{imp_var} → {resp_var}')
                ax.grid(True, alpha=0.3)

                if i == n_vars - 1:
                    ax.set_xlabel('Periods')
                if j == 0:
                    ax.set_ylabel('Response')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"IRF plot saved to {save_path}")

    plt.close()
