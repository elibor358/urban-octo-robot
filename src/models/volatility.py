"""
Volatility Modeling Module
Implements GARCH, EGARCH, GJR-GARCH, and related models
"""

import pandas as pd
import numpy as np
from arch import arch_model
from arch.univariate import GARCH, EGARCH, FIGARCH, ConstantMean, ZeroMean
from typing import Dict, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class GARCHAnalysis:
    """GARCH family models for volatility analysis"""

    def __init__(self, returns: pd.Series):
        """
        Parameters:
        -----------
        returns : pd.Series
            Return series (percentage or log returns)
        """
        self.returns = returns.dropna() * 100  # Scale to percentage
        self.name = returns.name or "Returns"
        self.model = None
        self.results = None

        logger.info(f"GARCH analyzer initialized for {self.name}")

    def estimate_garch(
        self,
        p: int = 1,
        q: int = 1,
        mean: str = 'Constant',
        vol: str = 'GARCH',
        dist: str = 'normal'
    ) -> 'ARCHModelResult':
        """
        Estimate GARCH model

        Parameters:
        -----------
        p : int
            GARCH order (lag order of conditional variance)
        q : int
            ARCH order (lag order of squared residuals)
        mean : str
            Mean model: 'Constant', 'Zero', 'AR', 'ARX'
        vol : str
            Volatility model: 'GARCH', 'EGARCH', 'FIGARCH', 'HARCH'
        dist : str
            Error distribution: 'normal', 't', 'skewt', 'ged'

        Returns:
        --------
        ARCHModelResult
            Fitted GARCH model
        """
        self.model = arch_model(
            self.returns,
            mean=mean,
            vol=vol,
            p=p,
            q=q,
            dist=dist
        )

        self.results = self.model.fit(disp='off', show_warning=False)

        logger.info(f"{vol}({p},{q}) estimated with {dist} distribution")
        logger.info(f"Log-likelihood: {self.results.loglikelihood:.2f}")
        logger.info(f"AIC: {self.results.aic:.2f}, BIC: {self.results.bic:.2f}")

        return self.results

    def estimate_egarch(
        self,
        p: int = 1,
        q: int = 1,
        dist: str = 'normal'
    ) -> 'ARCHModelResult':
        """
        Estimate Exponential GARCH (EGARCH) model

        EGARCH captures asymmetry (leverage effect)

        Parameters same as estimate_garch
        """
        return self.estimate_garch(p=p, q=q, mean='Constant',
                                   vol='EGARCH', dist=dist)

    def estimate_gjr_garch(
        self,
        p: int = 1,
        o: int = 1,
        q: int = 1,
        dist: str = 'normal'
    ) -> 'ARCHModelResult':
        """
        Estimate GJR-GARCH model (asymmetric GARCH)

        Parameters:
        -----------
        p : int
            GARCH order
        o : int
            Asymmetry order
        q : int
            ARCH order
        dist : str
            Distribution

        Returns:
        --------
        ARCHModelResult
            Fitted model
        """
        self.model = arch_model(
            self.returns,
            mean='Constant',
            vol='GARCH',
            p=p,
            o=o,
            q=q,
            dist=dist
        )

        self.results = self.model.fit(disp='off', show_warning=False)

        logger.info(f"GJR-GARCH({p},{o},{q}) estimated")
        return self.results

    def get_conditional_volatility(self) -> pd.Series:
        """
        Extract conditional volatility series

        Returns:
        --------
        pd.Series
            Conditional volatility (annualized)
        """
        if self.results is None:
            raise ValueError("Model not estimated. Call estimate_garch() first.")

        cond_vol = self.results.conditional_volatility
        # Convert from percentage to decimal and annualize
        cond_vol_annual = cond_vol / 100 * np.sqrt(252)

        return cond_vol_annual

    def get_standardized_residuals(self) -> pd.Series:
        """
        Extract standardized residuals

        Returns:
        --------
        pd.Series
            Standardized residuals
        """
        if self.results is None:
            raise ValueError("Model not estimated.")

        return self.results.std_resid

    def forecast_volatility(
        self,
        horizon: int = 1,
        start: Optional[int] = None
    ) -> pd.DataFrame:
        """
        Forecast conditional volatility

        Parameters:
        -----------
        horizon : int
            Forecast horizon
        start : int, optional
            Starting index for forecasts

        Returns:
        --------
        pd.DataFrame
            Volatility forecasts
        """
        if self.results is None:
            raise ValueError("Model not estimated.")

        forecasts = self.results.forecast(horizon=horizon, start=start)

        # Extract variance forecasts and convert to volatility
        variance_forecast = forecasts.variance.iloc[-1].values
        vol_forecast = np.sqrt(variance_forecast) / 100 * np.sqrt(252)

        forecast_df = pd.DataFrame({
            'horizon': range(1, horizon + 1),
            'volatility_forecast': vol_forecast
        })

        logger.info(f"Forecasted volatility for {horizon} periods ahead")
        return forecast_df

    def model_comparison(
        self,
        models: Optional[List[str]] = None,
        p: int = 1,
        q: int = 1
    ) -> pd.DataFrame:
        """
        Compare different GARCH specifications

        Parameters:
        -----------
        models : list, optional
            List of model types (default: ['GARCH', 'EGARCH', 'FIGARCH'])
        p, q : int
            Orders to use

        Returns:
        --------
        pd.DataFrame
            Comparison table with information criteria
        """
        if models is None:
            models = ['GARCH', 'EGARCH']

        results = []

        for model_type in models:
            try:
                logger.info(f"Estimating {model_type}({p},{q})...")

                result = self.estimate_garch(
                    p=p, q=q, vol=model_type, dist='normal'
                )

                results.append({
                    'Model': f'{model_type}({p},{q})',
                    'Log-Likelihood': result.loglikelihood,
                    'AIC': result.aic,
                    'BIC': result.bic,
                    'Num Params': len(result.params)
                })

            except Exception as e:
                logger.warning(f"Could not estimate {model_type}: {str(e)}")
                continue

        comparison_df = pd.DataFrame(results)
        comparison_df = comparison_df.sort_values('AIC')

        logger.info(f"Model comparison completed for {len(results)} models")
        return comparison_df

    def residual_diagnostics(self) -> Dict:
        """
        Diagnostic tests on standardized residuals

        Returns:
        --------
        dict
            Diagnostic test results
        """
        if self.results is None:
            raise ValueError("Model not estimated.")

        std_resid = self.get_standardized_residuals()

        from scipy.stats import jarque_bera, skew, kurtosis
        from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch

        # Normality test
        jb_stat, jb_pval = jarque_bera(std_resid)

        # Autocorrelation test
        lb_test = acorr_ljungbox(std_resid, lags=10, return_df=True)

        # ARCH test on squared standardized residuals
        arch_test = het_arch(std_resid, nlags=12)

        diagnostics = {
            'jarque_bera': {
                'statistic': jb_stat,
                'p_value': jb_pval
            },
            'ljung_box': {
                'statistics': lb_test['lb_stat'].values,
                'p_values': lb_test['lb_pvalue'].values,
                'lags': list(range(1, 11))
            },
            'arch_lm': {
                'statistic': arch_test[0],
                'p_value': arch_test[1]
            },
            'skewness': skew(std_resid),
            'excess_kurtosis': kurtosis(std_resid)
        }

        logger.info("Residual diagnostics completed")
        return diagnostics


class VolatilityTransmission:
    """Analyzes volatility transmission between series"""

    def __init__(self, returns_df: pd.DataFrame):
        """
        Parameters:
        -----------
        returns_df : pd.DataFrame
            DataFrame with multiple return series
        """
        self.returns = returns_df.dropna() * 100  # Scale to percentage
        logger.info(f"Volatility transmission analyzer initialized "
                   f"with {len(returns_df.columns)} series")

    def estimate_multivariate_garch(
        self,
        model_type: str = 'DCC'
    ) -> Dict:
        """
        Estimate multivariate GARCH model

        Parameters:
        -----------
        model_type : str
            'DCC' (Dynamic Conditional Correlation) or 'CCC' (Constant)

        Returns:
        --------
        dict
            Model results and conditional correlations
        """
        # Note: For full DCC-GARCH, would need arch.multivariate
        # Here we provide a simplified approach using univariate models

        results = {}

        for col in self.returns.columns:
            model = arch_model(self.returns[col], vol='GARCH', p=1, q=1)
            results[col] = model.fit(disp='off', show_warning=False)

        logger.info(f"Estimated univariate GARCH for {len(results)} series")
        return results

    def volatility_spillover_index(
        self,
        horizon: int = 10
    ) -> Dict:
        """
        Calculate volatility spillover index (Diebold-Yilmaz approach)

        Parameters:
        -----------
        horizon : int
            Forecast horizon

        Returns:
        --------
        dict
            Spillover indices
        """
        from statsmodels.tsa.api import VAR

        # Fit VAR to returns
        model = VAR(self.returns / 100)  # Back to decimal
        results = model.fit(maxlags=12, ic='aic')

        # Get forecast error variance decomposition
        fevd = results.fevd(horizon)

        # Calculate spillover index
        n = len(self.returns.columns)
        spillover_table = np.zeros((n, n))

        for i in range(n):
            for j in range(n):
                # Average contribution of variable j to forecast error of variable i
                spillover_table[i, j] = fevd.decomp[horizon-1, i, j] * 100

        # Total spillover index
        total_spillover = (spillover_table.sum() - spillover_table.trace()) / spillover_table.sum() * 100

        spillover_df = pd.DataFrame(
            spillover_table,
            index=self.returns.columns,
            columns=self.returns.columns
        )

        output = {
            'spillover_table': spillover_df,
            'total_spillover_index': total_spillover,
            'directional_from': spillover_df.sum(axis=0) - spillover_df.values.diagonal(),
            'directional_to': spillover_df.sum(axis=1) - spillover_df.values.diagonal()
        }

        logger.info(f"Volatility spillover index: {total_spillover:.2f}%")
        return output


def analyze_volatility_vs_speculation(
    returns: pd.Series,
    speculation_measure: pd.Series
) -> Dict:
    """
    Analyze relationship between volatility and speculative activity

    Parameters:
    -----------
    returns : pd.Series
        Return series
    speculation_measure : pd.Series
        Measure of speculative activity (e.g., CFTC positions)

    Returns:
    --------
    dict
        Analysis results
    """
    from scipy.stats import pearsonr, spearmanr

    # Estimate GARCH model
    garch = GARCHAnalysis(returns)
    garch.estimate_garch(p=1, q=1)
    cond_vol = garch.get_conditional_volatility()

    # Align series
    df = pd.DataFrame({
        'volatility': cond_vol,
        'speculation': speculation_measure
    }).dropna()

    # Correlation analysis
    pearson_corr, pearson_pval = pearsonr(df['volatility'], df['speculation'])
    spearman_corr, spearman_pval = spearmanr(df['volatility'], df['speculation'])

    # Lead-lag analysis
    from statsmodels.tsa.stattools import grangercausalitytests

    # Test if speculation Granger-causes volatility
    gc_data = df[['volatility', 'speculation']]

    try:
        gc_result = grangercausalitytests(gc_data, maxlag=6, verbose=False)
        optimal_lag = min(gc_result.keys(), key=lambda x: gc_result[x][0]['ssr_ftest'][1])
        gc_pvalue = gc_result[optimal_lag][0]['ssr_ftest'][1]
        granger_causes = gc_pvalue < 0.05
    except:
        optimal_lag = np.nan
        gc_pvalue = np.nan
        granger_causes = False

    results = {
        'pearson_correlation': pearson_corr,
        'pearson_pvalue': pearson_pval,
        'spearman_correlation': spearman_corr,
        'spearman_pvalue': spearman_pval,
        'granger_causality_lag': optimal_lag,
        'granger_causality_pvalue': gc_pvalue,
        'speculation_causes_volatility': granger_causes,
        'conditional_volatility': cond_vol,
        'speculation_series': speculation_measure
    }

    logger.info(f"Volatility-speculation analysis: correlation={pearson_corr:.3f}, "
               f"Granger causes={granger_causes}")

    return results


def generate_volatility_regimes(
    cond_vol: pd.Series,
    n_regimes: int = 2,
    method: str = 'quantile'
) -> pd.Series:
    """
    Identify volatility regimes

    Parameters:
    -----------
    cond_vol : pd.Series
        Conditional volatility series
    n_regimes : int
        Number of regimes to identify
    method : str
        'quantile' or 'kmeans'

    Returns:
    --------
    pd.Series
        Regime labels
    """
    if method == 'quantile':
        # Use quantiles to define regimes
        regime_breaks = [cond_vol.quantile(i / n_regimes)
                        for i in range(1, n_regimes)]
        regimes = pd.cut(cond_vol, bins=[-np.inf] + regime_breaks + [np.inf],
                        labels=range(n_regimes))

    elif method == 'kmeans':
        from sklearn.cluster import KMeans
        km = KMeans(n_clusters=n_regimes, random_state=42)
        regimes = pd.Series(
            km.fit_predict(cond_vol.values.reshape(-1, 1)),
            index=cond_vol.index
        )

    else:
        raise ValueError(f"Unknown method: {method}")

    logger.info(f"Identified {n_regimes} volatility regimes using {method}")
    return regimes
