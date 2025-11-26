"""
Price Transmission and Pass-Through Analysis
Implements elasticity estimation, asymmetric adjustment models
"""

import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
from statsmodels.tsa.tsatools import lagmat
from typing import Dict, List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class PriceTransmissionAnalysis:
    """Analyzes price transmission along the supply chain"""

    def __init__(
        self,
        df: pd.DataFrame,
        upstream_price: str,
        downstream_price: str
    ):
        """
        Parameters:
        -----------
        df : pd.DataFrame
            Dataset with price series
        upstream_price : str
            Column name for upstream/input price
        downstream_price : str
            Column name for downstream/retail price
        """
        self.df = df[[upstream_price, downstream_price]].dropna().copy()
        self.upstream = upstream_price
        self.downstream = downstream_price

        logger.info(f"Price transmission analyzer: {upstream_price} → {downstream_price}")

    def estimate_long_run_elasticity(
        self,
        log_transform: bool = True
    ) -> Dict:
        """
        Estimate long-run pass-through elasticity

        Parameters:
        -----------
        log_transform : bool
            Use log-log specification for elasticity interpretation

        Returns:
        --------
        dict
            Elasticity estimates and statistics
        """
        if log_transform:
            Y = np.log(self.df[self.downstream])
            X = np.log(self.df[self.upstream])
            spec_type = 'log-log'
        else:
            Y = self.df[self.downstream]
            X = self.df[self.upstream]
            spec_type = 'level'

        X_with_const = add_constant(X)
        model = OLS(Y, X_with_const).fit()

        elasticity = model.params.iloc[1]
        std_error = model.bse.iloc[1]
        t_stat = model.tvalues.iloc[1]
        p_value = model.pvalues.iloc[1]

        # Confidence interval
        ci_lower = model.conf_int().iloc[1, 0]
        ci_upper = model.conf_int().iloc[1, 1]

        result = {
            'specification': spec_type,
            'elasticity': elasticity,
            'std_error': std_error,
            't_statistic': t_stat,
            'p_value': p_value,
            'ci_lower': ci_lower,
            'ci_upper': ci_upper,
            'r_squared': model.rsquared,
            'adj_r_squared': model.rsquared_adj,
            'complete_pass_through': abs(elasticity - 1.0) < 0.05,
            'interpretation': self._interpret_elasticity(elasticity)
        }

        logger.info(f"Long-run elasticity: {elasticity:.4f} (p={p_value:.4f})")
        return result

    def estimate_short_run_dynamics(
        self,
        lags: int = 6,
        include_ecm: bool = False,
        ecm_residuals: Optional[pd.Series] = None
    ) -> Dict:
        """
        Estimate short-run price transmission dynamics

        Parameters:
        -----------
        lags : int
            Number of lags to include
        include_ecm : bool
            Include error correction term
        ecm_residuals : pd.Series, optional
            Error correction term (lagged residuals from long-run regression)

        Returns:
        --------
        dict
            Short-run estimates
        """
        # Create log changes (returns)
        d_downstream = np.log(self.df[self.downstream]).diff()
        d_upstream = np.log(self.df[self.upstream]).diff()

        # Create lagged upstream price changes
        upstream_lags = lagmat(d_upstream, maxlag=lags, trim='both')

        # Align data
        Y = d_downstream.iloc[lags:].values
        X_lags = upstream_lags[lags:]

        # Add contemporaneous change
        X = np.column_stack([d_upstream.iloc[lags:].values, X_lags])

        if include_ecm and ecm_residuals is not None:
            ecm_term = ecm_residuals.iloc[lags:-1].values
            X = np.column_stack([X, ecm_term])

        X_with_const = add_constant(X)

        # Estimate model
        model = OLS(Y, X_with_const).fit(cov_type='HAC', cov_kwds={'maxlags': lags})

        # Extract coefficients
        contemporary_effect = model.params[1]
        lag_effects = model.params[2:2+lags]

        # Cumulative effect
        cumulative_effect = contemporary_effect + lag_effects.sum()

        result = {
            'contemporary_elasticity': contemporary_effect,
            'contemporary_se': model.bse[1],
            'contemporary_pvalue': model.pvalues[1],
            'lag_elasticities': lag_effects,
            'cumulative_elasticity': cumulative_effect,
            'r_squared': model.rsquared,
            'adj_r_squared': model.rsquared_adj,
            'n_obs': len(Y)
        }

        if include_ecm:
            result['ecm_coefficient'] = model.params[-1]
            result['ecm_se'] = model.bse[-1]
            result['ecm_pvalue'] = model.pvalues[-1]
            result['half_life'] = -np.log(2) / model.params[-1] if model.params[-1] < 0 else np.inf

        logger.info(f"Short-run contemporary elasticity: {contemporary_effect:.4f}")
        logger.info(f"Cumulative elasticity (up to {lags} lags): {cumulative_effect:.4f}")

        return result

    def test_asymmetric_transmission(
        self,
        threshold: float = 0.0
    ) -> Dict:
        """
        Test for asymmetric price transmission (rockets and feathers)

        Parameters:
        -----------
        threshold : float
            Threshold for positive vs negative price changes

        Returns:
        --------
        dict
            Asymmetry test results
        """
        # Create price changes
        d_upstream = self.df[self.upstream].diff()
        d_downstream = self.df[self.downstream].diff()

        # Separate positive and negative changes
        upstream_pos = np.maximum(d_upstream, threshold)
        upstream_neg = np.minimum(d_upstream, threshold)

        # Align data
        data = pd.DataFrame({
            'downstream': d_downstream,
            'upstream_pos': upstream_pos,
            'upstream_neg': upstream_neg
        }).dropna()

        # Regression
        Y = data['downstream']
        X = data[['upstream_pos', 'upstream_neg']]
        X_with_const = add_constant(X)

        model = OLS(Y, X_with_const).fit()

        # Extract coefficients
        beta_pos = model.params['upstream_pos']
        beta_neg = model.params['upstream_neg']

        # Test for asymmetry
        from scipy.stats import f as f_dist

        asymmetry = beta_pos - beta_neg
        asymmetry_se = np.sqrt(
            model.cov_params().loc['upstream_pos', 'upstream_pos'] +
            model.cov_params().loc['upstream_neg', 'upstream_neg'] -
            2 * model.cov_params().loc['upstream_pos', 'upstream_neg']
        )
        asymmetry_tstat = asymmetry / asymmetry_se
        asymmetry_pvalue = 2 * (1 - stats.t.cdf(abs(asymmetry_tstat),
                                                model.df_resid))

        result = {
            'positive_price_change_coef': beta_pos,
            'positive_se': model.bse['upstream_pos'],
            'positive_pvalue': model.pvalues['upstream_pos'],
            'negative_price_change_coef': beta_neg,
            'negative_se': model.bse['upstream_neg'],
            'negative_pvalue': model.pvalues['upstream_neg'],
            'asymmetry': asymmetry,
            'asymmetry_se': asymmetry_se,
            'asymmetry_tstat': asymmetry_tstat,
            'asymmetry_pvalue': asymmetry_pvalue,
            'is_asymmetric': asymmetry_pvalue < 0.05,
            'rockets_and_feathers': beta_pos > beta_neg and asymmetry_pvalue < 0.05
        }

        logger.info(f"Asymmetric transmission test: asymmetry={asymmetry:.4f}, "
                   f"p={asymmetry_pvalue:.4f}")

        if result['rockets_and_feathers']:
            logger.info("Evidence of 'rockets and feathers': "
                       "prices rise faster than they fall")

        return result

    def estimate_threshold_ecm(
        self,
        threshold: Optional[float] = None
    ) -> Dict:
        """
        Estimate Threshold Error Correction Model

        Parameters:
        -----------
        threshold : float, optional
            Threshold value (if None, estimated from data)

        Returns:
        --------
        dict
            Threshold ECM results
        """
        # Get long-run residuals
        lr_result = self.estimate_long_run_elasticity(log_transform=True)

        log_downstream = np.log(self.df[self.downstream])
        log_upstream = np.log(self.df[self.upstream])

        # Cointegrating regression residuals
        X = add_constant(log_upstream)
        lr_model = OLS(log_downstream, X).fit()
        ecm_term = lr_model.resid

        # Create price changes
        d_downstream = log_downstream.diff()
        d_upstream = log_upstream.diff()

        # If threshold not provided, use median of absolute ECM term
        if threshold is None:
            threshold = ecm_term.abs().median()

        # Separate regimes based on ECM term
        above_threshold = (ecm_term.shift(1).abs() > threshold).astype(int)

        # Create interaction terms
        ecm_above = ecm_term.shift(1) * above_threshold
        ecm_below = ecm_term.shift(1) * (1 - above_threshold)

        # Align data
        data = pd.DataFrame({
            'delta_downstream': d_downstream,
            'delta_upstream': d_upstream,
            'ecm_above': ecm_above,
            'ecm_below': ecm_below
        }).dropna()

        # Regression
        Y = data['delta_downstream']
        X = data[['delta_upstream', 'ecm_above', 'ecm_below']]
        X_with_const = add_constant(X)

        model = OLS(Y, X_with_const).fit()

        result = {
            'threshold': threshold,
            'contemporary_effect': model.params['delta_upstream'],
            'adjustment_above_threshold': model.params['ecm_above'],
            'adjustment_below_threshold': model.params['ecm_below'],
            'adjustment_above_se': model.bse['ecm_above'],
            'adjustment_below_se': model.bse['ecm_below'],
            'adjustment_above_pvalue': model.pvalues['ecm_above'],
            'adjustment_below_pvalue': model.pvalues['ecm_below'],
            'r_squared': model.rsquared
        }

        # Test for threshold effect
        asymmetry = (model.params['ecm_above'] -
                    model.params['ecm_below'])
        result['threshold_effect'] = asymmetry
        result['threshold_significant'] = (
            abs(asymmetry) > 1.96 * (result['adjustment_above_se'] +
                                    result['adjustment_below_se'])
        )

        logger.info(f"Threshold ECM: threshold={threshold:.4f}, "
                   f"adjustment above={result['adjustment_above_threshold']:.4f}, "
                   f"adjustment below={result['adjustment_below_threshold']:.4f}")

        return result

    @staticmethod
    def _interpret_elasticity(elasticity: float) -> str:
        """Interpret elasticity magnitude"""
        if abs(elasticity) < 0.3:
            return "Inelastic transmission (weak pass-through)"
        elif abs(elasticity) < 0.7:
            return "Moderately elastic transmission"
        elif abs(elasticity) < 1.3:
            return "Near complete pass-through"
        else:
            return "Over-transmission (greater than complete pass-through)"


def generate_table_5_4(
    long_run_results: Dict,
    short_run_results: Dict,
    asymmetry_results: Optional[Dict] = None
) -> pd.DataFrame:
    """
    Generate Table 5.4: Pass-through elasticities

    Parameters:
    -----------
    long_run_results : dict
        Long-run elasticity results
    short_run_results : dict
        Short-run dynamics results
    asymmetry_results : dict, optional
        Asymmetric transmission results

    Returns:
    --------
    pd.DataFrame
        Formatted table
    """
    rows = []

    # Long-run elasticity
    rows.append({
        'Specification': 'Long-run (log-log)',
        'Coefficient': long_run_results['elasticity'],
        'Std Error': long_run_results['std_error'],
        't-statistic': long_run_results['t_statistic'],
        'p-value': long_run_results['p_value']
    })

    # Short-run contemporary
    rows.append({
        'Specification': 'Short-run (contemporary)',
        'Coefficient': short_run_results['contemporary_elasticity'],
        'Std Error': short_run_results['contemporary_se'],
        't-statistic': short_run_results['contemporary_elasticity'] /
                      short_run_results['contemporary_se'],
        'p-value': short_run_results['contemporary_pvalue']
    })

    # Short-run cumulative
    cumulative_se = short_run_results['contemporary_se']  # Simplified
    rows.append({
        'Specification': 'Short-run (cumulative)',
        'Coefficient': short_run_results['cumulative_elasticity'],
        'Std Error': cumulative_se,
        't-statistic': short_run_results['cumulative_elasticity'] / cumulative_se,
        'p-value': np.nan  # Would need proper joint test
    })

    # Asymmetric results if provided
    if asymmetry_results:
        rows.append({
            'Specification': 'Positive price changes',
            'Coefficient': asymmetry_results['positive_price_change_coef'],
            'Std Error': asymmetry_results['positive_se'],
            't-statistic': asymmetry_results['positive_price_change_coef'] /
                          asymmetry_results['positive_se'],
            'p-value': asymmetry_results['positive_pvalue']
        })

        rows.append({
            'Specification': 'Negative price changes',
            'Coefficient': asymmetry_results['negative_price_change_coef'],
            'Std Error': asymmetry_results['negative_se'],
            't-statistic': asymmetry_results['negative_price_change_coef'] /
                          asymmetry_results['negative_se'],
            'p-value': asymmetry_results['negative_pvalue']
        })

    table = pd.DataFrame(rows)
    table = table.round(4)

    logger.info("Generated Table 5.4: Pass-through elasticities")
    return table


def subsample_analysis(
    df: pd.DataFrame,
    upstream: str,
    downstream: str,
    break_date: str
) -> Dict[str, Dict]:
    """
    Conduct pass-through analysis for pre/post subsamples

    Parameters:
    -----------
    df : pd.DataFrame
        Full dataset
    upstream : str
        Upstream price variable
    downstream : str
        Downstream price variable
    break_date : str
        Break date for subsample split

    Returns:
    --------
    dict
        Results for both subsamples
    """
    break_date = pd.to_datetime(break_date)

    # Split data
    pre_df = df[df.index < break_date]
    post_df = df[df.index >= break_date]

    results = {}

    for period, subset in [('pre', pre_df), ('post', post_df)]:
        analyzer = PriceTransmissionAnalysis(subset, upstream, downstream)

        results[period] = {
            'long_run': analyzer.estimate_long_run_elasticity(),
            'short_run': analyzer.estimate_short_run_dynamics(lags=6),
            'asymmetry': analyzer.test_asymmetric_transmission()
        }

        logger.info(f"{period.upper()}-period analysis completed: "
                   f"LR elasticity={results[period]['long_run']['elasticity']:.4f}")

    return results


from scipy import stats


def markup_analysis(
    df: pd.DataFrame,
    input_price: str,
    output_price: str,
    cost_share: float = 0.3
) -> Dict:
    """
    Analyze markup dynamics

    Parameters:
    -----------
    df : pd.DataFrame
        Dataset
    input_price : str
        Input/commodity price
    output_price : str
        Output/retail price
    cost_share : float
        Share of input in total cost

    Returns:
    --------
    dict
        Markup analysis results
    """
    # Calculate implied markup
    # Markup = (P_retail - cost_share * P_input) / (cost_share * P_input)

    markup = ((df[output_price] - cost_share * df[input_price]) /
              (cost_share * df[input_price]))

    # Analyze markup dynamics
    from scipy.stats import describe

    desc = describe(markup.dropna())

    result = {
        'mean_markup': markup.mean(),
        'std_markup': markup.std(),
        'min_markup': markup.min(),
        'max_markup': markup.max(),
        'cv_markup': markup.std() / markup.mean(),
        'markup_series': markup,
        'trend': stats.linregress(range(len(markup.dropna())),
                                 markup.dropna())[0]
    }

    logger.info(f"Markup analysis: mean={result['mean_markup']:.3f}, "
               f"CV={result['cv_markup']:.3f}")

    return result
