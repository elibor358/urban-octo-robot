"""
Visualization Module
Creates all figures for the thesis
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9
plt.rcParams['legend.fontsize'] = 9


def figure_2_1_commodity_index_funds(
    data: pd.DataFrame,
    save_path: Optional[str] = None
) -> None:
    """
    Figure 2.1: Growth of commodity index fund assets under management (2000-2023)

    Parameters:
    -----------
    data : pd.DataFrame
        Data with index fund AUM
    save_path : str, optional
        Path to save figure
    """
    fig, ax = plt.subplots(figsize=(12, 6))

    # If data has AUM column
    if 'aum' in data.columns:
        ax.plot(data.index, data['aum'], linewidth=2, color='#2E86AB')
        ax.fill_between(data.index, 0, data['aum'], alpha=0.3, color='#2E86AB')

    ax.set_xlabel('Year')
    ax.set_ylabel('Assets Under Management ($ Billion)')
    ax.set_title('Growth of Commodity Index Fund Assets Under Management (2000-2023)')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Figure 2.1 saved to {save_path}")

    plt.close()


def figure_3_1_stochastic_processes(
    S0: float = 100,
    T: float = 1,
    n_paths: int = 5,
    save_path: Optional[str] = None
) -> None:
    """
    Figure 3.1: Simulated paths under GBM vs. mean-reverting models

    Parameters:
    -----------
    S0 : float
        Initial price
    T : float
        Time horizon in years
    n_paths : int
        Number of simulation paths
    save_path : str, optional
        Path to save figure
    """
    from ..models.stochastic_processes import (
        GeometricBrownianMotion,
        SchwartzOneFactorModel
    )

    n_steps = 252  # Daily steps

    # GBM simulation
    gbm = GeometricBrownianMotion(mu=0.05, sigma=0.3, S0=S0)
    gbm_paths = gbm.simulate(T, n_steps, n_paths, seed=42)

    # Mean-reverting simulation
    schwartz = SchwartzOneFactorModel(
        kappa=2.0,
        mu=np.log(S0),
        sigma=0.3,
        S0=S0
    )
    mr_paths = schwartz.simulate(T, n_steps, n_paths, seed=42)

    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    time_axis = np.linspace(0, T, n_steps + 1)

    # GBM paths
    for i in range(n_paths):
        ax1.plot(time_axis, gbm_paths[:, i], alpha=0.6)
    ax1.axhline(y=S0, color='k', linestyle='--', linewidth=1, label='Initial Price')
    ax1.set_xlabel('Time (years)')
    ax1.set_ylabel('Price')
    ax1.set_title('Geometric Brownian Motion')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Mean-reverting paths
    for i in range(n_paths):
        ax2.plot(time_axis, mr_paths[:, i], alpha=0.6)
    ax2.axhline(y=S0, color='k', linestyle='--', linewidth=1, label='Long-term Mean')
    ax2.set_xlabel('Time (years)')
    ax2.set_ylabel('Price')
    ax2.set_title('Mean-Reverting (Schwartz) Model')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Figure 3.1 saved to {save_path}")

    plt.close()


def figure_3_2_futures_term_structure(
    spot_price: float = 100,
    save_path: Optional[str] = None
) -> None:
    """
    Figure 3.2: Stylized futures term structure (contango vs. backwardation)

    Parameters:
    -----------
    spot_price : float
        Current spot price
    save_path : str, optional
        Path to save figure
    """
    maturities = np.array([0, 1, 2, 3, 6, 9, 12, 18, 24])  # months

    # Contango curve
    contango = spot_price * (1 + 0.02 * np.sqrt(maturities / 12))

    # Backwardation curve
    backwardation = spot_price * (1 - 0.015 * np.sqrt(maturities / 12))

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(maturities, contango, 'o-', linewidth=2,
            label='Contango', color='#C73E1D')
    ax.plot(maturities, backwardation, 's-', linewidth=2,
            label='Backwardation', color='#2E86AB')
    ax.axhline(y=spot_price, color='k', linestyle='--',
              linewidth=1, label='Spot Price')

    ax.set_xlabel('Time to Maturity (months)')
    ax.set_ylabel('Futures Price')
    ax.set_title('Stylized Futures Term Structure')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Figure 3.2 saved to {save_path}")

    plt.close()


def figure_4_1_price_series(
    df: pd.DataFrame,
    columns: List[str],
    labels: Optional[List[str]] = None,
    save_path: Optional[str] = None
) -> None:
    """
    Figure 4.1: Time series plots of cacao futures, spot, and chocolate retail prices

    Parameters:
    -----------
    df : pd.DataFrame
        Dataset with price series
    columns : list
        Column names to plot
    labels : list, optional
        Display labels
    save_path : str, optional
        Path to save figure
    """
    if labels is None:
        labels = columns

    fig, ax = plt.subplots(figsize=(14, 7))

    colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D']

    for i, (col, label) in enumerate(zip(columns, labels)):
        if col in df.columns:
            # Normalize to 100 at start for comparison
            normalized = df[col] / df[col].iloc[0] * 100
            ax.plot(df.index, normalized, linewidth=2,
                   label=label, color=colors[i % len(colors)])

    ax.set_xlabel('Date')
    ax.set_ylabel('Index (Base = 100)')
    ax.set_title('Commodity and Retail Price Dynamics (2000-2024)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Figure 4.1 saved to {save_path}")

    plt.close()


def figure_5_1_impulse_responses(
    irf_dict: Dict,
    periods: int,
    shock_var: str,
    response_vars: List[str],
    save_path: Optional[str] = None
) -> None:
    """
    Figure 5.1: Impulse response functions (cacao futures shock → spot → retail)

    Parameters:
    -----------
    irf_dict : dict
        IRF results from VECM
    periods : int
        Number of periods
    shock_var : str
        Impulse variable
    response_vars : list
        Response variables
    save_path : str, optional
        Path to save figure
    """
    n_responses = len(response_vars)
    fig, axes = plt.subplots(n_responses, 1, figsize=(10, 4 * n_responses))

    if n_responses == 1:
        axes = [axes]

    time_axis = range(periods)

    for i, resp_var in enumerate(response_vars):
        key = f'{shock_var}_to_{resp_var}'

        if key in irf_dict:
            irf_values = irf_dict[key]

            axes[i].plot(time_axis, irf_values, linewidth=2, color='#2E86AB')
            axes[i].axhline(y=0, color='k', linestyle='--', linewidth=0.8)
            axes[i].fill_between(time_axis, 0, irf_values, alpha=0.3, color='#2E86AB')

            axes[i].set_xlabel('Periods After Shock')
            axes[i].set_ylabel('Response')
            axes[i].set_title(f'Response of {resp_var} to {shock_var} Shock')
            axes[i].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Figure 5.1 saved to {save_path}")

    plt.close()


def figure_5_2_conditional_volatility(
    dates: pd.DatetimeIndex,
    cond_vol: pd.Series,
    save_path: Optional[str] = None
) -> None:
    """
    Figure 5.2: GARCH conditional volatility series over time

    Parameters:
    -----------
    dates : pd.DatetimeIndex
        Date index
    cond_vol : pd.Series
        Conditional volatility series
    save_path : str, optional
        Path to save figure
    """
    fig, ax = plt.subplots(figsize=(14, 6))

    ax.plot(dates, cond_vol, linewidth=1.5, color='#A23B72', alpha=0.8)
    ax.fill_between(dates, 0, cond_vol, alpha=0.2, color='#A23B72')

    # Add mean line
    mean_vol = cond_vol.mean()
    ax.axhline(y=mean_vol, color='k', linestyle='--',
              linewidth=1, label=f'Mean: {mean_vol:.3f}')

    ax.set_xlabel('Date')
    ax.set_ylabel('Conditional Volatility (Annualized)')
    ax.set_title('GARCH(1,1) Conditional Volatility: Cocoa Futures Returns')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Figure 5.2 saved to {save_path}")

    plt.close()


def figure_5_3_volatility_speculation(
    volatility: pd.Series,
    speculation: pd.Series,
    save_path: Optional[str] = None
) -> None:
    """
    Figure 5.3: Scatter plot of speculative positions vs. realized volatility

    Parameters:
    -----------
    volatility : pd.Series
        Volatility measure
    speculation : pd.Series
        Speculation measure (e.g., CFTC positions)
    save_path : str, optional
        Path to save figure
    """
    # Align series
    df = pd.DataFrame({
        'volatility': volatility,
        'speculation': speculation
    }).dropna()

    fig, ax = plt.subplots(figsize=(10, 7))

    # Scatter plot
    ax.scatter(df['speculation'], df['volatility'],
              alpha=0.5, s=30, color='#2E86AB')

    # Add regression line
    from scipy.stats import linregress
    slope, intercept, r_value, p_value, std_err = linregress(
        df['speculation'], df['volatility']
    )

    line_x = np.array([df['speculation'].min(), df['speculation'].max()])
    line_y = slope * line_x + intercept
    ax.plot(line_x, line_y, 'r--', linewidth=2,
           label=f'R² = {r_value**2:.3f}, p = {p_value:.4f}')

    ax.set_xlabel('Speculative Positions (Net Long)')
    ax.set_ylabel('Realized Volatility')
    ax.set_title('Relationship Between Speculative Activity and Volatility')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Figure 5.3 saved to {save_path}")

    plt.close()


def plot_correlation_heatmap(
    corr_matrix: pd.DataFrame,
    save_path: Optional[str] = None
) -> None:
    """
    Plot correlation matrix heatmap

    Parameters:
    -----------
    corr_matrix : pd.DataFrame
        Correlation matrix
    save_path : str, optional
        Path to save figure
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt='.3f',
        cmap='RdBu_r',
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        cbar_kws={'label': 'Correlation'},
        ax=ax
    )

    ax.set_title('Correlation Matrix: Price Series')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Correlation heatmap saved to {save_path}")

    plt.close()


def plot_acf_pacf(
    series: pd.Series,
    lags: int = 24,
    save_path: Optional[str] = None
) -> None:
    """
    Plot ACF and PACF

    Parameters:
    -----------
    series : pd.Series
        Time series
    lags : int
        Number of lags
    save_path : str, optional
        Path to save figure
    """
    from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    plot_acf(series, lags=lags, ax=ax1)
    ax1.set_title(f'Autocorrelation Function: {series.name}')

    plot_pacf(series, lags=lags, ax=ax2, method='ols')
    ax2.set_title(f'Partial Autocorrelation Function: {series.name}')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"ACF/PACF plot saved to {save_path}")

    plt.close()


def plot_rolling_correlation(
    series1: pd.Series,
    series2: pd.Series,
    window: int = 60,
    save_path: Optional[str] = None
) -> None:
    """
    Plot rolling correlation between two series

    Parameters:
    -----------
    series1, series2 : pd.Series
        Time series to correlate
    window : int
        Rolling window size
    save_path : str, optional
        Path to save figure
    """
    df = pd.DataFrame({
        'series1': series1,
        'series2': series2
    }).dropna()

    rolling_corr = df['series1'].rolling(window=window).corr(df['series2'])

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.plot(rolling_corr.index, rolling_corr, linewidth=2, color='#2E86AB')
    ax.axhline(y=0, color='k', linestyle='--', linewidth=0.8)
    ax.fill_between(rolling_corr.index, 0, rolling_corr,
                    alpha=0.3, color='#2E86AB')

    ax.set_xlabel('Date')
    ax.set_ylabel(f'Rolling Correlation ({window}-period window)')
    ax.set_title(f'Time-Varying Correlation: {series1.name} vs {series2.name}')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Rolling correlation plot saved to {save_path}")

    plt.close()


def plot_price_spread(
    spot: pd.Series,
    futures: pd.Series,
    save_path: Optional[str] = None
) -> None:
    """
    Plot spot-futures spread (basis)

    Parameters:
    -----------
    spot : pd.Series
        Spot price
    futures : pd.Series
        Futures price
    save_path : str, optional
        Path to save figure
    """
    basis = futures - spot
    basis_pct = (futures - spot) / spot * 100

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

    # Absolute basis
    ax1.plot(basis.index, basis, linewidth=2, color='#A23B72')
    ax1.axhline(y=0, color='k', linestyle='--', linewidth=1)
    ax1.fill_between(basis.index, 0, basis, alpha=0.3, color='#A23B72')
    ax1.set_ylabel('Basis (Futures - Spot)')
    ax1.set_title('Futures-Spot Spread (Basis)')
    ax1.grid(True, alpha=0.3)

    # Percentage basis
    ax2.plot(basis_pct.index, basis_pct, linewidth=2, color='#F18F01')
    ax2.axhline(y=0, color='k', linestyle='--', linewidth=1)
    ax2.fill_between(basis_pct.index, 0, basis_pct,
                     alpha=0.3, color='#F18F01',
                     where=basis_pct>=0, label='Contango')
    ax2.fill_between(basis_pct.index, 0, basis_pct,
                     alpha=0.3, color='#C73E1D',
                     where=basis_pct<0, label='Backwardation')
    ax2.set_xlabel('Date')
    ax2.set_ylabel('Basis (%)')
    ax2.set_title('Percentage Basis')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Price spread plot saved to {save_path}")

    plt.close()


def save_table_to_latex(
    df: pd.DataFrame,
    filename: str,
    caption: str,
    label: str
) -> None:
    """
    Save DataFrame as LaTeX table

    Parameters:
    -----------
    df : pd.DataFrame
        Table data
    filename : str
        Output filename
    caption : str
        Table caption
    label : str
        LaTeX label
    """
    latex_str = df.to_latex(
        index=True,
        float_format="%.4f",
        caption=caption,
        label=label,
        escape=False
    )

    with open(filename, 'w') as f:
        f.write(latex_str)

    logger.info(f"LaTeX table saved to {filename}")
