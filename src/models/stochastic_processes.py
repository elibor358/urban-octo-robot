"""
Stochastic Process Models for Commodity Prices
Implements GBM, Ornstein-Uhlenbeck, Schwartz (1997), and Jump-Diffusion models
"""

import numpy as np
import pandas as pd
from scipy.stats import norm
from typing import Tuple, Optional, Dict
import logging

logger = logging.getLogger(__name__)


class GeometricBrownianMotion:
    """
    Geometric Brownian Motion (GBM)

    dS_t = μ S_t dt + σ S_t dW_t

    Where:
    - S_t: price at time t
    - μ: drift parameter
    - σ: volatility parameter
    - W_t: Wiener process
    """

    def __init__(self, mu: float, sigma: float, S0: float):
        """
        Parameters:
        -----------
        mu : float
            Drift parameter (annualized)
        sigma : float
            Volatility parameter (annualized)
        S0 : float
            Initial price
        """
        self.mu = mu
        self.sigma = sigma
        self.S0 = S0
        logger.info(f"GBM initialized: μ={mu:.4f}, σ={sigma:.4f}, S0={S0:.2f}")

    def simulate(
        self,
        T: float,
        n_steps: int,
        n_paths: int = 1,
        seed: Optional[int] = None
    ) -> np.ndarray:
        """
        Simulate GBM paths

        Parameters:
        -----------
        T : float
            Time horizon (in years)
        n_steps : int
            Number of time steps
        n_paths : int
            Number of paths to simulate
        seed : int, optional
            Random seed for reproducibility

        Returns:
        --------
        np.ndarray
            Simulated paths (n_steps+1, n_paths)
        """
        if seed is not None:
            np.random.seed(seed)

        dt = T / n_steps
        paths = np.zeros((n_steps + 1, n_paths))
        paths[0] = self.S0

        # Generate random shocks
        dW = np.random.normal(0, np.sqrt(dt), size=(n_steps, n_paths))

        # Simulate paths using exact solution
        for t in range(1, n_steps + 1):
            paths[t] = paths[t-1] * np.exp(
                (self.mu - 0.5 * self.sigma**2) * dt +
                self.sigma * dW[t-1]
            )

        logger.info(f"Simulated {n_paths} GBM paths over {T} years")
        return paths

    @staticmethod
    def estimate_parameters(prices: pd.Series, dt: float = 1/252) -> Tuple[float, float]:
        """
        Estimate GBM parameters from data using MLE

        Parameters:
        -----------
        prices : pd.Series
            Historical price series
        dt : float
            Time step (default: 1/252 for daily data)

        Returns:
        --------
        tuple
            (mu, sigma) estimated parameters
        """
        log_returns = np.log(prices / prices.shift(1)).dropna()

        sigma = log_returns.std() / np.sqrt(dt)
        mu = log_returns.mean() / dt + 0.5 * sigma**2

        logger.info(f"Estimated GBM parameters: μ={mu:.4f}, σ={sigma:.4f}")
        return mu, sigma


class OrnsteinUhlenbeck:
    """
    Ornstein-Uhlenbeck (Mean-Reverting) Process

    dX_t = κ(θ - X_t)dt + σ dW_t

    Where:
    - X_t: process value at time t
    - κ: mean reversion speed
    - θ: long-term mean
    - σ: volatility
    - W_t: Wiener process
    """

    def __init__(self, kappa: float, theta: float, sigma: float, X0: float):
        """
        Parameters:
        -----------
        kappa : float
            Mean reversion speed
        theta : float
            Long-term mean
        sigma : float
            Volatility
        X0 : float
            Initial value
        """
        self.kappa = kappa
        self.theta = theta
        self.sigma = sigma
        self.X0 = X0
        logger.info(f"OU process initialized: κ={kappa:.4f}, θ={theta:.4f}, σ={sigma:.4f}")

    def simulate(
        self,
        T: float,
        n_steps: int,
        n_paths: int = 1,
        seed: Optional[int] = None
    ) -> np.ndarray:
        """
        Simulate OU paths using Euler-Maruyama discretization

        Parameters same as GBM.simulate
        """
        if seed is not None:
            np.random.seed(seed)

        dt = T / n_steps
        paths = np.zeros((n_steps + 1, n_paths))
        paths[0] = self.X0

        dW = np.random.normal(0, np.sqrt(dt), size=(n_steps, n_paths))

        for t in range(1, n_steps + 1):
            paths[t] = (
                paths[t-1] +
                self.kappa * (self.theta - paths[t-1]) * dt +
                self.sigma * dW[t-1]
            )

        logger.info(f"Simulated {n_paths} OU paths over {T} years")
        return paths

    @staticmethod
    def estimate_parameters(series: pd.Series, dt: float = 1/252) -> Tuple[float, float, float]:
        """
        Estimate OU parameters from data using least squares

        Parameters:
        -----------
        series : pd.Series
            Historical time series
        dt : float
            Time step

        Returns:
        --------
        tuple
            (kappa, theta, sigma) estimated parameters
        """
        X = series.values[:-1]
        Y = series.values[1:]

        # OLS regression: Y = a + b*X + noise
        X_mean = X.mean()
        Y_mean = Y.mean()

        b = np.sum((X - X_mean) * (Y - Y_mean)) / np.sum((X - X_mean)**2)
        a = Y_mean - b * X_mean

        # Convert to OU parameters
        kappa = -np.log(b) / dt
        theta = a / (1 - b)

        # Estimate sigma from residuals
        residuals = Y - (a + b * X)
        sigma = np.std(residuals) / np.sqrt(dt)

        logger.info(f"Estimated OU parameters: κ={kappa:.4f}, θ={theta:.4f}, σ={sigma:.4f}")
        return kappa, theta, sigma


class SchwartzOneFactorModel:
    """
    Schwartz (1997) One-Factor Model
    Log price follows OU process:

    d(ln S_t) = κ(μ - ln S_t)dt + σ dW_t
    """

    def __init__(self, kappa: float, mu: float, sigma: float, S0: float):
        """
        Parameters:
        -----------
        kappa : float
            Mean reversion speed
        mu : float
            Long-term mean of log price
        sigma : float
            Volatility
        S0 : float
            Initial spot price
        """
        self.kappa = kappa
        self.mu = mu
        self.sigma = sigma
        self.S0 = S0
        self.log_S0 = np.log(S0)
        logger.info(f"Schwartz 1F initialized: κ={kappa:.4f}, μ={mu:.4f}, σ={sigma:.4f}")

    def simulate(
        self,
        T: float,
        n_steps: int,
        n_paths: int = 1,
        seed: Optional[int] = None
    ) -> np.ndarray:
        """
        Simulate price paths

        Returns prices (not log prices)
        """
        if seed is not None:
            np.random.seed(seed)

        dt = T / n_steps
        log_paths = np.zeros((n_steps + 1, n_paths))
        log_paths[0] = self.log_S0

        dW = np.random.normal(0, np.sqrt(dt), size=(n_steps, n_paths))

        for t in range(1, n_steps + 1):
            log_paths[t] = (
                log_paths[t-1] +
                self.kappa * (self.mu - log_paths[t-1]) * dt +
                self.sigma * dW[t-1]
            )

        paths = np.exp(log_paths)
        logger.info(f"Simulated {n_paths} Schwartz 1F paths")
        return paths

    def futures_price(
        self,
        S_t: float,
        tau: float
    ) -> float:
        """
        Calculate futures price with maturity τ

        Parameters:
        -----------
        S_t : float
            Current spot price
        tau : float
            Time to maturity

        Returns:
        --------
        float
            Futures price
        """
        log_S_t = np.log(S_t)

        A = (self.mu * (1 - np.exp(-self.kappa * tau)) / self.kappa +
             self.sigma**2 * (1 - np.exp(-2 * self.kappa * tau)) / (4 * self.kappa))

        B = np.exp(-self.kappa * tau)

        F_t = np.exp(A + B * log_S_t)
        return F_t


class MertonJumpDiffusion:
    """
    Merton Jump-Diffusion Model

    dS_t = μ S_t dt + σ S_t dW_t + S_t dJ_t

    Where J_t is a compound Poisson process with:
    - λ: jump intensity (jumps per year)
    - Jump size ~ N(μ_J, σ_J^2)
    """

    def __init__(
        self,
        mu: float,
        sigma: float,
        lambda_jump: float,
        mu_jump: float,
        sigma_jump: float,
        S0: float
    ):
        """
        Parameters:
        -----------
        mu : float
            Drift (continuous part)
        sigma : float
            Diffusion volatility
        lambda_jump : float
            Jump intensity (expected number of jumps per year)
        mu_jump : float
            Mean of log jump size
        sigma_jump : float
            Std dev of log jump size
        S0 : float
            Initial price
        """
        self.mu = mu
        self.sigma = sigma
        self.lambda_jump = lambda_jump
        self.mu_jump = mu_jump
        self.sigma_jump = sigma_jump
        self.S0 = S0

        logger.info(f"Merton JD initialized: μ={mu:.4f}, σ={sigma:.4f}, "
                   f"λ={lambda_jump:.4f}, μ_J={mu_jump:.4f}, σ_J={sigma_jump:.4f}")

    def simulate(
        self,
        T: float,
        n_steps: int,
        n_paths: int = 1,
        seed: Optional[int] = None
    ) -> np.ndarray:
        """
        Simulate jump-diffusion paths
        """
        if seed is not None:
            np.random.seed(seed)

        dt = T / n_steps
        paths = np.zeros((n_steps + 1, n_paths))
        paths[0] = self.S0

        # Diffusion component
        dW = np.random.normal(0, np.sqrt(dt), size=(n_steps, n_paths))

        # Jump component
        for path_idx in range(n_paths):
            for t in range(1, n_steps + 1):
                # Continuous part
                S = paths[t-1, path_idx]

                # Check for jump
                if np.random.random() < self.lambda_jump * dt:
                    # Jump occurs
                    jump_size = np.exp(
                        np.random.normal(self.mu_jump, self.sigma_jump)
                    )
                    S = S * jump_size

                # Diffusion
                S = S * np.exp(
                    (self.mu - 0.5 * self.sigma**2) * dt +
                    self.sigma * dW[t-1, path_idx]
                )

                paths[t, path_idx] = S

        logger.info(f"Simulated {n_paths} jump-diffusion paths")
        return paths


class TwoFactorModel:
    """
    Gibson-Schwartz Two-Factor Model

    d(ln S_t) = (μ - δ_t)dt + σ_S dW_S
    dδ_t = κ(α - δ_t)dt + σ_δ dW_δ

    Where:
    - S_t: spot price
    - δ_t: convenience yield
    - dW_S, dW_δ: correlated Brownian motions with correlation ρ
    """

    def __init__(
        self,
        mu: float,
        kappa: float,
        alpha: float,
        sigma_S: float,
        sigma_delta: float,
        rho: float,
        S0: float,
        delta0: float
    ):
        """
        Parameters:
        -----------
        mu : float
            Drift of log spot price
        kappa : float
            Mean reversion speed of convenience yield
        alpha : float
            Long-term mean of convenience yield
        sigma_S : float
            Volatility of spot price
        sigma_delta : float
            Volatility of convenience yield
        rho : float
            Correlation between the two Brownian motions
        S0 : float
            Initial spot price
        delta0 : float
            Initial convenience yield
        """
        self.mu = mu
        self.kappa = kappa
        self.alpha = alpha
        self.sigma_S = sigma_S
        self.sigma_delta = sigma_delta
        self.rho = rho
        self.S0 = S0
        self.delta0 = delta0

        logger.info(f"Gibson-Schwartz 2F initialized")

    def simulate(
        self,
        T: float,
        n_steps: int,
        n_paths: int = 1,
        seed: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Simulate both spot price and convenience yield paths

        Returns:
        --------
        tuple
            (spot_paths, convenience_yield_paths)
        """
        if seed is not None:
            np.random.seed(seed)

        dt = T / n_steps

        log_S_paths = np.zeros((n_steps + 1, n_paths))
        delta_paths = np.zeros((n_steps + 1, n_paths))

        log_S_paths[0] = np.log(self.S0)
        delta_paths[0] = self.delta0

        # Generate correlated Brownian motions
        for path_idx in range(n_paths):
            for t in range(1, n_steps + 1):
                # Independent normal random variables
                Z1 = np.random.normal(0, 1)
                Z2 = np.random.normal(0, 1)

                # Create correlated Brownian increments
                dW_S = Z1 * np.sqrt(dt)
                dW_delta = (self.rho * Z1 + np.sqrt(1 - self.rho**2) * Z2) * np.sqrt(dt)

                # Update log spot price
                log_S_paths[t, path_idx] = (
                    log_S_paths[t-1, path_idx] +
                    (self.mu - delta_paths[t-1, path_idx]) * dt +
                    self.sigma_S * dW_S
                )

                # Update convenience yield
                delta_paths[t, path_idx] = (
                    delta_paths[t-1, path_idx] +
                    self.kappa * (self.alpha - delta_paths[t-1, path_idx]) * dt +
                    self.sigma_delta * dW_delta
                )

        spot_paths = np.exp(log_S_paths)
        logger.info(f"Simulated {n_paths} two-factor paths")

        return spot_paths, delta_paths


def calibrate_model_to_data(
    prices: pd.Series,
    model_type: str = 'gbm',
    dt: float = 1/252
) -> Dict:
    """
    Calibrate stochastic model to historical data

    Parameters:
    -----------
    prices : pd.Series
        Historical price data
    model_type : str
        Model to calibrate: 'gbm', 'ou', 'schwartz'
    dt : float
        Time step

    Returns:
    --------
    dict
        Calibrated parameters and model object
    """
    if model_type == 'gbm':
        mu, sigma = GeometricBrownianMotion.estimate_parameters(prices, dt)
        model = GeometricBrownianMotion(mu, sigma, prices.iloc[-1])
        params = {'mu': mu, 'sigma': sigma, 'S0': prices.iloc[-1]}

    elif model_type == 'ou':
        log_prices = np.log(prices)
        kappa, theta, sigma = OrnsteinUhlenbeck.estimate_parameters(log_prices, dt)
        model = OrnsteinUhlenbeck(kappa, theta, sigma, log_prices.iloc[-1])
        params = {'kappa': kappa, 'theta': theta, 'sigma': sigma, 'X0': log_prices.iloc[-1]}

    elif model_type == 'schwartz':
        log_prices = np.log(prices)
        kappa, mu, sigma = OrnsteinUhlenbeck.estimate_parameters(log_prices, dt)
        model = SchwartzOneFactorModel(kappa, mu, sigma, prices.iloc[-1])
        params = {'kappa': kappa, 'mu': mu, 'sigma': sigma, 'S0': prices.iloc[-1]}

    else:
        raise ValueError(f"Unknown model type: {model_type}")

    logger.info(f"Calibrated {model_type} model to data")
    return {'model': model, 'parameters': params}
