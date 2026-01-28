"""
Dixon-Coles model for football match prediction.

Based on:
Dixon, M.J. & Coles, S.G. (1997). Modelling Association Football Scores
and Inefficiencies in the Football Betting Market.
Journal of the Royal Statistical Society: Series C, 46(2), 265-280.

Key improvements over basic Poisson:
1. Correlation adjustment (rho) for low-scoring matches
2. Time-decay weighting to give more weight to recent matches
"""

from datetime import date
from typing import List, Dict, Tuple, Optional, Any
import numpy as np
from scipy.optimize import minimize
from scipy.special import factorial as scipy_factorial

from .base import BaseMatchPredictor, MatchPrediction
from ..data_loading import Match
from ..features import MatchFeatures


def poisson_pmf(k: int, lam: float) -> float:
    """Poisson probability mass function."""
    if lam <= 0:
        lam = 0.001
    return np.exp(-lam) * (lam ** k) / scipy_factorial(k)


def tau(home_goals: int, away_goals: int, lambda_home: float, lambda_away: float, rho: float) -> float:
    """
    Dixon-Coles correlation adjustment factor.

    Adjusts probabilities for low-scoring outcomes (0-0, 1-0, 0-1, 1-1).

    Args:
        home_goals: Home team goals
        away_goals: Away team goals
        lambda_home: Expected home goals
        lambda_away: Expected away goals
        rho: Correlation parameter (typically negative)

    Returns:
        Multiplicative adjustment factor
    """
    if home_goals == 0 and away_goals == 0:
        return 1 - lambda_home * lambda_away * rho
    elif home_goals == 0 and away_goals == 1:
        return 1 + lambda_home * rho
    elif home_goals == 1 and away_goals == 0:
        return 1 + lambda_away * rho
    elif home_goals == 1 and away_goals == 1:
        return 1 - rho
    else:
        return 1.0


def time_decay_weight(match_date: date, reference_date: date, xi: float) -> float:
    """
    Calculate exponential time decay weight.

    Args:
        match_date: Date of the match
        reference_date: Reference date (typically today or prediction date)
        xi: Decay rate parameter (higher = faster decay)

    Returns:
        Weight in [0, 1]
    """
    days_ago = (reference_date - match_date).days
    if days_ago < 0:
        days_ago = 0
    return np.exp(-xi * days_ago / 365.0)  # Normalize by year


class DixonColesModel(BaseMatchPredictor):
    """
    Dixon-Coles model with correlation adjustment and time decay.

    Extends the basic Poisson model with:
    - Rho parameter for low-score correlation
    - Exponential time weighting for recent form
    """

    def __init__(
        self,
        name: str = "dixon_coles",
        max_goals: int = 8,
        xi: float = 0.0018,  # Time decay rate (~half weight after 1 year)
        regularization: float = 0.001
    ):
        """
        Initialize Dixon-Coles model.

        Args:
            name: Model name
            max_goals: Maximum goals to consider
            xi: Time decay parameter (higher = faster decay)
            regularization: L2 regularization strength
        """
        super().__init__(name)
        self.max_goals = max_goals
        self.xi = xi
        self.regularization = regularization

        # Model parameters
        self.intercept: float = 0.0
        self.home_advantage: float = 0.0
        self.rho: float = 0.0  # Correlation parameter
        self.attack: Dict[str, float] = {}
        self.defense: Dict[str, float] = {}

        # Team index mapping
        self.team_to_idx: Dict[str, int] = {}
        self.idx_to_team: Dict[int, str] = {}

        # Reference date for predictions
        self.reference_date: date = date.today()

    def _build_team_index(self, matches: List[Match]):
        """Build team index mapping."""
        teams = set()
        for match in matches:
            teams.add(match.home_team)
            teams.add(match.away_team)

        self.teams = sorted(teams)
        self.team_to_idx = {team: i for i, team in enumerate(self.teams)}
        self.idx_to_team = {i: team for team, i in self.team_to_idx.items()}

    def _pack_params(self) -> np.ndarray:
        """Pack parameters into array."""
        n_teams = len(self.teams)
        params = np.zeros(3 + 2 * n_teams)

        params[0] = self.intercept
        params[1] = self.home_advantage
        params[2] = self.rho

        for team, idx in self.team_to_idx.items():
            params[3 + idx] = self.attack.get(team, 0.0)
            params[3 + n_teams + idx] = self.defense.get(team, 0.0)

        return params

    def _unpack_params(self, params: np.ndarray):
        """Unpack parameters from array."""
        n_teams = len(self.teams)

        self.intercept = params[0]
        self.home_advantage = params[1]
        self.rho = params[2]

        for idx, team in self.idx_to_team.items():
            self.attack[team] = params[3 + idx]
            self.defense[team] = params[3 + n_teams + idx]

    def _negative_log_likelihood(
        self,
        params: np.ndarray,
        home_idx: np.ndarray,
        away_idx: np.ndarray,
        home_goals: np.ndarray,
        away_goals: np.ndarray,
        weights: np.ndarray
    ) -> float:
        """
        Compute weighted negative log-likelihood.

        Args:
            params: Parameter array
            home_idx: Home team indices
            away_idx: Away team indices
            home_goals: Home goals
            away_goals: Away goals
            weights: Time-decay weights

        Returns:
            Negative log-likelihood
        """
        n_teams = len(self.teams)
        n_matches = len(home_goals)

        intercept = params[0]
        home_adv = params[1]
        rho = params[2]
        attack = params[3:3 + n_teams]
        defense = params[3 + n_teams:3 + 2 * n_teams]

        # Calculate lambda for each match
        log_lambda_home = intercept + home_adv + attack[home_idx] - defense[away_idx]
        log_lambda_away = intercept + attack[away_idx] - defense[home_idx]

        # Clip to prevent overflow
        log_lambda_home = np.clip(log_lambda_home, -5, 3)
        log_lambda_away = np.clip(log_lambda_away, -5, 3)

        lambda_home = np.exp(log_lambda_home)
        lambda_away = np.exp(log_lambda_away)

        total_ll = 0.0

        for i in range(n_matches):
            hg = int(home_goals[i])
            ag = int(away_goals[i])
            lh = lambda_home[i]
            la = lambda_away[i]
            w = weights[i]

            # Basic Poisson probability
            p_home = poisson_pmf(hg, lh)
            p_away = poisson_pmf(ag, la)

            # Dixon-Coles adjustment
            tau_val = tau(hg, ag, lh, la, rho)

            # Joint probability
            p_joint = p_home * p_away * tau_val

            if p_joint > 0:
                total_ll += w * np.log(p_joint)
            else:
                total_ll += w * (-100)  # Penalty for zero probability

        # Regularization
        reg_penalty = self.regularization * (
            np.sum(attack ** 2) + np.sum(defense ** 2) + rho ** 2
        )

        return -total_ll + reg_penalty

    def _constraint_attack(self, params: np.ndarray) -> float:
        """Constraint: sum of attack = 0."""
        n_teams = len(self.teams)
        attack = params[3:3 + n_teams]
        return np.sum(attack)

    def _constraint_defense(self, params: np.ndarray) -> float:
        """Constraint: sum of defense = 0."""
        n_teams = len(self.teams)
        defense = params[3 + n_teams:3 + 2 * n_teams]
        return np.sum(defense)

    def fit(
        self,
        matches: List[Match],
        reference_date: date = None,
        **kwargs
    ) -> 'DixonColesModel':
        """
        Fit the Dixon-Coles model using weighted maximum likelihood.

        Args:
            matches: List of completed matches
            reference_date: Date for time decay calculation

        Returns:
            Self for chaining
        """
        # Filter to completed matches
        completed = [m for m in matches if not m.is_fixture]

        if len(completed) < 10:
            raise ValueError("Need at least 10 matches to fit model")

        # Set reference date
        self.reference_date = reference_date or date.today()

        # Build team index
        self._build_team_index(completed)
        n_teams = len(self.teams)

        # Prepare data arrays
        home_idx = np.array([self.team_to_idx[m.home_team] for m in completed])
        away_idx = np.array([self.team_to_idx[m.away_team] for m in completed])
        home_goals = np.array([m.home_goals for m in completed])
        away_goals = np.array([m.away_goals for m in completed])

        # Calculate time decay weights
        weights = np.array([
            time_decay_weight(m.date, self.reference_date, self.xi)
            for m in completed
        ])

        # Initial parameters
        avg_goals = (np.mean(home_goals) + np.mean(away_goals)) / 2
        x0 = np.zeros(3 + 2 * n_teams)
        x0[0] = np.log(avg_goals)  # intercept
        x0[1] = 0.2  # home advantage
        x0[2] = -0.05  # rho (typically slightly negative)

        # Bounds: rho should be between -1 and 1
        bounds = [(None, None)] * (3 + 2 * n_teams)
        bounds[2] = (-1.0, 1.0)  # rho

        # Constraints
        constraints = [
            {'type': 'eq', 'fun': self._constraint_attack},
            {'type': 'eq', 'fun': self._constraint_defense},
        ]

        # Optimize
        result = minimize(
            self._negative_log_likelihood,
            x0,
            args=(home_idx, away_idx, home_goals, away_goals, weights),
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'maxiter': 1000, 'ftol': 1e-8}
        )

        if not result.success:
            print(f"Warning: Optimization did not converge: {result.message}")

        # Unpack optimized parameters
        self._unpack_params(result.x)
        self.is_fitted = True

        print(f"Fitted {self.name} on {len(completed)} matches, {n_teams} teams")
        print(f"  Intercept (μ): {self.intercept:.4f}")
        print(f"  Home advantage: {self.home_advantage:.4f}")
        print(f"  Rho (correlation): {self.rho:.4f}")
        print(f"  Time decay (xi): {self.xi:.4f}")

        return self

    def _get_lambda(self, home_team: str, away_team: str) -> Tuple[float, float]:
        """Get expected goals for a match."""
        home_attack = self.attack.get(home_team, 0.0)
        home_defense = self.defense.get(home_team, 0.0)
        away_attack = self.attack.get(away_team, 0.0)
        away_defense = self.defense.get(away_team, 0.0)

        log_lambda_home = self.intercept + self.home_advantage + home_attack - away_defense
        log_lambda_away = self.intercept + away_attack - home_defense

        # Clip to reasonable range
        log_lambda_home = np.clip(log_lambda_home, -2, 2)
        log_lambda_away = np.clip(log_lambda_away, -2, 2)

        return np.exp(log_lambda_home), np.exp(log_lambda_away)

    def predict_goals(self, match: Match, features: MatchFeatures = None) -> Tuple[float, float]:
        """Predict expected goals."""
        return self._get_lambda(match.home_team, match.away_team)

    def compute_score_matrix(
        self,
        lambda_home: float,
        lambda_away: float,
        apply_dc_correction: bool = True
    ) -> np.ndarray:
        """
        Compute probability matrix for all scorelines.

        Args:
            lambda_home: Expected home goals
            lambda_away: Expected away goals
            apply_dc_correction: Whether to apply Dixon-Coles correlation

        Returns:
            Matrix of shape (max_goals+1, max_goals+1)
        """
        n = self.max_goals + 1
        matrix = np.zeros((n, n))

        for i in range(n):
            for j in range(n):
                p = poisson_pmf(i, lambda_home) * poisson_pmf(j, lambda_away)
                if apply_dc_correction:
                    p *= tau(i, j, lambda_home, lambda_away, self.rho)
                matrix[i, j] = p

        # Normalize
        matrix /= matrix.sum()

        return matrix

    def predict_proba(self, match: Match, features: MatchFeatures = None) -> np.ndarray:
        """
        Predict match outcome probabilities.

        Args:
            match: Match to predict
            features: Not used for this model

        Returns:
            Array [P(Home), P(Draw), P(Away)]
        """
        lambda_home, lambda_away = self._get_lambda(match.home_team, match.away_team)
        score_matrix = self.compute_score_matrix(lambda_home, lambda_away)

        # Sum probabilities for each outcome
        n = self.max_goals + 1
        prob_home = 0.0
        prob_draw = 0.0
        prob_away = 0.0

        for i in range(n):
            for j in range(n):
                if i > j:
                    prob_home += score_matrix[i, j]
                elif i == j:
                    prob_draw += score_matrix[i, j]
                else:
                    prob_away += score_matrix[i, j]

        total = prob_home + prob_draw + prob_away
        return np.array([prob_home / total, prob_draw / total, prob_away / total])

    def predict_exact_score(
        self,
        match: Match,
        top_n: int = 5
    ) -> List[Tuple[Tuple[int, int], float]]:
        """Predict most likely exact scores."""
        lambda_home, lambda_away = self._get_lambda(match.home_team, match.away_team)
        score_matrix = self.compute_score_matrix(lambda_home, lambda_away)

        scores = []
        for i in range(self.max_goals + 1):
            for j in range(self.max_goals + 1):
                scores.append(((i, j), score_matrix[i, j]))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_n]

    def get_team_strengths(self) -> Dict[str, Dict[str, float]]:
        """Get all team strengths."""
        return {
            'attack': dict(self.attack),
            'defense': dict(self.defense),
            'home_advantage': self.home_advantage,
            'intercept': self.intercept,
            'rho': self.rho,
        }

    def get_params(self) -> Dict[str, Any]:
        """Get model parameters."""
        return {
            'name': self.name,
            'max_goals': self.max_goals,
            'xi': self.xi,
            'regularization': self.regularization,
            'intercept': self.intercept,
            'home_advantage': self.home_advantage,
            'rho': self.rho,
            'n_teams': len(self.teams),
        }
