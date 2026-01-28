"""
Poisson/Maher model for football match prediction.

Based on:
Maher, M.J. (1982). Modelling association football scores.
Statistica Neerlandica, 36(3), 109-118.

The model assumes goals are independently Poisson distributed:
- Home goals ~ Poisson(λ_home) where log(λ_home) = μ + home_adv + attack_home - defense_away
- Away goals ~ Poisson(λ_away) where log(λ_away) = μ + attack_away - defense_home

Parameters are estimated via maximum likelihood with constraints:
- sum(attack) = 0
- sum(defense) = 0
"""

from typing import List, Dict, Tuple, Optional, Any
import numpy as np
from scipy.optimize import minimize
from scipy.special import factorial as scipy_factorial
from functools import lru_cache

from .base import BaseMatchPredictor, MatchPrediction
from ..data_loading import Match
from ..features import MatchFeatures


def poisson_pmf(k: int, lam: float) -> float:
    """Poisson probability mass function."""
    if lam <= 0:
        return 1.0 if k == 0 else 0.0
    return np.exp(-lam) * (lam ** k) / scipy_factorial(k)


def poisson_log_pmf(k: int, lam: float) -> float:
    """Log of Poisson PMF for numerical stability."""
    if lam <= 0:
        return 0.0 if k == 0 else -np.inf
    return -lam + k * np.log(lam) - np.sum(np.log(np.arange(1, k + 1))) if k > 0 else -lam


class PoissonMaherModel(BaseMatchPredictor):
    """
    Independent Poisson model for football scores (Maher 1982).

    Each team has an attack strength and defense strength parameter.
    Goals are modeled as independent Poisson random variables.
    """

    def __init__(
        self,
        name: str = "poisson_maher",
        max_goals: int = 8,
        regularization: float = 0.001
    ):
        """
        Initialize the Poisson model.

        Args:
            name: Model name
            max_goals: Maximum goals to consider in probability matrix
            regularization: L2 regularization strength
        """
        super().__init__(name)
        self.max_goals = max_goals
        self.regularization = regularization

        # Model parameters
        self.intercept: float = 0.0  # μ (baseline log-goals)
        self.home_advantage: float = 0.0
        self.attack: Dict[str, float] = {}
        self.defense: Dict[str, float] = {}

        # Team index mapping
        self.team_to_idx: Dict[str, int] = {}
        self.idx_to_team: Dict[int, str] = {}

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
        """Pack parameters into a single array."""
        n_teams = len(self.teams)
        params = np.zeros(2 + 2 * n_teams)

        params[0] = self.intercept
        params[1] = self.home_advantage

        for team, idx in self.team_to_idx.items():
            params[2 + idx] = self.attack.get(team, 0.0)
            params[2 + n_teams + idx] = self.defense.get(team, 0.0)

        return params

    def _unpack_params(self, params: np.ndarray):
        """Unpack parameters from array."""
        n_teams = len(self.teams)

        self.intercept = params[0]
        self.home_advantage = params[1]

        for idx, team in self.idx_to_team.items():
            self.attack[team] = params[2 + idx]
            self.defense[team] = params[2 + n_teams + idx]

    def _negative_log_likelihood(
        self,
        params: np.ndarray,
        home_idx: np.ndarray,
        away_idx: np.ndarray,
        home_goals: np.ndarray,
        away_goals: np.ndarray
    ) -> float:
        """
        Compute negative log-likelihood.

        Args:
            params: Parameter array
            home_idx: Array of home team indices
            away_idx: Array of away team indices
            home_goals: Array of home goals
            away_goals: Array of away goals

        Returns:
            Negative log-likelihood value
        """
        n_teams = len(self.teams)
        n_matches = len(home_goals)

        intercept = params[0]
        home_adv = params[1]
        attack = params[2:2 + n_teams]
        defense = params[2 + n_teams:2 + 2 * n_teams]

        # Calculate lambda for each match
        log_lambda_home = intercept + home_adv + attack[home_idx] - defense[away_idx]
        log_lambda_away = intercept + attack[away_idx] - defense[home_idx]

        # Clip to prevent overflow
        log_lambda_home = np.clip(log_lambda_home, -5, 3)
        log_lambda_away = np.clip(log_lambda_away, -5, 3)

        lambda_home = np.exp(log_lambda_home)
        lambda_away = np.exp(log_lambda_away)

        # Poisson log-likelihood
        # log P(k|λ) = -λ + k*log(λ) - log(k!)
        ll_home = -lambda_home + home_goals * log_lambda_home
        ll_away = -lambda_away + away_goals * log_lambda_away

        # Subtract log(k!) - use stirling approximation for large k
        for i in range(n_matches):
            if home_goals[i] > 0:
                ll_home[i] -= np.sum(np.log(np.arange(1, home_goals[i] + 1)))
            if away_goals[i] > 0:
                ll_away[i] -= np.sum(np.log(np.arange(1, away_goals[i] + 1)))

        total_ll = np.sum(ll_home) + np.sum(ll_away)

        # L2 regularization on attack and defense parameters
        reg_penalty = self.regularization * (
            np.sum(attack ** 2) + np.sum(defense ** 2)
        )

        return -total_ll + reg_penalty

    def _constraint_attack(self, params: np.ndarray) -> float:
        """Constraint: sum of attack = 0."""
        n_teams = len(self.teams)
        attack = params[2:2 + n_teams]
        return np.sum(attack)

    def _constraint_defense(self, params: np.ndarray) -> float:
        """Constraint: sum of defense = 0."""
        n_teams = len(self.teams)
        defense = params[2 + n_teams:2 + 2 * n_teams]
        return np.sum(defense)

    def fit(self, matches: List[Match], **kwargs) -> 'PoissonMaherModel':
        """
        Fit the Poisson model using maximum likelihood.

        Args:
            matches: List of completed matches

        Returns:
            Self for chaining
        """
        # Filter to completed matches only
        completed = [m for m in matches if not m.is_fixture]

        if len(completed) < 10:
            raise ValueError("Need at least 10 matches to fit model")

        # Build team index
        self._build_team_index(completed)
        n_teams = len(self.teams)

        # Prepare data arrays
        home_idx = np.array([self.team_to_idx[m.home_team] for m in completed])
        away_idx = np.array([self.team_to_idx[m.away_team] for m in completed])
        home_goals = np.array([m.home_goals for m in completed])
        away_goals = np.array([m.away_goals for m in completed])

        # Initial parameters
        avg_goals = (np.mean(home_goals) + np.mean(away_goals)) / 2
        x0 = np.zeros(2 + 2 * n_teams)
        x0[0] = np.log(avg_goals)  # intercept
        x0[1] = 0.2  # home advantage

        # Constraints
        constraints = [
            {'type': 'eq', 'fun': self._constraint_attack},
            {'type': 'eq', 'fun': self._constraint_defense},
        ]

        # Optimize
        result = minimize(
            self._negative_log_likelihood,
            x0,
            args=(home_idx, away_idx, home_goals, away_goals),
            method='SLSQP',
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

        return self

    def _get_lambda(self, home_team: str, away_team: str) -> Tuple[float, float]:
        """
        Get expected goals for a match.

        Args:
            home_team: Home team name
            away_team: Away team name

        Returns:
            (lambda_home, lambda_away)
        """
        # Use average strength for unknown teams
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
        """Predict expected goals for a match."""
        return self._get_lambda(match.home_team, match.away_team)

    def compute_score_matrix(
        self,
        lambda_home: float,
        lambda_away: float
    ) -> np.ndarray:
        """
        Compute probability matrix for all scorelines.

        Args:
            lambda_home: Expected home goals
            lambda_away: Expected away goals

        Returns:
            Matrix of shape (max_goals+1, max_goals+1) with P(home=i, away=j)
        """
        n = self.max_goals + 1
        matrix = np.zeros((n, n))

        for i in range(n):
            for j in range(n):
                matrix[i, j] = poisson_pmf(i, lambda_home) * poisson_pmf(j, lambda_away)

        # Normalize to ensure probabilities sum to 1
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

        # Normalize
        total = prob_home + prob_draw + prob_away
        return np.array([prob_home / total, prob_draw / total, prob_away / total])

    def predict_exact_score(
        self,
        match: Match,
        top_n: int = 5
    ) -> List[Tuple[Tuple[int, int], float]]:
        """
        Predict most likely exact scores.

        Args:
            match: Match to predict
            top_n: Number of top scores to return

        Returns:
            List of ((home_goals, away_goals), probability) tuples
        """
        lambda_home, lambda_away = self._get_lambda(match.home_team, match.away_team)
        score_matrix = self.compute_score_matrix(lambda_home, lambda_away)

        # Flatten and get top scores
        scores = []
        for i in range(self.max_goals + 1):
            for j in range(self.max_goals + 1):
                scores.append(((i, j), score_matrix[i, j]))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_n]

    def get_team_strengths(self) -> Dict[str, Dict[str, float]]:
        """
        Get all team attack and defense strengths.

        Returns:
            Dictionary with 'attack' and 'defense' sub-dicts
        """
        return {
            'attack': dict(self.attack),
            'defense': dict(self.defense),
            'home_advantage': self.home_advantage,
            'intercept': self.intercept,
        }

    def get_params(self) -> Dict[str, Any]:
        """Get model parameters."""
        return {
            'name': self.name,
            'max_goals': self.max_goals,
            'regularization': self.regularization,
            'intercept': self.intercept,
            'home_advantage': self.home_advantage,
            'n_teams': len(self.teams),
        }
