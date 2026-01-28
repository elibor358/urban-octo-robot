"""
Elo-based logistic regression model for football prediction.

Based on:
Hvattum, L.M. & Arntzen, H. (2010). Using ELO ratings for match result
prediction in association football. International Journal of Forecasting,
26(3), 460-470.

The model:
1. Maintains Elo ratings for each team
2. Uses Elo difference + home advantage as features
3. Applies multinomial logistic regression for 1X2 probabilities
"""

from datetime import date
from typing import List, Dict, Tuple, Optional, Any
import numpy as np
from collections import defaultdict

from .base import BaseMatchPredictor, MatchPrediction
from ..data_loading import Match
from ..features import MatchFeatures, EloRatingSystem


def softmax(x: np.ndarray) -> np.ndarray:
    """Compute softmax probabilities."""
    exp_x = np.exp(x - np.max(x))  # Subtract max for numerical stability
    return exp_x / exp_x.sum()


class MultinomialLogit:
    """
    Simple multinomial logistic regression for 3 classes.

    Uses gradient descent for optimization.
    """

    def __init__(
        self,
        n_features: int,
        n_classes: int = 3,
        learning_rate: float = 0.01,
        regularization: float = 0.001,
        max_iter: int = 1000,
        tol: float = 1e-6
    ):
        """
        Initialize logit model.

        Args:
            n_features: Number of input features
            n_classes: Number of output classes
            learning_rate: Learning rate for gradient descent
            regularization: L2 regularization strength
            max_iter: Maximum iterations
            tol: Convergence tolerance
        """
        self.n_features = n_features
        self.n_classes = n_classes
        self.learning_rate = learning_rate
        self.regularization = regularization
        self.max_iter = max_iter
        self.tol = tol

        # Initialize weights (n_features x n_classes)
        self.weights = np.zeros((n_features, n_classes))
        self.bias = np.zeros(n_classes)

    def _forward(self, X: np.ndarray) -> np.ndarray:
        """Compute class probabilities."""
        logits = X @ self.weights + self.bias
        return np.array([softmax(l) for l in logits])

    def _cross_entropy_loss(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Compute cross-entropy loss."""
        n = len(y_true)
        # One-hot encode if needed
        if y_true.ndim == 1:
            y_onehot = np.zeros((n, self.n_classes))
            y_onehot[np.arange(n), y_true.astype(int)] = 1
        else:
            y_onehot = y_true

        # Clip predictions to avoid log(0)
        y_pred = np.clip(y_pred, 1e-10, 1 - 1e-10)

        # Cross-entropy
        loss = -np.sum(y_onehot * np.log(y_pred)) / n

        # L2 regularization
        loss += self.regularization * np.sum(self.weights ** 2) / 2

        return loss

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'MultinomialLogit':
        """
        Fit the model using gradient descent.

        Args:
            X: Feature matrix (n_samples, n_features)
            y: Labels (n_samples,) with values 0, 1, 2

        Returns:
            Self for chaining
        """
        n_samples = X.shape[0]

        # One-hot encode labels
        y_onehot = np.zeros((n_samples, self.n_classes))
        y_onehot[np.arange(n_samples), y.astype(int)] = 1

        prev_loss = float('inf')

        for iteration in range(self.max_iter):
            # Forward pass
            probs = self._forward(X)

            # Compute loss
            loss = self._cross_entropy_loss(y, probs)

            # Check convergence
            if abs(prev_loss - loss) < self.tol:
                break
            prev_loss = loss

            # Gradient
            error = probs - y_onehot  # (n_samples, n_classes)
            grad_w = X.T @ error / n_samples + self.regularization * self.weights
            grad_b = np.mean(error, axis=0)

            # Update weights
            self.weights -= self.learning_rate * grad_w
            self.bias -= self.learning_rate * grad_b

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities.

        Args:
            X: Feature matrix

        Returns:
            Probabilities (n_samples, n_classes)
        """
        return self._forward(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels."""
        probs = self.predict_proba(X)
        return np.argmax(probs, axis=1)


class EloLogitModel(BaseMatchPredictor):
    """
    Elo rating system with multinomial logistic regression.

    Maintains Elo ratings and uses them as features for
    a logistic regression model predicting match outcomes.
    """

    def __init__(
        self,
        name: str = "elo_logit",
        initial_elo: float = 1500.0,
        k_factor: float = 20.0,
        home_advantage_elo: float = 100.0,
        learning_rate: float = 0.01,
        regularization: float = 0.001
    ):
        """
        Initialize Elo-Logit model.

        Args:
            name: Model name
            initial_elo: Starting Elo for new teams
            k_factor: K-factor for Elo updates
            home_advantage_elo: Elo points for home advantage
            learning_rate: Learning rate for logistic regression
            regularization: L2 regularization strength
        """
        super().__init__(name)

        # Elo parameters
        self.initial_elo = initial_elo
        self.k_factor = k_factor
        self.home_advantage_elo = home_advantage_elo

        # Logistic regression parameters
        self.learning_rate = learning_rate
        self.regularization = regularization

        # Elo ratings
        self.elo_ratings: Dict[str, float] = {}
        self.elo_history: Dict[str, List[Tuple[date, float]]] = defaultdict(list)

        # Logistic regression model
        self.logit_model: Optional[MultinomialLogit] = None

        # Feature statistics for normalization
        self.feature_mean: np.ndarray = None
        self.feature_std: np.ndarray = None

    def _get_elo(self, team: str) -> float:
        """Get current Elo rating for a team."""
        if team not in self.elo_ratings:
            self.elo_ratings[team] = self.initial_elo
        return self.elo_ratings[team]

    def _expected_score(self, elo_home: float, elo_away: float) -> float:
        """Calculate expected score for home team."""
        return 1 / (1 + 10 ** (-(elo_home - elo_away) / 400))

    def _update_elo(
        self,
        home_team: str,
        away_team: str,
        home_goals: int,
        away_goals: int,
        match_date: date = None
    ):
        """Update Elo ratings after a match."""
        home_elo = self._get_elo(home_team)
        away_elo = self._get_elo(away_team)

        # Expected scores (with home advantage)
        exp_home = self._expected_score(
            home_elo + self.home_advantage_elo,
            away_elo
        )
        exp_away = 1 - exp_home

        # Actual scores
        if home_goals > away_goals:
            actual_home = 1.0
            actual_away = 0.0
            goal_diff = home_goals - away_goals
        elif home_goals < away_goals:
            actual_home = 0.0
            actual_away = 1.0
            goal_diff = away_goals - home_goals
        else:
            actual_home = 0.5
            actual_away = 0.5
            goal_diff = 0

        # Goal difference multiplier
        if goal_diff <= 1:
            multiplier = 1.0
        elif goal_diff == 2:
            multiplier = 1.5
        else:
            multiplier = (11 + goal_diff) / 8

        # Update ratings
        k_effective = self.k_factor * multiplier
        self.elo_ratings[home_team] = home_elo + k_effective * (actual_home - exp_home)
        self.elo_ratings[away_team] = away_elo + k_effective * (actual_away - exp_away)

        # Record history
        if match_date:
            self.elo_history[home_team].append((match_date, self.elo_ratings[home_team]))
            self.elo_history[away_team].append((match_date, self.elo_ratings[away_team]))

    def _extract_features(self, match: Match, use_current: bool = True) -> np.ndarray:
        """
        Extract features for a match.

        Features:
        - Elo difference (home - away + home_advantage)
        - Home Elo (normalized)
        - Away Elo (normalized)
        - Home advantage indicator (always 1)

        Args:
            match: Match to extract features for
            use_current: Use current Elo or historical

        Returns:
            Feature vector
        """
        if use_current:
            home_elo = self._get_elo(match.home_team)
            away_elo = self._get_elo(match.away_team)
        else:
            # Get historical Elo before match date
            home_history = [
                (d, e) for d, e in self.elo_history[match.home_team]
                if d < match.date
            ]
            away_history = [
                (d, e) for d, e in self.elo_history[match.away_team]
                if d < match.date
            ]
            home_elo = home_history[-1][1] if home_history else self.initial_elo
            away_elo = away_history[-1][1] if away_history else self.initial_elo

        # Features
        elo_diff = home_elo - away_elo + self.home_advantage_elo
        return np.array([elo_diff, home_elo, away_elo, 1.0])

    def _normalize_features(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        """Normalize features."""
        if fit:
            self.feature_mean = np.mean(X, axis=0)
            self.feature_std = np.std(X, axis=0) + 1e-8

        return (X - self.feature_mean) / self.feature_std

    def fit(self, matches: List[Match], **kwargs) -> 'EloLogitModel':
        """
        Fit the Elo-Logit model.

        Two-phase training:
        1. Build Elo ratings by processing matches chronologically
        2. Train logistic regression on Elo features

        Args:
            matches: List of completed matches

        Returns:
            Self for chaining
        """
        # Filter to completed matches
        completed = [m for m in matches if not m.is_fixture]

        if len(completed) < 10:
            raise ValueError("Need at least 10 matches to fit model")

        # Sort by date
        sorted_matches = sorted(completed, key=lambda m: m.date)

        # Build teams list
        teams = set()
        for m in sorted_matches:
            teams.add(m.home_team)
            teams.add(m.away_team)
        self.teams = sorted(teams)

        # Phase 1: Build Elo ratings (first pass)
        # Use first half of data to build initial ratings
        warmup_matches = sorted_matches[:len(sorted_matches) // 2]
        for match in warmup_matches:
            self._update_elo(
                match.home_team,
                match.away_team,
                match.home_goals,
                match.away_goals,
                match.date
            )

        # Phase 2: Collect training data (second half of matches)
        train_matches = sorted_matches[len(sorted_matches) // 2:]
        X_list = []
        y_list = []

        for match in train_matches:
            # Extract features BEFORE updating Elo
            features = self._extract_features(match, use_current=True)
            X_list.append(features)
            y_list.append(match.result_idx)

            # Update Elo after recording features
            self._update_elo(
                match.home_team,
                match.away_team,
                match.home_goals,
                match.away_goals,
                match.date
            )

        X = np.array(X_list)
        y = np.array(y_list)

        # Normalize features
        X_norm = self._normalize_features(X, fit=True)

        # Train logistic regression
        self.logit_model = MultinomialLogit(
            n_features=X_norm.shape[1],
            n_classes=3,
            learning_rate=self.learning_rate,
            regularization=self.regularization,
            max_iter=2000
        )
        self.logit_model.fit(X_norm, y)

        self.is_fitted = True

        print(f"Fitted {self.name} on {len(completed)} matches, {len(self.teams)} teams")
        print(f"  Elo range: {min(self.elo_ratings.values()):.0f} - {max(self.elo_ratings.values()):.0f}")
        print(f"  Home advantage (Elo): {self.home_advantage_elo}")

        return self

    def predict_proba(self, match: Match, features: MatchFeatures = None) -> np.ndarray:
        """
        Predict match outcome probabilities.

        Args:
            match: Match to predict
            features: Pre-computed features (optional)

        Returns:
            Array [P(Home), P(Draw), P(Away)]
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted")

        # Extract features
        X = self._extract_features(match, use_current=True).reshape(1, -1)
        X_norm = self._normalize_features(X)

        # Predict
        probs = self.logit_model.predict_proba(X_norm)[0]

        return probs

    def predict_goals(self, match: Match, features: MatchFeatures = None) -> Tuple[float, float]:
        """
        Estimate expected goals based on Elo.

        Uses a simple mapping from Elo difference to expected goals.
        """
        home_elo = self._get_elo(match.home_team)
        away_elo = self._get_elo(match.away_team)

        # Elo difference with home advantage
        elo_diff = home_elo - away_elo + self.home_advantage_elo

        # Convert Elo difference to expected goals
        # This is a heuristic based on typical goal distributions
        base_goals = 1.35  # Average goals per team
        elo_effect = elo_diff / 400  # Normalize Elo effect

        lambda_home = base_goals * (1 + 0.15 * elo_effect)
        lambda_away = base_goals * (1 - 0.15 * elo_effect)

        # Clip to reasonable range
        lambda_home = np.clip(lambda_home, 0.5, 3.5)
        lambda_away = np.clip(lambda_away, 0.5, 3.5)

        return lambda_home, lambda_away

    def get_team_ratings(self) -> Dict[str, float]:
        """Get all team Elo ratings."""
        return dict(self.elo_ratings)

    def get_top_teams(self, n: int = 10) -> List[Tuple[str, float]]:
        """Get top N teams by Elo rating."""
        sorted_teams = sorted(
            self.elo_ratings.items(),
            key=lambda x: x[1],
            reverse=True
        )
        return sorted_teams[:n]

    def get_params(self) -> Dict[str, Any]:
        """Get model parameters."""
        return {
            'name': self.name,
            'initial_elo': self.initial_elo,
            'k_factor': self.k_factor,
            'home_advantage_elo': self.home_advantage_elo,
            'learning_rate': self.learning_rate,
            'regularization': self.regularization,
            'n_teams': len(self.teams),
        }
