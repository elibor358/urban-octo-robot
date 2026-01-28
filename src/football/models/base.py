"""
Base class for football match prediction models.

Defines the interface that all prediction models must implement.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple, Any
import numpy as np
import pickle
from pathlib import Path

from ..data_loading import Match
from ..features import MatchFeatures


@dataclass
class MatchPrediction:
    """
    Prediction for a single match.

    Attributes:
        home_team: Home team name
        away_team: Away team name
        prob_home: Probability of home win
        prob_draw: Probability of draw
        prob_away: Probability of away win
        predicted_result: Most likely outcome ('H', 'D', 'A')
        lambda_home: Expected goals for home team
        lambda_away: Expected goals for away team
        confidence: Model confidence (optional)
        model_name: Name of model that made prediction
    """
    home_team: str
    away_team: str
    prob_home: float
    prob_draw: float
    prob_away: float
    predicted_result: str
    lambda_home: float = 1.5
    lambda_away: float = 1.2
    confidence: float = 0.0
    model_name: str = "base"

    def __post_init__(self):
        """Validate probabilities sum to 1."""
        total = self.prob_home + self.prob_draw + self.prob_away
        if abs(total - 1.0) > 0.01:
            # Normalize if not close to 1
            self.prob_home /= total
            self.prob_draw /= total
            self.prob_away /= total

    @property
    def probabilities(self) -> np.ndarray:
        """Get probabilities as array [P(H), P(D), P(A)]."""
        return np.array([self.prob_home, self.prob_draw, self.prob_away])

    @property
    def max_probability(self) -> float:
        """Get the probability of the predicted result."""
        return max(self.prob_home, self.prob_draw, self.prob_away)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'home_team': self.home_team,
            'away_team': self.away_team,
            'prob_home': round(self.prob_home, 4),
            'prob_draw': round(self.prob_draw, 4),
            'prob_away': round(self.prob_away, 4),
            'predicted_result': self.predicted_result,
            'lambda_home': round(self.lambda_home, 2),
            'lambda_away': round(self.lambda_away, 2),
            'confidence': round(self.confidence, 4),
            'model_name': self.model_name,
        }


class BaseMatchPredictor(ABC):
    """
    Abstract base class for match prediction models.

    All prediction models should inherit from this class and implement
    the required methods.
    """

    def __init__(self, name: str = "base"):
        """
        Initialize the predictor.

        Args:
            name: Model name for identification
        """
        self.name = name
        self.is_fitted = False
        self.teams: List[str] = []

    @abstractmethod
    def fit(self, matches: List[Match], **kwargs) -> 'BaseMatchPredictor':
        """
        Fit the model on historical match data.

        Args:
            matches: List of completed matches
            **kwargs: Additional model-specific parameters

        Returns:
            Self for chaining
        """
        pass

    @abstractmethod
    def predict_proba(self, match: Match, features: MatchFeatures = None) -> np.ndarray:
        """
        Predict probabilities for a single match.

        Args:
            match: Match to predict
            features: Pre-computed features (optional)

        Returns:
            Array of shape (3,) with [P(H), P(D), P(A)]
        """
        pass

    @abstractmethod
    def predict_goals(self, match: Match, features: MatchFeatures = None) -> Tuple[float, float]:
        """
        Predict expected goals for a match.

        Args:
            match: Match to predict
            features: Pre-computed features (optional)

        Returns:
            (lambda_home, lambda_away) expected goals
        """
        pass

    def predict(self, match: Match, features: MatchFeatures = None) -> MatchPrediction:
        """
        Make a full prediction for a match.

        Args:
            match: Match to predict
            features: Pre-computed features (optional)

        Returns:
            MatchPrediction object
        """
        probs = self.predict_proba(match, features)
        lambda_home, lambda_away = self.predict_goals(match, features)

        # Determine predicted result
        result_idx = np.argmax(probs)
        result_map = {0: 'H', 1: 'D', 2: 'A'}
        predicted_result = result_map[result_idx]

        # Calculate confidence (how much more likely than uniform)
        confidence = np.max(probs) - 1/3

        return MatchPrediction(
            home_team=match.home_team,
            away_team=match.away_team,
            prob_home=probs[0],
            prob_draw=probs[1],
            prob_away=probs[2],
            predicted_result=predicted_result,
            lambda_home=lambda_home,
            lambda_away=lambda_away,
            confidence=confidence,
            model_name=self.name,
        )

    def predict_batch(
        self,
        matches: List[Match],
        features_list: List[MatchFeatures] = None
    ) -> List[MatchPrediction]:
        """
        Predict multiple matches.

        Args:
            matches: List of matches
            features_list: List of pre-computed features (optional)

        Returns:
            List of MatchPrediction objects
        """
        if features_list is None:
            features_list = [None] * len(matches)

        predictions = []
        for match, features in zip(matches, features_list):
            pred = self.predict(match, features)
            predictions.append(pred)

        return predictions

    def save(self, filepath: Path):
        """
        Save model to file.

        Args:
            filepath: Path to save model
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        with open(filepath, 'wb') as f:
            pickle.dump(self, f)

        print(f"Model saved to {filepath}")

    @classmethod
    def load(cls, filepath: Path) -> 'BaseMatchPredictor':
        """
        Load model from file.

        Args:
            filepath: Path to load model from

        Returns:
            Loaded model instance
        """
        with open(filepath, 'rb') as f:
            model = pickle.load(f)

        print(f"Model loaded from {filepath}")
        return model

    def get_params(self) -> Dict[str, Any]:
        """
        Get model parameters.

        Returns:
            Dictionary of model parameters
        """
        return {'name': self.name}

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name='{self.name}', fitted={self.is_fitted})"
