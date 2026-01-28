"""
Machine Learning Ensemble model for football prediction.

Combines multiple statistical models and ML approaches:
1. Gradient Boosting classifier for 1X2 outcomes
2. Probability calibration (isotonic or Platt scaling)
3. Ensemble averaging of multiple models

Uses sklearn's HistGradientBoostingClassifier for efficiency.
"""

from datetime import date
from typing import List, Dict, Tuple, Optional, Any, Union
import numpy as np
from collections import defaultdict
import warnings

# Suppress sklearn warnings
warnings.filterwarnings('ignore', category=FutureWarning)

try:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import TimeSeriesSplit
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("Warning: sklearn not available. ML ensemble will use fallback.")

from .base import BaseMatchPredictor, MatchPrediction
from .poisson_maher import PoissonMaherModel
from .dixon_coles import DixonColesModel
from .elo_logit import EloLogitModel
from ..data_loading import Match
from ..features import FeatureEngineer, MatchFeatures


class SimpleGradientBoosting:
    """
    Fallback gradient boosting implementation if sklearn is not available.

    Uses a simple ensemble of decision stumps with gradient boosting.
    """

    def __init__(
        self,
        n_estimators: int = 100,
        learning_rate: float = 0.1,
        max_depth: int = 3
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.trees = []
        self.n_classes = 3

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'SimpleGradientBoosting':
        """Fit using simple gradient boosting."""
        n_samples = X.shape[0]

        # Initialize predictions with class priors
        class_probs = np.zeros(self.n_classes)
        for c in range(self.n_classes):
            class_probs[c] = np.mean(y == c)

        self.initial_probs = class_probs

        # Build simple ensemble
        self.feature_weights = np.random.randn(X.shape[1], self.n_classes) * 0.1
        self.bias = np.log(class_probs + 1e-10)

        # Simple gradient descent
        for _ in range(self.n_estimators):
            logits = X @ self.feature_weights + self.bias
            probs = self._softmax(logits)

            # Gradient
            y_onehot = np.zeros((n_samples, self.n_classes))
            y_onehot[np.arange(n_samples), y.astype(int)] = 1

            grad = probs - y_onehot
            grad_w = X.T @ grad / n_samples
            grad_b = np.mean(grad, axis=0)

            # Update
            self.feature_weights -= self.learning_rate * grad_w
            self.bias -= self.learning_rate * grad_b

        return self

    def _softmax(self, x: np.ndarray) -> np.ndarray:
        exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        logits = X @ self.feature_weights + self.bias
        return self._softmax(logits)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)


class MLEnsembleModel(BaseMatchPredictor):
    """
    Machine Learning ensemble for football prediction.

    Combines:
    - HistGradientBoostingClassifier (or fallback)
    - Logistic Regression baseline
    - Integration with statistical models (Poisson, Dixon-Coles, Elo)
    - Calibrated probability outputs
    """

    def __init__(
        self,
        name: str = "ml_ensemble",
        n_estimators: int = 100,
        learning_rate: float = 0.1,
        max_depth: int = 5,
        calibration_method: str = "isotonic",
        use_statistical_models: bool = True,
        ensemble_weights: Dict[str, float] = None
    ):
        """
        Initialize ML ensemble model.

        Args:
            name: Model name
            n_estimators: Number of boosting iterations
            learning_rate: Boosting learning rate
            max_depth: Maximum tree depth
            calibration_method: 'isotonic' or 'sigmoid'
            use_statistical_models: Include Poisson/DC/Elo model predictions
            ensemble_weights: Weights for combining models
        """
        super().__init__(name)

        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.calibration_method = calibration_method
        self.use_statistical_models = use_statistical_models

        # Default ensemble weights
        self.ensemble_weights = ensemble_weights or {
            'gradient_boosting': 0.35,
            'logistic': 0.15,
            'poisson': 0.15,
            'dixon_coles': 0.20,
            'elo': 0.15,
        }

        # Models
        self.gb_model = None
        self.logistic_model = None
        self.poisson_model: Optional[PoissonMaherModel] = None
        self.dixon_coles_model: Optional[DixonColesModel] = None
        self.elo_model: Optional[EloLogitModel] = None

        # Feature engineering
        self.feature_engineer: Optional[FeatureEngineer] = None
        self.scaler = None

        # Feature names
        self.feature_names: List[str] = []

    def _build_ml_models(self):
        """Initialize ML models."""
        if SKLEARN_AVAILABLE:
            self.gb_model = HistGradientBoostingClassifier(
                max_iter=self.n_estimators,
                learning_rate=self.learning_rate,
                max_depth=self.max_depth,
                random_state=42
            )
            self.logistic_model = LogisticRegression(
                multi_class='multinomial',
                solver='lbfgs',
                max_iter=1000,
                random_state=42
            )
            self.scaler = StandardScaler()
        else:
            self.gb_model = SimpleGradientBoosting(
                n_estimators=self.n_estimators,
                learning_rate=self.learning_rate
            )
            self.logistic_model = None

    def _prepare_features(
        self,
        matches: List[Match],
        fit: bool = False
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare feature matrix and labels.

        Args:
            matches: List of matches
            fit: Whether to fit the feature engineer

        Returns:
            (X, y) feature matrix and labels
        """
        if fit:
            self.feature_engineer = FeatureEngineer()
            self.feature_engineer.process_historical_matches(matches)

            # Set team strengths from Poisson model if available
            if self.poisson_model and self.poisson_model.is_fitted:
                strengths = self.poisson_model.get_team_strengths()
                self.feature_engineer.set_team_strengths(
                    strengths['attack'],
                    strengths['defense'],
                    strengths['home_advantage']
                )

        # Compute features for each match
        features_list = []
        labels = []

        for match in matches:
            if match.is_fixture:
                continue

            features = self.feature_engineer.compute_features(match, use_current_state=False)
            features_list.append(features.to_vector(include_odds=False))
            labels.append(match.result_idx)

        X = np.array(features_list)
        y = np.array(labels)

        self.feature_names = MatchFeatures.feature_names(include_odds=False)

        return X, y

    def _add_statistical_predictions(
        self,
        X: np.ndarray,
        matches: List[Match]
    ) -> np.ndarray:
        """
        Add predictions from statistical models as features.

        Args:
            X: Original feature matrix
            matches: Corresponding matches

        Returns:
            Extended feature matrix
        """
        extra_features = []

        for match in matches:
            if match.is_fixture:
                continue

            row = []

            # Poisson model predictions
            if self.poisson_model and self.poisson_model.is_fitted:
                try:
                    probs = self.poisson_model.predict_proba(match)
                    row.extend(probs)
                except:
                    row.extend([0.33, 0.33, 0.34])
            else:
                row.extend([0.33, 0.33, 0.34])

            # Dixon-Coles predictions
            if self.dixon_coles_model and self.dixon_coles_model.is_fitted:
                try:
                    probs = self.dixon_coles_model.predict_proba(match)
                    row.extend(probs)
                except:
                    row.extend([0.33, 0.33, 0.34])
            else:
                row.extend([0.33, 0.33, 0.34])

            # Elo model predictions
            if self.elo_model and self.elo_model.is_fitted:
                try:
                    probs = self.elo_model.predict_proba(match)
                    row.extend(probs)
                except:
                    row.extend([0.33, 0.33, 0.34])
            else:
                row.extend([0.33, 0.33, 0.34])

            extra_features.append(row)

        extra = np.array(extra_features)

        # Add feature names
        self.feature_names.extend([
            'poisson_home', 'poisson_draw', 'poisson_away',
            'dc_home', 'dc_draw', 'dc_away',
            'elo_home', 'elo_draw', 'elo_away',
        ])

        return np.hstack([X, extra])

    def fit(
        self,
        matches: List[Match],
        validation_split: float = 0.2,
        **kwargs
    ) -> 'MLEnsembleModel':
        """
        Fit the ML ensemble model.

        Args:
            matches: List of completed matches
            validation_split: Fraction for validation

        Returns:
            Self for chaining
        """
        # Filter to completed matches
        completed = [m for m in matches if not m.is_fixture]

        if len(completed) < 50:
            raise ValueError("Need at least 50 matches to fit ML ensemble")

        # Sort by date for time-aware splitting
        sorted_matches = sorted(completed, key=lambda m: m.date)
        self.teams = list(set(m.home_team for m in sorted_matches) |
                         set(m.away_team for m in sorted_matches))

        # Initialize ML models
        self._build_ml_models()

        # Fit statistical models first
        if self.use_statistical_models:
            print("Fitting statistical models...")

            self.poisson_model = PoissonMaherModel()
            self.poisson_model.fit(sorted_matches)

            self.dixon_coles_model = DixonColesModel()
            self.dixon_coles_model.fit(sorted_matches)

            self.elo_model = EloLogitModel()
            self.elo_model.fit(sorted_matches)

        # Prepare features
        print("Preparing features...")
        X, y = self._prepare_features(sorted_matches, fit=True)

        # Add statistical model predictions
        if self.use_statistical_models:
            X = self._add_statistical_predictions(X, sorted_matches)

        # Time-based split
        split_idx = int(len(X) * (1 - validation_split))
        X_train, X_val = X[:split_idx], X[split_idx:]
        y_train, y_val = y[:split_idx], y[split_idx:]

        # Scale features
        if self.scaler:
            X_train = self.scaler.fit_transform(X_train)
            X_val = self.scaler.transform(X_val)

        # Fit gradient boosting
        print("Fitting gradient boosting...")
        self.gb_model.fit(X_train, y_train)

        # Fit logistic regression
        if self.logistic_model:
            print("Fitting logistic regression...")
            self.logistic_model.fit(X_train, y_train)

        # Calibrate if sklearn available
        if SKLEARN_AVAILABLE and len(X_val) > 10:
            print("Calibrating probabilities...")
            try:
                self.gb_model = CalibratedClassifierCV(
                    self.gb_model,
                    method=self.calibration_method,
                    cv='prefit'
                )
                self.gb_model.fit(X_val, y_val)
            except Exception as e:
                print(f"Calibration failed: {e}")

        self.is_fitted = True

        # Print summary
        print(f"\nFitted {self.name} on {len(completed)} matches")
        print(f"  Training samples: {len(X_train)}")
        print(f"  Validation samples: {len(X_val)}")
        print(f"  Features: {len(self.feature_names)}")

        return self

    def _get_features_for_match(self, match: Match) -> np.ndarray:
        """Get feature vector for a single match."""
        features = self.feature_engineer.compute_features(match, use_current_state=True)
        X = features.to_vector(include_odds=False).reshape(1, -1)

        # Add statistical model predictions
        if self.use_statistical_models:
            extra = []

            if self.poisson_model and self.poisson_model.is_fitted:
                try:
                    probs = self.poisson_model.predict_proba(match)
                    extra.extend(probs)
                except:
                    extra.extend([0.33, 0.33, 0.34])
            else:
                extra.extend([0.33, 0.33, 0.34])

            if self.dixon_coles_model and self.dixon_coles_model.is_fitted:
                try:
                    probs = self.dixon_coles_model.predict_proba(match)
                    extra.extend(probs)
                except:
                    extra.extend([0.33, 0.33, 0.34])
            else:
                extra.extend([0.33, 0.33, 0.34])

            if self.elo_model and self.elo_model.is_fitted:
                try:
                    probs = self.elo_model.predict_proba(match)
                    extra.extend(probs)
                except:
                    extra.extend([0.33, 0.33, 0.34])
            else:
                extra.extend([0.33, 0.33, 0.34])

            X = np.hstack([X, np.array(extra).reshape(1, -1)])

        # Scale
        if self.scaler:
            X = self.scaler.transform(X)

        return X

    def predict_proba(self, match: Match, features: MatchFeatures = None) -> np.ndarray:
        """
        Predict match outcome probabilities using ensemble.

        Args:
            match: Match to predict
            features: Pre-computed features (optional)

        Returns:
            Array [P(Home), P(Draw), P(Away)]
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted")

        predictions = {}

        # ML model predictions
        X = self._get_features_for_match(match)

        # Gradient boosting
        gb_probs = self.gb_model.predict_proba(X)[0]
        predictions['gradient_boosting'] = gb_probs

        # Logistic regression
        if self.logistic_model:
            lr_probs = self.logistic_model.predict_proba(X)[0]
            predictions['logistic'] = lr_probs
        else:
            predictions['logistic'] = gb_probs

        # Statistical model predictions
        if self.use_statistical_models:
            if self.poisson_model and self.poisson_model.is_fitted:
                try:
                    predictions['poisson'] = self.poisson_model.predict_proba(match)
                except:
                    predictions['poisson'] = np.array([0.33, 0.33, 0.34])

            if self.dixon_coles_model and self.dixon_coles_model.is_fitted:
                try:
                    predictions['dixon_coles'] = self.dixon_coles_model.predict_proba(match)
                except:
                    predictions['dixon_coles'] = np.array([0.33, 0.33, 0.34])

            if self.elo_model and self.elo_model.is_fitted:
                try:
                    predictions['elo'] = self.elo_model.predict_proba(match)
                except:
                    predictions['elo'] = np.array([0.33, 0.33, 0.34])

        # Weighted ensemble
        total_weight = sum(
            self.ensemble_weights.get(k, 0)
            for k in predictions.keys()
        )

        ensemble_probs = np.zeros(3)
        for model_name, probs in predictions.items():
            weight = self.ensemble_weights.get(model_name, 0) / total_weight
            ensemble_probs += weight * np.array(probs)

        # Normalize
        ensemble_probs /= ensemble_probs.sum()

        return ensemble_probs

    def predict_goals(self, match: Match, features: MatchFeatures = None) -> Tuple[float, float]:
        """Predict expected goals."""
        # Use Dixon-Coles model if available
        if self.dixon_coles_model and self.dixon_coles_model.is_fitted:
            return self.dixon_coles_model.predict_goals(match)
        elif self.poisson_model and self.poisson_model.is_fitted:
            return self.poisson_model.predict_goals(match)
        else:
            # Fallback to default
            return 1.4, 1.1

    def get_model_contributions(self, match: Match) -> Dict[str, np.ndarray]:
        """
        Get individual model probability contributions.

        Args:
            match: Match to predict

        Returns:
            Dictionary of model name -> probabilities
        """
        contributions = {}

        X = self._get_features_for_match(match)

        contributions['gradient_boosting'] = self.gb_model.predict_proba(X)[0]

        if self.logistic_model:
            contributions['logistic'] = self.logistic_model.predict_proba(X)[0]

        if self.poisson_model and self.poisson_model.is_fitted:
            contributions['poisson'] = self.poisson_model.predict_proba(match)

        if self.dixon_coles_model and self.dixon_coles_model.is_fitted:
            contributions['dixon_coles'] = self.dixon_coles_model.predict_proba(match)

        if self.elo_model and self.elo_model.is_fitted:
            contributions['elo'] = self.elo_model.predict_proba(match)

        return contributions

    def get_feature_importance(self) -> Dict[str, float]:
        """Get feature importance from gradient boosting model."""
        if not SKLEARN_AVAILABLE:
            return {}

        # Get the underlying estimator if calibrated
        estimator = self.gb_model
        if hasattr(estimator, 'estimator'):
            estimator = estimator.estimator

        if hasattr(estimator, 'feature_importances_'):
            importances = estimator.feature_importances_
            return dict(zip(self.feature_names, importances))

        return {}

    def get_params(self) -> Dict[str, Any]:
        """Get model parameters."""
        return {
            'name': self.name,
            'n_estimators': self.n_estimators,
            'learning_rate': self.learning_rate,
            'max_depth': self.max_depth,
            'calibration_method': self.calibration_method,
            'use_statistical_models': self.use_statistical_models,
            'ensemble_weights': self.ensemble_weights,
            'n_teams': len(self.teams) if self.teams else 0,
            'n_features': len(self.feature_names),
        }
