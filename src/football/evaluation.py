"""
Evaluation module for football prediction models.

Implements:
- Time-based cross-validation (rolling origin)
- Metrics: log loss, Brier score, accuracy
- Calibration analysis
- Backtesting framework
"""

from datetime import date, timedelta
from typing import List, Dict, Tuple, Optional, Any, Type
import numpy as np
from dataclasses import dataclass, field
from collections import defaultdict

from .data_loading import Match
from .models.base import BaseMatchPredictor, MatchPrediction


@dataclass
class EvaluationMetrics:
    """Container for evaluation metrics."""
    log_loss: float = 0.0
    brier_score: float = 0.0
    accuracy: float = 0.0
    n_samples: int = 0

    # Per-class metrics
    accuracy_home: float = 0.0
    accuracy_draw: float = 0.0
    accuracy_away: float = 0.0

    # Calibration metrics
    calibration_error: float = 0.0  # Expected Calibration Error

    # Additional metrics
    rps: float = 0.0  # Ranked Probability Score

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'log_loss': round(self.log_loss, 4),
            'brier_score': round(self.brier_score, 4),
            'accuracy': round(self.accuracy, 4),
            'n_samples': self.n_samples,
            'accuracy_home': round(self.accuracy_home, 4),
            'accuracy_draw': round(self.accuracy_draw, 4),
            'accuracy_away': round(self.accuracy_away, 4),
            'calibration_error': round(self.calibration_error, 4),
            'rps': round(self.rps, 4),
        }

    def __repr__(self) -> str:
        return (
            f"EvaluationMetrics(log_loss={self.log_loss:.4f}, "
            f"brier={self.brier_score:.4f}, "
            f"accuracy={self.accuracy:.4f}, n={self.n_samples})"
        )


@dataclass
class CVFold:
    """Results from a single cross-validation fold."""
    fold_idx: int
    train_start: date
    train_end: date
    test_start: date
    test_end: date
    n_train: int
    n_test: int
    metrics: EvaluationMetrics
    predictions: List[MatchPrediction] = field(default_factory=list)


def compute_log_loss(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-15) -> float:
    """
    Compute multi-class log loss (cross-entropy).

    Args:
        y_true: True labels (n_samples,) with values 0, 1, 2
        y_pred: Predicted probabilities (n_samples, 3)
        eps: Small value to avoid log(0)

    Returns:
        Log loss value
    """
    y_pred = np.clip(y_pred, eps, 1 - eps)
    n = len(y_true)

    log_loss = 0.0
    for i in range(n):
        true_class = int(y_true[i])
        log_loss -= np.log(y_pred[i, true_class])

    return log_loss / n


def compute_brier_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Compute multi-class Brier score.

    Args:
        y_true: True labels (n_samples,)
        y_pred: Predicted probabilities (n_samples, 3)

    Returns:
        Brier score
    """
    n = len(y_true)
    n_classes = y_pred.shape[1]

    # Convert to one-hot
    y_onehot = np.zeros((n, n_classes))
    y_onehot[np.arange(n), y_true.astype(int)] = 1

    # Brier score
    brier = np.mean(np.sum((y_pred - y_onehot) ** 2, axis=1))

    return brier


def compute_rps(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Compute Ranked Probability Score.

    RPS is a proper scoring rule that accounts for the ordinal
    nature of football outcomes (H < D < A is not meaningful,
    but cumulative probabilities are).

    Args:
        y_true: True labels (n_samples,)
        y_pred: Predicted probabilities (n_samples, 3)

    Returns:
        RPS value
    """
    n = len(y_true)

    rps_sum = 0.0
    for i in range(n):
        true_class = int(y_true[i])

        # Cumulative predicted probabilities
        cum_pred = np.cumsum(y_pred[i])

        # Cumulative true outcome
        cum_true = np.array([
            1.0 if true_class <= 0 else 0.0,
            1.0 if true_class <= 1 else 0.0,
            1.0  # Always 1 for last class
        ])

        # RPS for this sample
        rps_sum += np.mean((cum_pred - cum_true) ** 2)

    return rps_sum / n


def compute_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute accuracy from probabilities."""
    pred_classes = np.argmax(y_pred, axis=1)
    return np.mean(pred_classes == y_true)


def compute_calibration_error(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_bins: int = 10
) -> Tuple[float, List[Tuple[float, float, int]]]:
    """
    Compute Expected Calibration Error (ECE).

    Args:
        y_true: True labels
        y_pred: Predicted probabilities (n_samples, 3)
        n_bins: Number of bins for calibration

    Returns:
        (ECE, bin_data) where bin_data is list of (predicted, actual, count)
    """
    n = len(y_true)
    n_classes = y_pred.shape[1]

    bin_data = []
    ece = 0.0

    for class_idx in range(n_classes):
        probs = y_pred[:, class_idx]
        actuals = (y_true == class_idx).astype(float)

        bin_boundaries = np.linspace(0, 1, n_bins + 1)

        for b in range(n_bins):
            in_bin = (probs > bin_boundaries[b]) & (probs <= bin_boundaries[b + 1])
            bin_count = np.sum(in_bin)

            if bin_count > 0:
                avg_pred = np.mean(probs[in_bin])
                avg_actual = np.mean(actuals[in_bin])
                bin_data.append((avg_pred, avg_actual, bin_count))
                ece += bin_count * abs(avg_pred - avg_actual)

    ece /= (n * n_classes)

    return ece, bin_data


class ModelEvaluator:
    """
    Evaluates football prediction models with proper time-based validation.

    Supports:
    - Rolling origin cross-validation
    - Multiple metrics computation
    - Model comparison
    - Backtesting
    """

    def __init__(
        self,
        min_train_matches: int = 100,
        test_window_days: int = 30,
        n_folds: int = 5
    ):
        """
        Initialize evaluator.

        Args:
            min_train_matches: Minimum matches for training
            test_window_days: Days in each test window
            n_folds: Number of cross-validation folds
        """
        self.min_train_matches = min_train_matches
        self.test_window_days = test_window_days
        self.n_folds = n_folds

    def evaluate_predictions(
        self,
        predictions: List[MatchPrediction],
        matches: List[Match]
    ) -> EvaluationMetrics:
        """
        Evaluate a set of predictions against actual results.

        Args:
            predictions: List of predictions
            matches: Corresponding matches with results

        Returns:
            EvaluationMetrics
        """
        # Build lookup from predictions
        pred_lookup = {
            (p.home_team, p.away_team): p for p in predictions
        }

        y_true = []
        y_pred = []

        for match in matches:
            if match.is_fixture:
                continue

            key = (match.home_team, match.away_team)
            if key not in pred_lookup:
                continue

            pred = pred_lookup[key]
            y_true.append(match.result_idx)
            y_pred.append(pred.probabilities)

        if len(y_true) == 0:
            return EvaluationMetrics()

        y_true = np.array(y_true)
        y_pred = np.array(y_pred)

        # Compute metrics
        metrics = EvaluationMetrics()
        metrics.n_samples = len(y_true)
        metrics.log_loss = compute_log_loss(y_true, y_pred)
        metrics.brier_score = compute_brier_score(y_true, y_pred)
        metrics.accuracy = compute_accuracy(y_true, y_pred)
        metrics.rps = compute_rps(y_true, y_pred)

        # Per-class accuracy
        pred_classes = np.argmax(y_pred, axis=1)
        for class_idx, class_name in enumerate(['home', 'draw', 'away']):
            mask = y_true == class_idx
            if np.sum(mask) > 0:
                class_acc = np.mean(pred_classes[mask] == class_idx)
                setattr(metrics, f'accuracy_{class_name}', class_acc)

        # Calibration error
        metrics.calibration_error, _ = compute_calibration_error(y_true, y_pred)

        return metrics

    def time_series_cv(
        self,
        model_class: Type[BaseMatchPredictor],
        matches: List[Match],
        model_kwargs: Dict[str, Any] = None
    ) -> Tuple[EvaluationMetrics, List[CVFold]]:
        """
        Perform time-series cross-validation.

        Uses rolling origin: train on past, validate on future.

        Args:
            model_class: Model class to evaluate
            matches: All available matches
            model_kwargs: Arguments for model initialization

        Returns:
            (overall_metrics, fold_results)
        """
        model_kwargs = model_kwargs or {}

        # Sort matches by date
        sorted_matches = sorted(
            [m for m in matches if not m.is_fixture],
            key=lambda m: m.date
        )

        if len(sorted_matches) < self.min_train_matches + 10:
            raise ValueError("Not enough matches for cross-validation")

        # Calculate fold boundaries
        total_matches = len(sorted_matches)
        test_size = (total_matches - self.min_train_matches) // self.n_folds

        fold_results = []
        all_predictions = []
        all_matches_tested = []

        for fold_idx in range(self.n_folds):
            # Training set: all matches up to test start
            train_end_idx = self.min_train_matches + fold_idx * test_size
            test_start_idx = train_end_idx
            test_end_idx = min(test_start_idx + test_size, total_matches)

            train_matches = sorted_matches[:train_end_idx]
            test_matches = sorted_matches[test_start_idx:test_end_idx]

            if len(test_matches) == 0:
                continue

            # Create and fit model
            model = model_class(**model_kwargs)
            model.fit(train_matches)

            # Make predictions
            predictions = model.predict_batch(test_matches)
            all_predictions.extend(predictions)
            all_matches_tested.extend(test_matches)

            # Evaluate fold
            fold_metrics = self.evaluate_predictions(predictions, test_matches)

            fold = CVFold(
                fold_idx=fold_idx,
                train_start=train_matches[0].date,
                train_end=train_matches[-1].date,
                test_start=test_matches[0].date,
                test_end=test_matches[-1].date,
                n_train=len(train_matches),
                n_test=len(test_matches),
                metrics=fold_metrics,
                predictions=predictions,
            )
            fold_results.append(fold)

            print(f"Fold {fold_idx + 1}/{self.n_folds}: "
                  f"train={len(train_matches)}, test={len(test_matches)}, "
                  f"log_loss={fold_metrics.log_loss:.4f}, "
                  f"accuracy={fold_metrics.accuracy:.4f}")

        # Overall metrics
        overall_metrics = self.evaluate_predictions(all_predictions, all_matches_tested)

        return overall_metrics, fold_results

    def backtest(
        self,
        model_class: Type[BaseMatchPredictor],
        matches: List[Match],
        start_date: date,
        end_date: date = None,
        retrain_frequency: int = 30,
        model_kwargs: Dict[str, Any] = None
    ) -> Tuple[EvaluationMetrics, List[MatchPrediction]]:
        """
        Backtest a model with periodic retraining.

        Args:
            model_class: Model class to evaluate
            matches: All available matches
            start_date: Start date for backtesting
            end_date: End date (defaults to last match)
            retrain_frequency: Days between model retraining
            model_kwargs: Arguments for model initialization

        Returns:
            (metrics, all_predictions)
        """
        model_kwargs = model_kwargs or {}

        # Sort matches
        sorted_matches = sorted(
            [m for m in matches if not m.is_fixture],
            key=lambda m: m.date
        )

        if end_date is None:
            end_date = sorted_matches[-1].date

        all_predictions = []
        all_test_matches = []

        current_date = start_date
        model = None
        last_train_date = None

        while current_date <= end_date:
            # Check if we need to retrain
            needs_retrain = (
                model is None or
                last_train_date is None or
                (current_date - last_train_date).days >= retrain_frequency
            )

            if needs_retrain:
                # Get training data (all matches before current date)
                train_matches = [m for m in sorted_matches if m.date < current_date]

                if len(train_matches) >= self.min_train_matches:
                    print(f"Training model on {len(train_matches)} matches "
                          f"(up to {current_date})")
                    model = model_class(**model_kwargs)
                    model.fit(train_matches)
                    last_train_date = current_date

            # Get matches to predict (next retrain_frequency days)
            window_end = current_date + timedelta(days=retrain_frequency)
            test_matches = [
                m for m in sorted_matches
                if current_date <= m.date < window_end
            ]

            # Make predictions
            if model is not None and test_matches:
                predictions = model.predict_batch(test_matches)
                all_predictions.extend(predictions)
                all_test_matches.extend(test_matches)

            current_date = window_end

        # Calculate overall metrics
        metrics = self.evaluate_predictions(all_predictions, all_test_matches)

        print(f"\nBacktest complete: {len(all_predictions)} predictions")
        print(f"Log loss: {metrics.log_loss:.4f}")
        print(f"Brier score: {metrics.brier_score:.4f}")
        print(f"Accuracy: {metrics.accuracy:.4f}")

        return metrics, all_predictions

    def compare_models(
        self,
        model_classes: List[Type[BaseMatchPredictor]],
        model_names: List[str],
        matches: List[Match],
        model_kwargs_list: List[Dict[str, Any]] = None
    ) -> Dict[str, EvaluationMetrics]:
        """
        Compare multiple models using cross-validation.

        Args:
            model_classes: List of model classes
            model_names: Names for each model
            matches: Training/test data
            model_kwargs_list: Arguments for each model

        Returns:
            Dictionary mapping model name to metrics
        """
        if model_kwargs_list is None:
            model_kwargs_list = [{}] * len(model_classes)

        results = {}

        for model_class, name, kwargs in zip(model_classes, model_names, model_kwargs_list):
            print(f"\nEvaluating {name}...")

            try:
                metrics, _ = self.time_series_cv(model_class, matches, kwargs)
                results[name] = metrics
            except Exception as e:
                print(f"Error evaluating {name}: {e}")
                results[name] = EvaluationMetrics()

        # Print comparison
        print("\n" + "=" * 60)
        print("Model Comparison Results")
        print("=" * 60)
        print(f"{'Model':<20} {'Log Loss':>10} {'Brier':>10} {'Accuracy':>10}")
        print("-" * 60)

        for name, metrics in sorted(results.items(), key=lambda x: x[1].log_loss):
            print(f"{name:<20} {metrics.log_loss:>10.4f} "
                  f"{metrics.brier_score:>10.4f} {metrics.accuracy:>10.4f}")

        return results

    def get_calibration_data(
        self,
        predictions: List[MatchPrediction],
        matches: List[Match],
        n_bins: int = 10
    ) -> Dict[str, List[Tuple[float, float, int]]]:
        """
        Get calibration data for plotting reliability diagrams.

        Args:
            predictions: Model predictions
            matches: Actual match results
            n_bins: Number of calibration bins

        Returns:
            Dictionary with calibration data per class
        """
        # Build lookup
        pred_lookup = {
            (p.home_team, p.away_team): p for p in predictions
        }

        y_true = []
        y_pred = []

        for match in matches:
            if match.is_fixture:
                continue
            key = (match.home_team, match.away_team)
            if key not in pred_lookup:
                continue
            pred = pred_lookup[key]
            y_true.append(match.result_idx)
            y_pred.append(pred.probabilities)

        y_true = np.array(y_true)
        y_pred = np.array(y_pred)

        calibration_data = {}
        class_names = ['home', 'draw', 'away']

        for class_idx, class_name in enumerate(class_names):
            probs = y_pred[:, class_idx]
            actuals = (y_true == class_idx).astype(float)

            bin_boundaries = np.linspace(0, 1, n_bins + 1)
            bin_data = []

            for b in range(n_bins):
                in_bin = (probs > bin_boundaries[b]) & (probs <= bin_boundaries[b + 1])
                bin_count = np.sum(in_bin)

                if bin_count > 0:
                    avg_pred = np.mean(probs[in_bin])
                    avg_actual = np.mean(actuals[in_bin])
                    bin_data.append((avg_pred, avg_actual, bin_count))

            calibration_data[class_name] = bin_data

        return calibration_data
