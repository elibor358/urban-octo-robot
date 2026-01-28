"""
Probability calibration module for football predictions.

Implements:
- Isotonic regression calibration
- Platt scaling (sigmoid)
- Temperature scaling
- Calibration plotting utilities
"""

from typing import List, Dict, Tuple, Optional, Any
import numpy as np
from dataclasses import dataclass
from pathlib import Path

from .data_loading import Match
from .models.base import MatchPrediction


@dataclass
class CalibrationResult:
    """Result of probability calibration."""
    original_probs: np.ndarray
    calibrated_probs: np.ndarray
    method: str
    parameters: Dict[str, Any]


class IsotonicCalibrator:
    """
    Isotonic regression for probability calibration.

    Fits a monotonic (non-decreasing) function to map
    predicted probabilities to calibrated probabilities.
    """

    def __init__(self):
        """Initialize calibrator."""
        self.breakpoints: Dict[int, List[Tuple[float, float]]] = {}
        self.is_fitted = False

    def _fit_class(
        self,
        probs: np.ndarray,
        labels: np.ndarray
    ) -> List[Tuple[float, float]]:
        """
        Fit isotonic regression for a single class.

        Uses Pool Adjacent Violators (PAV) algorithm.
        """
        n = len(probs)
        if n == 0:
            return [(0, 0), (1, 0.5)]

        # Sort by predicted probability
        sorted_idx = np.argsort(probs)
        sorted_probs = probs[sorted_idx]
        sorted_labels = labels[sorted_idx]

        # PAV algorithm
        # Group consecutive samples and compute isotonic values
        isotonic_values = sorted_labels.astype(float).copy()

        # Forward pass: enforce monotonicity
        changed = True
        while changed:
            changed = False
            i = 0
            while i < n - 1:
                if isotonic_values[i] > isotonic_values[i + 1]:
                    # Pool adjacent violators
                    j = i + 1
                    while j < n and isotonic_values[i] > isotonic_values[j]:
                        j += 1

                    # Average the pooled values
                    pool_avg = np.mean(isotonic_values[i:j])
                    isotonic_values[i:j] = pool_avg
                    changed = True
                    i = j
                else:
                    i += 1

        # Create breakpoints
        breakpoints = []
        prev_prob = -1
        prev_val = 0

        for i in range(n):
            if sorted_probs[i] != prev_prob:
                breakpoints.append((sorted_probs[i], isotonic_values[i]))
                prev_prob = sorted_probs[i]
                prev_val = isotonic_values[i]

        # Ensure we have boundary points
        if len(breakpoints) == 0 or breakpoints[0][0] > 0:
            breakpoints.insert(0, (0.0, breakpoints[0][1] if breakpoints else 0.0))
        if breakpoints[-1][0] < 1:
            breakpoints.append((1.0, breakpoints[-1][1]))

        return breakpoints

    def _interpolate(
        self,
        prob: float,
        breakpoints: List[Tuple[float, float]]
    ) -> float:
        """Interpolate calibrated probability from breakpoints."""
        if not breakpoints:
            return prob

        # Find surrounding breakpoints
        for i in range(len(breakpoints) - 1):
            x1, y1 = breakpoints[i]
            x2, y2 = breakpoints[i + 1]

            if x1 <= prob <= x2:
                if x1 == x2:
                    return y1
                # Linear interpolation
                t = (prob - x1) / (x2 - x1)
                return y1 + t * (y2 - y1)

        # Edge cases
        if prob < breakpoints[0][0]:
            return breakpoints[0][1]
        return breakpoints[-1][1]

    def fit(
        self,
        predictions: List[MatchPrediction],
        matches: List[Match]
    ) -> 'IsotonicCalibrator':
        """
        Fit isotonic calibrator on validation data.

        Args:
            predictions: Model predictions
            matches: Actual match results

        Returns:
            Self for chaining
        """
        # Build lookup
        pred_lookup = {
            (p.home_team, p.away_team): p for p in predictions
        }

        # Collect probabilities and labels per class
        probs_by_class = {0: [], 1: [], 2: []}
        labels_by_class = {0: [], 1: [], 2: []}

        for match in matches:
            if match.is_fixture:
                continue
            key = (match.home_team, match.away_team)
            if key not in pred_lookup:
                continue

            pred = pred_lookup[key]
            true_class = match.result_idx

            for class_idx in range(3):
                probs_by_class[class_idx].append(pred.probabilities[class_idx])
                labels_by_class[class_idx].append(1 if true_class == class_idx else 0)

        # Fit each class
        for class_idx in range(3):
            probs = np.array(probs_by_class[class_idx])
            labels = np.array(labels_by_class[class_idx])
            self.breakpoints[class_idx] = self._fit_class(probs, labels)

        self.is_fitted = True
        return self

    def calibrate(self, probs: np.ndarray) -> np.ndarray:
        """
        Calibrate probabilities.

        Args:
            probs: Array of shape (3,) or (n, 3)

        Returns:
            Calibrated probabilities
        """
        if not self.is_fitted:
            return probs

        if probs.ndim == 1:
            calibrated = np.array([
                self._interpolate(probs[i], self.breakpoints[i])
                for i in range(3)
            ])
            # Normalize
            calibrated /= calibrated.sum()
            return calibrated

        # Batch calibration
        n = probs.shape[0]
        calibrated = np.zeros_like(probs)

        for i in range(n):
            for class_idx in range(3):
                calibrated[i, class_idx] = self._interpolate(
                    probs[i, class_idx],
                    self.breakpoints[class_idx]
                )
            # Normalize
            calibrated[i] /= calibrated[i].sum()

        return calibrated


class PlattScaling:
    """
    Platt scaling (sigmoid/temperature scaling) for calibration.

    Fits logistic regression: P(y=1|f) = 1 / (1 + exp(A*f + B))
    """

    def __init__(self):
        """Initialize Platt scaling."""
        self.A: Dict[int, float] = {0: 1.0, 1: 1.0, 2: 1.0}
        self.B: Dict[int, float] = {0: 0.0, 1: 0.0, 2: 0.0}
        self.is_fitted = False

    def _fit_class(
        self,
        probs: np.ndarray,
        labels: np.ndarray,
        max_iter: int = 100,
        lr: float = 0.1
    ) -> Tuple[float, float]:
        """
        Fit Platt scaling parameters for a single class.

        Uses gradient descent on log-likelihood.
        """
        n = len(probs)
        if n == 0:
            return 1.0, 0.0

        # Convert probabilities to logits
        logits = np.log(probs / (1 - probs + 1e-10) + 1e-10)

        # Initialize parameters
        A = 1.0
        B = 0.0

        for _ in range(max_iter):
            # Sigmoid of A*logits + B
            scaled_logits = A * logits + B
            sigmoid = 1 / (1 + np.exp(-np.clip(scaled_logits, -500, 500)))

            # Gradient
            error = sigmoid - labels
            grad_A = np.mean(error * logits)
            grad_B = np.mean(error)

            # Update
            A -= lr * grad_A
            B -= lr * grad_B

        return A, B

    def fit(
        self,
        predictions: List[MatchPrediction],
        matches: List[Match]
    ) -> 'PlattScaling':
        """
        Fit Platt scaling on validation data.

        Args:
            predictions: Model predictions
            matches: Actual match results

        Returns:
            Self for chaining
        """
        pred_lookup = {
            (p.home_team, p.away_team): p for p in predictions
        }

        probs_by_class = {0: [], 1: [], 2: []}
        labels_by_class = {0: [], 1: [], 2: []}

        for match in matches:
            if match.is_fixture:
                continue
            key = (match.home_team, match.away_team)
            if key not in pred_lookup:
                continue

            pred = pred_lookup[key]
            true_class = match.result_idx

            for class_idx in range(3):
                probs_by_class[class_idx].append(pred.probabilities[class_idx])
                labels_by_class[class_idx].append(1 if true_class == class_idx else 0)

        for class_idx in range(3):
            probs = np.array(probs_by_class[class_idx])
            labels = np.array(labels_by_class[class_idx])
            A, B = self._fit_class(probs, labels)
            self.A[class_idx] = A
            self.B[class_idx] = B

        self.is_fitted = True
        return self

    def calibrate(self, probs: np.ndarray) -> np.ndarray:
        """Calibrate probabilities using fitted Platt scaling."""
        if not self.is_fitted:
            return probs

        if probs.ndim == 1:
            calibrated = np.zeros(3)
            for i in range(3):
                logit = np.log(probs[i] / (1 - probs[i] + 1e-10) + 1e-10)
                scaled = self.A[i] * logit + self.B[i]
                calibrated[i] = 1 / (1 + np.exp(-np.clip(scaled, -500, 500)))
            calibrated /= calibrated.sum()
            return calibrated

        n = probs.shape[0]
        calibrated = np.zeros_like(probs)

        for i in range(n):
            for class_idx in range(3):
                logit = np.log(probs[i, class_idx] / (1 - probs[i, class_idx] + 1e-10) + 1e-10)
                scaled = self.A[class_idx] * logit + self.B[class_idx]
                calibrated[i, class_idx] = 1 / (1 + np.exp(-np.clip(scaled, -500, 500)))
            calibrated[i] /= calibrated[i].sum()

        return calibrated


class TemperatureScaling:
    """
    Temperature scaling for neural network-like calibration.

    Scales logits by a single temperature parameter:
    softmax(z / T)
    """

    def __init__(self):
        """Initialize temperature scaling."""
        self.temperature: float = 1.0
        self.is_fitted = False

    def fit(
        self,
        predictions: List[MatchPrediction],
        matches: List[Match],
        max_iter: int = 100,
        lr: float = 0.1
    ) -> 'TemperatureScaling':
        """
        Fit temperature parameter.

        Args:
            predictions: Model predictions
            matches: Actual match results
            max_iter: Maximum optimization iterations
            lr: Learning rate

        Returns:
            Self for chaining
        """
        pred_lookup = {
            (p.home_team, p.away_team): p for p in predictions
        }

        probs_list = []
        labels_list = []

        for match in matches:
            if match.is_fixture:
                continue
            key = (match.home_team, match.away_team)
            if key not in pred_lookup:
                continue

            pred = pred_lookup[key]
            probs_list.append(pred.probabilities)
            labels_list.append(match.result_idx)

        if len(probs_list) == 0:
            return self

        probs = np.array(probs_list)
        labels = np.array(labels_list)
        n = len(labels)

        # Convert to logits
        logits = np.log(probs + 1e-10)

        # Optimize temperature using NLL
        T = 1.0

        for _ in range(max_iter):
            # Softmax with temperature
            scaled_logits = logits / T
            exp_scaled = np.exp(scaled_logits - np.max(scaled_logits, axis=1, keepdims=True))
            softmax = exp_scaled / np.sum(exp_scaled, axis=1, keepdims=True)

            # NLL loss
            nll = -np.mean(np.log(softmax[np.arange(n), labels.astype(int)] + 1e-10))

            # Gradient (approximate)
            # d(NLL)/dT
            grad = 0.0
            for i in range(n):
                true_class = int(labels[i])
                grad += (softmax[i, true_class] - 1) * logits[i, true_class] / (T ** 2)
            grad /= n

            # Update
            T -= lr * grad
            T = np.clip(T, 0.1, 10.0)  # Keep T reasonable

        self.temperature = T
        self.is_fitted = True

        return self

    def calibrate(self, probs: np.ndarray) -> np.ndarray:
        """Calibrate using temperature scaling."""
        if not self.is_fitted:
            return probs

        logits = np.log(probs + 1e-10)
        scaled = logits / self.temperature

        if probs.ndim == 1:
            exp_scaled = np.exp(scaled - np.max(scaled))
            return exp_scaled / np.sum(exp_scaled)

        exp_scaled = np.exp(scaled - np.max(scaled, axis=1, keepdims=True))
        return exp_scaled / np.sum(exp_scaled, axis=1, keepdims=True)


class ProbabilityCalibrator:
    """
    Main calibration interface supporting multiple methods.

    Usage:
        calibrator = ProbabilityCalibrator(method='isotonic')
        calibrator.fit(predictions, matches)
        calibrated = calibrator.calibrate(new_predictions)
    """

    def __init__(self, method: str = 'isotonic'):
        """
        Initialize calibrator.

        Args:
            method: Calibration method ('isotonic', 'platt', 'temperature')
        """
        self.method = method.lower()

        if self.method == 'isotonic':
            self._calibrator = IsotonicCalibrator()
        elif self.method == 'platt':
            self._calibrator = PlattScaling()
        elif self.method == 'temperature':
            self._calibrator = TemperatureScaling()
        else:
            raise ValueError(f"Unknown calibration method: {method}")

    def fit(
        self,
        predictions: List[MatchPrediction],
        matches: List[Match]
    ) -> 'ProbabilityCalibrator':
        """Fit the calibrator."""
        self._calibrator.fit(predictions, matches)
        return self

    def calibrate(self, probs: np.ndarray) -> np.ndarray:
        """Calibrate probabilities."""
        return self._calibrator.calibrate(probs)

    def calibrate_predictions(
        self,
        predictions: List[MatchPrediction]
    ) -> List[MatchPrediction]:
        """
        Calibrate a list of predictions.

        Args:
            predictions: Original predictions

        Returns:
            New predictions with calibrated probabilities
        """
        calibrated_predictions = []

        for pred in predictions:
            cal_probs = self.calibrate(pred.probabilities)
            result_map = {0: 'H', 1: 'D', 2: 'A'}

            cal_pred = MatchPrediction(
                home_team=pred.home_team,
                away_team=pred.away_team,
                prob_home=cal_probs[0],
                prob_draw=cal_probs[1],
                prob_away=cal_probs[2],
                predicted_result=result_map[np.argmax(cal_probs)],
                lambda_home=pred.lambda_home,
                lambda_away=pred.lambda_away,
                confidence=np.max(cal_probs) - 1/3,
                model_name=pred.model_name + "_calibrated",
            )
            calibrated_predictions.append(cal_pred)

        return calibrated_predictions

    @property
    def is_fitted(self) -> bool:
        """Check if calibrator is fitted."""
        return self._calibrator.is_fitted


def plot_calibration_curve(
    predictions: List[MatchPrediction],
    matches: List[Match],
    output_path: Path = None,
    n_bins: int = 10
) -> Optional[Any]:
    """
    Plot calibration curve (reliability diagram).

    Args:
        predictions: Model predictions
        matches: Actual results
        output_path: Path to save plot (optional)
        n_bins: Number of bins

    Returns:
        matplotlib figure if available, else None
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available for plotting")
        return None

    # Collect data
    pred_lookup = {
        (p.home_team, p.away_team): p for p in predictions
    }

    probs_by_class = {0: [], 1: [], 2: []}
    labels_by_class = {0: [], 1: [], 2: []}

    for match in matches:
        if match.is_fixture:
            continue
        key = (match.home_team, match.away_team)
        if key not in pred_lookup:
            continue

        pred = pred_lookup[key]
        true_class = match.result_idx

        for class_idx in range(3):
            probs_by_class[class_idx].append(pred.probabilities[class_idx])
            labels_by_class[class_idx].append(1 if true_class == class_idx else 0)

    # Create figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    class_names = ['Home Win', 'Draw', 'Away Win']
    colors = ['#2ecc71', '#3498db', '#e74c3c']

    for class_idx, (ax, name, color) in enumerate(zip(axes, class_names, colors)):
        probs = np.array(probs_by_class[class_idx])
        labels = np.array(labels_by_class[class_idx])

        if len(probs) == 0:
            continue

        # Bin data
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bin_centers = []
        bin_means = []
        bin_counts = []

        for b in range(n_bins):
            in_bin = (probs > bin_boundaries[b]) & (probs <= bin_boundaries[b + 1])
            if np.sum(in_bin) > 0:
                bin_centers.append(np.mean(probs[in_bin]))
                bin_means.append(np.mean(labels[in_bin]))
                bin_counts.append(np.sum(in_bin))

        # Plot
        ax.plot([0, 1], [0, 1], 'k--', label='Perfect calibration')
        ax.bar(bin_centers, bin_means, width=0.08, alpha=0.7, color=color, label='Model')

        # Add count labels
        for x, y, c in zip(bin_centers, bin_means, bin_counts):
            ax.annotate(f'n={c}', (x, y + 0.02), ha='center', fontsize=8)

        ax.set_xlabel('Predicted probability')
        ax.set_ylabel('Observed frequency')
        ax.set_title(f'{name} Calibration')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Calibration plot saved to {output_path}")

    return fig
