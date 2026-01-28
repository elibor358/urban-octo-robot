"""
Reporting module for football prediction results.

Handles:
- Console output formatting
- CSV/JSON export
- Summary reports
- Visualization
"""

import csv
import json
from datetime import date, datetime
from pathlib import Path
from typing import List, Dict, Optional, Any
import numpy as np

from .models.base import MatchPrediction
from .evaluation import EvaluationMetrics


class ResultsReporter:
    """
    Formats and exports prediction results.

    Supports console output, CSV, and JSON formats.
    """

    def __init__(self, output_dir: Path = None):
        """
        Initialize reporter.

        Args:
            output_dir: Directory for output files
        """
        self.output_dir = Path(output_dir) if output_dir else Path('results')
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _format_probability(self, prob: float) -> str:
        """Format probability as percentage."""
        return f"{prob * 100:.1f}%"

    def _get_result_symbol(self, result: str) -> str:
        """Get symbol for result."""
        symbols = {'H': 'Home', 'D': 'Draw', 'A': 'Away'}
        return symbols.get(result, result)

    def _get_confidence_indicator(self, confidence: float) -> str:
        """Get confidence indicator."""
        if confidence > 0.2:
            return "***"
        elif confidence > 0.1:
            return "**"
        elif confidence > 0.05:
            return "*"
        return ""

    def print_predictions_table(
        self,
        predictions: List[MatchPrediction],
        title: str = "Match Predictions"
    ):
        """
        Print predictions in a formatted table.

        Args:
            predictions: List of predictions
            title: Table title
        """
        # Header
        print("\n" + "=" * 100)
        print(f" {title}")
        print("=" * 100)

        # Column headers
        header = (
            f"{'Match':<45} | "
            f"{'P(H)':>7} {'P(D)':>7} {'P(A)':>7} | "
            f"{'Pick':<6} | "
            f"{'xG H':>5} {'xG A':>5}"
        )
        print(header)
        print("-" * 100)

        for pred in predictions:
            match_str = f"{pred.home_team} vs {pred.away_team}"
            if len(match_str) > 44:
                match_str = match_str[:41] + "..."

            confidence_ind = self._get_confidence_indicator(pred.confidence)
            pick = f"{self._get_result_symbol(pred.predicted_result)}{confidence_ind}"

            row = (
                f"{match_str:<45} | "
                f"{self._format_probability(pred.prob_home):>7} "
                f"{self._format_probability(pred.prob_draw):>7} "
                f"{self._format_probability(pred.prob_away):>7} | "
                f"{pick:<6} | "
                f"{pred.lambda_home:>5.2f} {pred.lambda_away:>5.2f}"
            )
            print(row)

        print("-" * 100)
        print(f"Total matches: {len(predictions)}")
        print("Confidence: * = moderate, ** = high, *** = very high")
        print("=" * 100)

    def print_summary_statistics(
        self,
        predictions: List[MatchPrediction],
        title: str = "Summary Statistics"
    ):
        """
        Print summary statistics for predictions.

        Args:
            predictions: List of predictions
            title: Section title
        """
        print(f"\n{title}")
        print("-" * 40)

        # Count predictions by result
        home_wins = sum(1 for p in predictions if p.predicted_result == 'H')
        draws = sum(1 for p in predictions if p.predicted_result == 'D')
        away_wins = sum(1 for p in predictions if p.predicted_result == 'A')

        total = len(predictions)

        print(f"Predicted home wins: {home_wins} ({100*home_wins/total:.1f}%)")
        print(f"Predicted draws:     {draws} ({100*draws/total:.1f}%)")
        print(f"Predicted away wins: {away_wins} ({100*away_wins/total:.1f}%)")

        # Average probabilities
        avg_home_prob = np.mean([p.prob_home for p in predictions])
        avg_draw_prob = np.mean([p.prob_draw for p in predictions])
        avg_away_prob = np.mean([p.prob_away for p in predictions])

        print(f"\nAverage probabilities:")
        print(f"  Home: {self._format_probability(avg_home_prob)}")
        print(f"  Draw: {self._format_probability(avg_draw_prob)}")
        print(f"  Away: {self._format_probability(avg_away_prob)}")

        # Expected goals
        avg_home_xg = np.mean([p.lambda_home for p in predictions])
        avg_away_xg = np.mean([p.lambda_away for p in predictions])

        print(f"\nAverage expected goals:")
        print(f"  Home: {avg_home_xg:.2f}")
        print(f"  Away: {avg_away_xg:.2f}")
        print(f"  Total: {avg_home_xg + avg_away_xg:.2f}")

        # Confidence distribution
        high_conf = sum(1 for p in predictions if p.confidence > 0.1)
        print(f"\nHigh confidence predictions: {high_conf}/{total}")

    def print_metrics(
        self,
        metrics: EvaluationMetrics,
        title: str = "Evaluation Metrics"
    ):
        """
        Print evaluation metrics.

        Args:
            metrics: Evaluation metrics
            title: Section title
        """
        print(f"\n{title}")
        print("-" * 40)
        print(f"Samples evaluated: {metrics.n_samples}")
        print(f"Log loss:          {metrics.log_loss:.4f}")
        print(f"Brier score:       {metrics.brier_score:.4f}")
        print(f"Accuracy:          {metrics.accuracy:.4f} ({100*metrics.accuracy:.1f}%)")
        print(f"RPS:               {metrics.rps:.4f}")
        print(f"Calibration error: {metrics.calibration_error:.4f}")

        print(f"\nPer-class accuracy:")
        print(f"  Home wins: {metrics.accuracy_home:.4f}")
        print(f"  Draws:     {metrics.accuracy_draw:.4f}")
        print(f"  Away wins: {metrics.accuracy_away:.4f}")

    def export_csv(
        self,
        predictions: List[MatchPrediction],
        filename: str = "predictions.csv"
    ) -> Path:
        """
        Export predictions to CSV file.

        Args:
            predictions: List of predictions
            filename: Output filename

        Returns:
            Path to output file
        """
        filepath = self.output_dir / filename

        with open(filepath, 'w', newline='') as f:
            fieldnames = [
                'home_team', 'away_team',
                'prob_home', 'prob_draw', 'prob_away',
                'predicted_result', 'confidence',
                'lambda_home', 'lambda_away',
                'model_name'
            ]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

            for pred in predictions:
                writer.writerow({
                    'home_team': pred.home_team,
                    'away_team': pred.away_team,
                    'prob_home': round(pred.prob_home, 4),
                    'prob_draw': round(pred.prob_draw, 4),
                    'prob_away': round(pred.prob_away, 4),
                    'predicted_result': pred.predicted_result,
                    'confidence': round(pred.confidence, 4),
                    'lambda_home': round(pred.lambda_home, 2),
                    'lambda_away': round(pred.lambda_away, 2),
                    'model_name': pred.model_name,
                })

        print(f"Predictions exported to {filepath}")
        return filepath

    def export_json(
        self,
        predictions: List[MatchPrediction],
        filename: str = "predictions.json",
        include_metadata: bool = True
    ) -> Path:
        """
        Export predictions to JSON file.

        Args:
            predictions: List of predictions
            filename: Output filename
            include_metadata: Include generation metadata

        Returns:
            Path to output file
        """
        filepath = self.output_dir / filename

        data = {
            'predictions': [pred.to_dict() for pred in predictions]
        }

        if include_metadata:
            data['metadata'] = {
                'generated_at': datetime.now().isoformat(),
                'n_predictions': len(predictions),
                'model': predictions[0].model_name if predictions else None,
            }

        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)

        print(f"Predictions exported to {filepath}")
        return filepath

    def generate_full_report(
        self,
        predictions: List[MatchPrediction],
        metrics: EvaluationMetrics = None,
        title: str = "Football Match Predictions Report"
    ):
        """
        Generate a comprehensive report to console.

        Args:
            predictions: List of predictions
            metrics: Evaluation metrics (optional)
            title: Report title
        """
        print("\n" + "=" * 100)
        print(f" {title}")
        print(f" Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 100)

        # Disclaimer
        print("\nDISCLAIMER: These predictions are probabilistic estimates based on")
        print("historical data and statistical models. They do NOT guarantee outcomes.")
        print("Football matches involve significant uncertainty and unpredictability.")
        print("Use these predictions responsibly and at your own risk.")

        # Predictions table
        self.print_predictions_table(predictions, "Predicted Outcomes")

        # Summary statistics
        self.print_summary_statistics(predictions)

        # Metrics (if available)
        if metrics and metrics.n_samples > 0:
            self.print_metrics(metrics, "Historical Model Performance")

        # Export files
        print("\nExporting results...")
        self.export_csv(predictions)
        self.export_json(predictions)

        print("\n" + "=" * 100)
        print("Report complete.")
        print("=" * 100)


def plot_prediction_probabilities(
    predictions: List[MatchPrediction],
    output_path: Path = None
) -> Optional[Any]:
    """
    Create visualization of prediction probabilities.

    Args:
        predictions: List of predictions
        output_path: Path to save plot

    Returns:
        matplotlib figure if available
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available for plotting")
        return None

    n = len(predictions)
    fig, ax = plt.subplots(figsize=(14, max(6, n * 0.4)))

    # Prepare data
    matches = [f"{p.home_team} vs {p.away_team}" for p in predictions]
    if len(matches[0]) > 35:
        matches = [m[:32] + "..." if len(m) > 35 else m for m in matches]

    home_probs = [p.prob_home for p in predictions]
    draw_probs = [p.prob_draw for p in predictions]
    away_probs = [p.prob_away for p in predictions]

    y_pos = np.arange(n)

    # Stacked horizontal bar chart
    bars1 = ax.barh(y_pos, home_probs, color='#2ecc71', label='Home Win')
    bars2 = ax.barh(y_pos, draw_probs, left=home_probs, color='#3498db', label='Draw')
    bars3 = ax.barh(y_pos, away_probs, left=np.array(home_probs) + np.array(draw_probs),
                    color='#e74c3c', label='Away Win')

    # Labels
    ax.set_yticks(y_pos)
    ax.set_yticklabels(matches)
    ax.invert_yaxis()  # Top to bottom
    ax.set_xlabel('Probability')
    ax.set_title('Match Outcome Probabilities')
    ax.legend(loc='lower right')
    ax.set_xlim(0, 1)

    # Add probability labels
    for i, pred in enumerate(predictions):
        # Find the predicted outcome and mark it
        probs = [pred.prob_home, pred.prob_draw, pred.prob_away]
        max_idx = np.argmax(probs)
        if max_idx == 0:
            x_pos = pred.prob_home / 2
        elif max_idx == 1:
            x_pos = pred.prob_home + pred.prob_draw / 2
        else:
            x_pos = pred.prob_home + pred.prob_draw + pred.prob_away / 2

        ax.annotate(
            f'{probs[max_idx]*100:.0f}%',
            (x_pos, i),
            ha='center', va='center',
            fontsize=8, fontweight='bold', color='white'
        )

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved to {output_path}")

    return fig


def create_team_strength_plot(
    attack_strengths: Dict[str, float],
    defense_strengths: Dict[str, float],
    output_path: Path = None,
    top_n: int = 20
) -> Optional[Any]:
    """
    Plot team attack and defense strengths.

    Args:
        attack_strengths: Dictionary of attack strengths
        defense_strengths: Dictionary of defense strengths
        output_path: Path to save plot
        top_n: Number of top teams to show

    Returns:
        matplotlib figure if available
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available for plotting")
        return None

    # Combine and sort by overall strength
    teams = list(attack_strengths.keys())
    overall = {
        t: attack_strengths.get(t, 0) - defense_strengths.get(t, 0)
        for t in teams
    }

    # Sort by overall strength and take top N
    sorted_teams = sorted(teams, key=lambda t: overall[t], reverse=True)[:top_n]

    fig, ax = plt.subplots(figsize=(12, 8))

    y_pos = np.arange(len(sorted_teams))
    attack = [attack_strengths.get(t, 0) for t in sorted_teams]
    defense = [defense_strengths.get(t, 0) for t in sorted_teams]

    width = 0.35

    bars1 = ax.barh(y_pos - width/2, attack, width, color='#2ecc71', label='Attack')
    bars2 = ax.barh(y_pos + width/2, [-d for d in defense], width, color='#e74c3c', label='Defense (inverted)')

    ax.set_yticks(y_pos)
    ax.set_yticklabels(sorted_teams)
    ax.invert_yaxis()
    ax.set_xlabel('Strength Parameter')
    ax.set_title('Team Attack and Defense Strengths')
    ax.legend()
    ax.axvline(x=0, color='gray', linestyle='--', linewidth=0.5)
    ax.grid(axis='x', alpha=0.3)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Team strength plot saved to {output_path}")

    return fig
