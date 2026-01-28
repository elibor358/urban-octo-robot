#!/usr/bin/env python3
"""
Football Match Prediction CLI.

Predicts match outcomes (Home/Draw/Away) using statistical models
and machine learning, with calibrated probabilities.

Models available:
- poisson: Independent Poisson model (Maher 1982)
- dixon_coles: Dixon-Coles with correlation adjustment
- elo_logit: Elo ratings with logistic regression
- ml_ensemble: Gradient boosting ensemble
- all: Run all models and show comparison

Usage:
    python predict_fixtures.py --fixtures fixtures.json --data data/
    python predict_fixtures.py --train --evaluate --model dixon_coles
    python predict_fixtures.py --generate-sample-data

References:
    - Maher (1982): Modelling association football scores
    - Dixon & Coles (1997): Modelling Association Football Scores
    - Hvattum & Arntzen (2010): Using ELO ratings for match result prediction
"""

import argparse
import json
import sys
from datetime import date, datetime
from pathlib import Path
from typing import List, Dict, Any, Optional

import numpy as np

# Set random seed for reproducibility
np.random.seed(42)

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.football.data_loading import (
    MatchDataLoader,
    Match,
    generate_synthetic_data,
    save_synthetic_data_csv,
)
from src.football.features import FeatureEngineer
from src.football.models.base import BaseMatchPredictor, MatchPrediction
from src.football.models.poisson_maher import PoissonMaherModel
from src.football.models.dixon_coles import DixonColesModel
from src.football.models.elo_logit import EloLogitModel
from src.football.models.ml_ensemble import MLEnsembleModel
from src.football.evaluation import ModelEvaluator, EvaluationMetrics
from src.football.calibration import ProbabilityCalibrator, plot_calibration_curve
from src.football.reporting import (
    ResultsReporter,
    plot_prediction_probabilities,
    create_team_strength_plot,
)


# Default fixtures from the request
DEFAULT_FIXTURES = [
    {"home": "Athletic Bilbao", "away": "Sporting CP"},
    {"home": "Liverpool", "away": "FK Qarabag"},
    {"home": "Barcelona", "away": "Copenhagen"},
    {"home": "Monaco", "away": "Juventus"},
    {"home": "Ajax", "away": "Olympiakos"},
    {"home": "Paris Saint-Germain", "away": "Newcastle"},
    {"home": "Borussia Dortmund", "away": "Inter Milan"},
    {"home": "Napoli", "away": "Chelsea"},
    {"home": "Eintracht Frankfurt", "away": "Tottenham"},
    {"home": "Atletico Madrid", "away": "Bodo/Glimt"},
    {"home": "Bayer Leverkusen", "away": "Villarreal"},
    {"home": "Arsenal", "away": "Kairat Almaty"},
    {"home": "Paphos", "away": "Slavia Prague"},
    {"home": "Manchester City", "away": "Galatasaray"},
    {"home": "Club Brugge", "away": "Marseille"},
    {"home": "Benfica", "away": "Real Madrid"},
    {"home": "Union Saint-Gilloise", "away": "Atalanta"},
    {"home": "PSV Eindhoven", "away": "Bayern Munich"},
]


def load_config(config_path: Path) -> Dict[str, Any]:
    """Load configuration from YAML or JSON file."""
    import yaml

    with open(config_path, 'r') as f:
        if config_path.suffix in ['.yaml', '.yml']:
            return yaml.safe_load(f)
        else:
            return json.load(f)


def get_model(model_name: str, config: Dict[str, Any] = None) -> BaseMatchPredictor:
    """
    Get a model instance by name.

    Args:
        model_name: Name of the model
        config: Optional configuration dictionary

    Returns:
        Model instance
    """
    config = config or {}
    model_config = config.get('models', {}).get(model_name, {})

    if model_name == 'poisson' or model_name == 'poisson_maher':
        return PoissonMaherModel(
            max_goals=model_config.get('max_goals', 8),
            regularization=model_config.get('regularization', 0.001),
        )
    elif model_name == 'dixon_coles' or model_name == 'dc':
        return DixonColesModel(
            max_goals=model_config.get('max_goals', 8),
            xi=model_config.get('xi', 0.0018),
            regularization=model_config.get('regularization', 0.001),
        )
    elif model_name == 'elo_logit' or model_name == 'elo':
        return EloLogitModel(
            initial_elo=model_config.get('initial_elo', 1500.0),
            k_factor=model_config.get('k_factor', 20.0),
            home_advantage_elo=model_config.get('home_advantage', 100.0),
        )
    elif model_name == 'ml_ensemble' or model_name == 'ensemble':
        return MLEnsembleModel(
            n_estimators=model_config.get('n_estimators', 100),
            learning_rate=model_config.get('learning_rate', 0.1),
            max_depth=model_config.get('max_depth', 5),
            use_statistical_models=model_config.get('use_statistical_models', True),
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")


def load_data(
    data_dir: Path,
    fixtures_path: Path = None,
    season_cutoff: str = None
) -> tuple:
    """
    Load training data and fixtures.

    Args:
        data_dir: Directory with CSV files
        fixtures_path: Path to fixtures JSON (optional)
        season_cutoff: Date cutoff for training data (YYYY-MM-DD)

    Returns:
        (matches, fixtures) tuple
    """
    loader = MatchDataLoader(data_dir)

    # Load all CSV files in directory
    if data_dir.exists():
        loader.load_directory(data_dir)
        print(f"Loaded {len(loader.matches)} matches from {data_dir}")
    else:
        print(f"Warning: Data directory {data_dir} not found")
        print("Generating synthetic data for demonstration...")
        loader.matches = generate_synthetic_data(n_teams=20, n_seasons=3)
        print(f"Generated {len(loader.matches)} synthetic matches")

    # Apply date cutoff
    if season_cutoff:
        cutoff_date = datetime.strptime(season_cutoff, '%Y-%m-%d').date()
        original_count = len(loader.matches)
        loader.matches = [m for m in loader.matches if m.date <= cutoff_date]
        print(f"Applied cutoff {season_cutoff}: {original_count} -> {len(loader.matches)} matches")

    # Load fixtures
    if fixtures_path and fixtures_path.exists():
        fixtures = loader.load_fixtures_json(fixtures_path)
        print(f"Loaded {len(fixtures)} fixtures from {fixtures_path}")
    else:
        # Use default fixtures
        fixtures = []
        for item in DEFAULT_FIXTURES:
            fixture = Match(
                date=date.today(),
                home_team=loader._standardize_team_name(item['home']),
                away_team=loader._standardize_team_name(item['away']),
                league='UCL',
                season='2025-26',
            )
            fixtures.append(fixture)
        print(f"Using {len(fixtures)} default fixtures")

    return loader.get_completed_matches(), fixtures


def train_and_predict(
    model: BaseMatchPredictor,
    matches: List[Match],
    fixtures: List[Match],
    calibrate: bool = True
) -> tuple:
    """
    Train model and make predictions.

    Args:
        model: Model instance
        matches: Training matches
        fixtures: Fixtures to predict
        calibrate: Whether to calibrate probabilities

    Returns:
        (predictions, metrics) tuple
    """
    print(f"\nTraining {model.name}...")

    # Split data for calibration
    split_idx = int(len(matches) * 0.8)
    train_matches = matches[:split_idx]
    cal_matches = matches[split_idx:]

    # Fit model
    model.fit(train_matches)

    # Calibrate if requested
    calibrator = None
    if calibrate and len(cal_matches) > 20:
        print("Calibrating probabilities...")
        cal_predictions = model.predict_batch(cal_matches)
        calibrator = ProbabilityCalibrator(method='isotonic')
        calibrator.fit(cal_predictions, cal_matches)

    # Make predictions
    print("Making predictions...")
    predictions = model.predict_batch(fixtures)

    # Apply calibration
    if calibrator and calibrator.is_fitted:
        predictions = calibrator.calibrate_predictions(predictions)

    # Evaluate on holdout set
    metrics = None
    if len(cal_matches) > 0:
        evaluator = ModelEvaluator()
        test_predictions = model.predict_batch(cal_matches)
        if calibrator and calibrator.is_fitted:
            test_predictions = calibrator.calibrate_predictions(test_predictions)
        metrics = evaluator.evaluate_predictions(test_predictions, cal_matches)

    return predictions, metrics


def run_all_models(
    matches: List[Match],
    fixtures: List[Match],
    config: Dict[str, Any] = None
) -> Dict[str, List[MatchPrediction]]:
    """
    Run all available models and return predictions.

    Args:
        matches: Training matches
        fixtures: Fixtures to predict
        config: Configuration dictionary

    Returns:
        Dictionary mapping model name to predictions
    """
    results = {}

    model_names = ['poisson', 'dixon_coles', 'elo_logit', 'ml_ensemble']

    for name in model_names:
        try:
            model = get_model(name, config)
            predictions, _ = train_and_predict(model, matches, fixtures)
            results[name] = predictions
        except Exception as e:
            print(f"Error running {name}: {e}")

    return results


def evaluate_models(
    matches: List[Match],
    config: Dict[str, Any] = None
):
    """
    Evaluate all models using cross-validation.

    Args:
        matches: All available matches
        config: Configuration dictionary
    """
    from src.football.models.poisson_maher import PoissonMaherModel
    from src.football.models.dixon_coles import DixonColesModel
    from src.football.models.elo_logit import EloLogitModel

    evaluator = ModelEvaluator(
        min_train_matches=100,
        n_folds=5
    )

    model_classes = [PoissonMaherModel, DixonColesModel, EloLogitModel]
    model_names = ['Poisson/Maher', 'Dixon-Coles', 'Elo-Logit']

    results = evaluator.compare_models(model_classes, model_names, matches)

    return results


def generate_sample_data(output_dir: Path):
    """Generate sample data for demonstration."""
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / 'synthetic_matches.csv'
    save_synthetic_data_csv(csv_path, n_teams=20, n_seasons=3)

    # Also create a fixtures file
    fixtures_path = output_dir / 'fixtures.json'
    with open(fixtures_path, 'w') as f:
        json.dump(DEFAULT_FIXTURES, f, indent=2)

    print(f"Generated sample data in {output_dir}")
    print(f"  - {csv_path}")
    print(f"  - {fixtures_path}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Football Match Prediction System',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Predict fixtures using default data
  python predict_fixtures.py

  # Use specific data and fixtures
  python predict_fixtures.py --data data/ --fixtures fixtures.json

  # Train and evaluate a specific model
  python predict_fixtures.py --model dixon_coles --evaluate

  # Compare all models
  python predict_fixtures.py --model all --evaluate

  # Generate sample data
  python predict_fixtures.py --generate-sample-data

  # Export model
  python predict_fixtures.py --model ml_ensemble --export-model model.pkl
        """
    )

    # Data arguments
    parser.add_argument(
        '--data', '-d',
        type=Path,
        default=Path('data'),
        help='Directory containing match data CSV files'
    )
    parser.add_argument(
        '--fixtures', '-f',
        type=Path,
        default=None,
        help='JSON file with fixtures to predict'
    )
    parser.add_argument(
        '--config', '-c',
        type=Path,
        default=None,
        help='Configuration file (YAML or JSON)'
    )

    # Model arguments
    parser.add_argument(
        '--model', '-m',
        type=str,
        default='dixon_coles',
        choices=['poisson', 'dixon_coles', 'elo_logit', 'ml_ensemble', 'all'],
        help='Model to use for predictions'
    )
    parser.add_argument(
        '--no-calibrate',
        action='store_true',
        help='Disable probability calibration'
    )

    # Training arguments
    parser.add_argument(
        '--train',
        action='store_true',
        help='Train model (implied if making predictions)'
    )
    parser.add_argument(
        '--evaluate',
        action='store_true',
        help='Evaluate model using cross-validation'
    )
    parser.add_argument(
        '--season-cutoff',
        type=str,
        default=None,
        help='Date cutoff for training data (YYYY-MM-DD)'
    )

    # Export arguments
    parser.add_argument(
        '--export-model',
        type=Path,
        default=None,
        help='Export trained model to file'
    )
    parser.add_argument(
        '--load-model',
        type=Path,
        default=None,
        help='Load pre-trained model from file'
    )

    # Output arguments
    parser.add_argument(
        '--output', '-o',
        type=Path,
        default=Path('results'),
        help='Output directory for results'
    )
    parser.add_argument(
        '--plot',
        action='store_true',
        help='Generate visualization plots'
    )

    # Utility arguments
    parser.add_argument(
        '--generate-sample-data',
        action='store_true',
        help='Generate synthetic sample data'
    )
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Verbose output'
    )

    args = parser.parse_args()

    # Handle sample data generation
    if args.generate_sample_data:
        generate_sample_data(args.data)
        return

    # Load configuration
    config = {}
    if args.config and args.config.exists():
        config = load_config(args.config)

    # Load data
    matches, fixtures = load_data(
        args.data,
        args.fixtures,
        args.season_cutoff
    )

    if len(matches) < 10:
        print("Error: Not enough match data. Use --generate-sample-data first.")
        sys.exit(1)

    # Sort matches by date
    matches = sorted(matches, key=lambda m: m.date)

    # Initialize reporter
    reporter = ResultsReporter(args.output)

    # Evaluation mode
    if args.evaluate:
        print("\n" + "=" * 60)
        print(" Model Evaluation (Time-Series Cross-Validation)")
        print("=" * 60)
        evaluate_models(matches, config)

    # Prediction mode
    if args.model == 'all':
        # Run all models
        all_predictions = run_all_models(matches, fixtures, config)

        # Show comparison
        print("\n" + "=" * 80)
        print(" Model Comparison")
        print("=" * 80)

        for model_name, preds in all_predictions.items():
            reporter.print_predictions_table(preds, f"{model_name} Predictions")

        # Use ensemble average for final output
        if all_predictions:
            # Average probabilities across models
            final_predictions = []
            first_preds = list(all_predictions.values())[0]

            for i, pred in enumerate(first_preds):
                avg_probs = np.zeros(3)
                for model_preds in all_predictions.values():
                    avg_probs += model_preds[i].probabilities

                avg_probs /= len(all_predictions)

                result_map = {0: 'H', 1: 'D', 2: 'A'}
                final_pred = MatchPrediction(
                    home_team=pred.home_team,
                    away_team=pred.away_team,
                    prob_home=avg_probs[0],
                    prob_draw=avg_probs[1],
                    prob_away=avg_probs[2],
                    predicted_result=result_map[np.argmax(avg_probs)],
                    lambda_home=pred.lambda_home,
                    lambda_away=pred.lambda_away,
                    model_name='ensemble_average',
                )
                final_predictions.append(final_pred)

            reporter.generate_full_report(final_predictions)

    else:
        # Single model
        if args.load_model and args.load_model.exists():
            print(f"Loading model from {args.load_model}...")
            model = BaseMatchPredictor.load(args.load_model)
            predictions = model.predict_batch(fixtures)
            metrics = None
        else:
            model = get_model(args.model, config)
            predictions, metrics = train_and_predict(
                model,
                matches,
                fixtures,
                calibrate=not args.no_calibrate
            )

            # Export model if requested
            if args.export_model:
                model.save(args.export_model)

        # Generate report
        reporter.generate_full_report(predictions, metrics)

        # Generate plots
        if args.plot:
            try:
                print("\nGenerating plots...")

                # Prediction probabilities
                plot_prediction_probabilities(
                    predictions,
                    args.output / 'prediction_probabilities.png'
                )

                # Team strengths (for Poisson-based models)
                if hasattr(model, 'get_team_strengths'):
                    strengths = model.get_team_strengths()
                    if 'attack' in strengths and 'defense' in strengths:
                        create_team_strength_plot(
                            strengths['attack'],
                            strengths['defense'],
                            args.output / 'team_strengths.png'
                        )

                # Calibration curve (if we have holdout data)
                if metrics and metrics.n_samples > 20:
                    holdout_matches = matches[int(len(matches) * 0.8):]
                    holdout_preds = model.predict_batch(holdout_matches)
                    plot_calibration_curve(
                        holdout_preds,
                        holdout_matches,
                        args.output / 'calibration_curve.png'
                    )

            except Exception as e:
                print(f"Warning: Could not generate plots: {e}")

    print("\nDone!")


if __name__ == '__main__':
    main()
