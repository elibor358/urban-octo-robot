"""
Football Match Prediction System.

A modular system for predicting football match outcomes using statistical
models and machine learning, grounded in sports analytics research.

Models implemented:
- Poisson/Maher (1982): Independent Poisson model for goals
- Dixon-Coles (1997): Correlation adjustment + time decay
- Elo-Logit (Hvattum & Arntzen 2010): Elo ratings with logistic regression
- ML Ensemble: Gradient boosting with calibrated probabilities

References:
- Maher, M.J. (1982). Modelling association football scores.
- Dixon, M.J. & Coles, S.G. (1997). Modelling Association Football Scores
  and Inefficiencies in the Football Betting Market.
- Hvattum, L.M. & Arntzen, H. (2010). Using ELO ratings for match result
  prediction in association football.
- Rue, H. & Salvesen, O. (2000). Prediction and Retrospective Analysis
  of Soccer Matches in a League.
"""

__version__ = "1.0.0"
__author__ = "Football Prediction System"

from .data_loading import MatchDataLoader, Match
from .features import FeatureEngineer
from .evaluation import ModelEvaluator
from .calibration import ProbabilityCalibrator
from .reporting import ResultsReporter

__all__ = [
    "MatchDataLoader",
    "Match",
    "FeatureEngineer",
    "ModelEvaluator",
    "ProbabilityCalibrator",
    "ResultsReporter",
]
