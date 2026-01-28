"""
Football prediction models.

This package contains implementations of various statistical and ML models
for predicting football match outcomes.
"""

from .base import BaseMatchPredictor
from .poisson_maher import PoissonMaherModel
from .dixon_coles import DixonColesModel
from .elo_logit import EloLogitModel
from .ml_ensemble import MLEnsembleModel

__all__ = [
    "BaseMatchPredictor",
    "PoissonMaherModel",
    "DixonColesModel",
    "EloLogitModel",
    "MLEnsembleModel",
]
