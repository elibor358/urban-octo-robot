"""
ENGIE Unlevered Beta Analysis - Scripts Package

This package contains modules for computing unlevered beta from peer group analysis.

Modules:
- data_collection: Download market data (prices, index)
- beta_regression: Compute equity betas via OLS regression
- unlevering_analysis: Unlever and re-lever betas using Hamada formula
- report_generator: Generate tables, charts, and reports

Author: Claude Code
Date: 2025-11-14
"""

__version__ = '1.0.0'
__author__ = 'Claude Code'

__all__ = [
    'MarketDataCollector',
    'BetaRegression',
    'UnleveringAnalysis',
    'ReportGenerator'
]

from .data_collection import MarketDataCollector
from .beta_regression import BetaRegression
from .unlevering_analysis import UnleveringAnalysis
from .report_generator import ReportGenerator
