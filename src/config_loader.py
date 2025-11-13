"""
Configuration loader for Zero Intelligence Traders simulation.
Supports loading configuration from YAML files.
"""
import yaml
from typing import Dict, List, Any


class SimulationConfig:
    """Configuration for a market simulation."""

    def __init__(self, config_dict: Dict[str, Any]):
        """
        Initialize configuration from dictionary.

        Args:
            config_dict: Dictionary containing configuration parameters
        """
        # Market parameters
        self.min_price = config_dict.get('min_price', 1)
        self.max_price = config_dict.get('max_price', 200)
        self.budget_constraint = config_dict.get('budget_constraint', True)

        # Simulation parameters
        self.num_periods = config_dict.get('num_periods', 1000)
        self.max_rounds_per_period = config_dict.get('max_rounds_per_period', 100)

        # Trader configuration
        self.buyers = config_dict.get('buyers', [])
        self.sellers = config_dict.get('sellers', [])

        # Output configuration
        self.output_file = config_dict.get('output_file', 'results.png')
        self.show_plots = config_dict.get('show_plots', True)
        self.verbose = config_dict.get('verbose', False)

    @classmethod
    def from_file(cls, filepath: str) -> 'SimulationConfig':
        """
        Load configuration from YAML file.

        Args:
            filepath: Path to configuration file

        Returns:
            SimulationConfig instance
        """
        with open(filepath, 'r') as f:
            config_dict = yaml.safe_load(f)
        return cls(config_dict)

    def validate(self) -> bool:
        """
        Validate configuration parameters.

        Returns:
            True if valid, raises ValueError otherwise
        """
        if self.min_price >= self.max_price:
            raise ValueError("min_price must be less than max_price")

        if self.num_periods <= 0:
            raise ValueError("num_periods must be positive")

        if len(self.buyers) == 0 or len(self.sellers) == 0:
            raise ValueError("Must have at least one buyer and one seller")

        return True
