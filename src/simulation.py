"""
Simulation runner for Zero Intelligence Traders market experiments.
"""
from typing import List, Dict, Any
from src.trader import Buyer, Seller, Trader
from src.market import DoubleAuction
from src.config_loader import SimulationConfig


class MarketSimulation:
    """Runs market simulation with zero intelligence traders."""

    def __init__(self, config: SimulationConfig):
        """
        Initialize simulation from configuration.

        Args:
            config: SimulationConfig instance
        """
        self.config = config
        config.validate()

        # Create traders from configuration
        self.buyers = self._create_buyers(config.buyers)
        self.sellers = self._create_sellers(config.sellers)

        # Create market
        self.market = DoubleAuction(
            self.buyers, self.sellers,
            config.min_price, config.max_price,
            config.budget_constraint
        )

        # Results storage
        self.results = {
            'efficiencies': [],
            'surpluses': [],
            'num_trades': [],
            'prices': [],
            'theoretical_max_surplus': None
        }

    def _create_buyers(self, buyer_configs: List[Dict]) -> List[Buyer]:
        """Create buyer instances from configuration."""
        buyers = []
        trader_id = 0
        for config in buyer_configs:
            value = config['value']
            count = config.get('count', 1)
            for _ in range(count):
                buyers.append(Buyer(trader_id, value))
                trader_id += 1
        return buyers

    def _create_sellers(self, seller_configs: List[Dict]) -> List[Seller]:
        """Create seller instances from configuration."""
        sellers = []
        trader_id = 1000  # Start seller IDs at 1000 to distinguish from buyers
        for config in seller_configs:
            cost = config['cost']
            count = config.get('count', 1)
            for _ in range(count):
                sellers.append(Seller(trader_id, cost))
                trader_id += 1
        return sellers

    def run(self) -> Dict[str, Any]:
        """
        Run the complete simulation.

        Returns:
            Dictionary containing simulation results
        """
        # Calculate theoretical maximum surplus once
        theoretical_max = DoubleAuction.calculate_theoretical_max_surplus(
            self.buyers, self.sellers)
        self.results['theoretical_max_surplus'] = theoretical_max

        if self.config.verbose:
            print(f"Running simulation with {len(self.buyers)} buyers and "
                  f"{len(self.sellers)} sellers")
            print(f"Budget constraint: {self.config.budget_constraint}")
            print(f"Price range: [{self.config.min_price}, {self.config.max_price}]")
            print(f"Theoretical max surplus: {theoretical_max:.2f}")
            print(f"Running {self.config.num_periods} periods...\n")

        # Run periods
        for period in range(self.config.num_periods):
            self._run_period(period)

        # Calculate summary statistics
        self._calculate_summary_stats()

        return self.results

    def _run_period(self, period_num: int):
        """Run a single trading period."""
        trades = self.market.run_period(self.config.max_rounds_per_period)

        # Record results
        efficiency = self.market.get_allocative_efficiency()
        surplus = self.market.get_actual_surplus()
        num_trades = len(trades)
        prices = [trade[2] for trade in trades]

        self.results['efficiencies'].append(efficiency)
        self.results['surpluses'].append(surplus)
        self.results['num_trades'].append(num_trades)
        self.results['prices'].extend(prices)

        if self.config.verbose and period_num % 100 == 0:
            print(f"Period {period_num}: {num_trades} trades, "
                  f"efficiency = {efficiency:.2f}%, surplus = {surplus:.2f}")

    def _calculate_summary_stats(self):
        """Calculate summary statistics from results."""
        efficiencies = self.results['efficiencies']
        surpluses = self.results['surpluses']
        num_trades = self.results['num_trades']

        self.results['mean_efficiency'] = sum(efficiencies) / len(efficiencies)
        self.results['mean_surplus'] = sum(surpluses) / len(surpluses)
        self.results['mean_num_trades'] = sum(num_trades) / len(num_trades)

        if self.results['prices']:
            self.results['mean_price'] = sum(self.results['prices']) / len(self.results['prices'])
        else:
            self.results['mean_price'] = 0.0

        if self.config.verbose:
            print("\n" + "=" * 60)
            print("SIMULATION RESULTS")
            print("=" * 60)
            print(f"Mean Allocative Efficiency: {self.results['mean_efficiency']:.2f}%")
            print(f"Mean Surplus: {self.results['mean_surplus']:.2f}")
            print(f"Mean Trades per Period: {self.results['mean_num_trades']:.2f}")
            print(f"Mean Price: {self.results['mean_price']:.2f}")
            print("=" * 60)
