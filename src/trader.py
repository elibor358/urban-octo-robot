"""
Trader classes for Zero Intelligence market simulation.
Implements ZI (unconstrained) and ZI-C (constrained) traders.
"""
import random
from typing import Optional


class Trader:
    """Base class for traders in the simulation."""

    def __init__(self, trader_id: int, trader_type: str, value: float):
        """
        Initialize a trader.

        Args:
            trader_id: Unique identifier for the trader
            trader_type: 'buyer' or 'seller'
            value: Valuation (for buyers) or cost (for sellers)
        """
        self.trader_id = trader_id
        self.trader_type = trader_type
        self.value = value
        self.active = True  # Whether trader still has units to trade

    def reset(self):
        """Reset trader for a new trading period."""
        self.active = True

    def get_bid_or_offer(self, min_price: float, max_price: float,
                         budget_constraint: bool) -> Optional[float]:
        """
        Generate a bid (for buyers) or offer (for sellers).

        Args:
            min_price: Minimum allowed price in the market
            max_price: Maximum allowed price in the market
            budget_constraint: Whether to enforce budget constraints

        Returns:
            A price, or None if trader is inactive
        """
        raise NotImplementedError("Subclasses must implement get_bid_or_offer")

    def execute_trade(self, price: float) -> float:
        """
        Execute a trade at the given price.

        Args:
            price: Trading price

        Returns:
            Surplus gained from the trade
        """
        self.active = False
        if self.trader_type == 'buyer':
            return self.value - price
        else:  # seller
            return price - self.value


class ZeroIntelligenceTrader(Trader):
    """
    Zero Intelligence trader that submits random bids/offers.
    Can operate with or without budget constraints.
    """

    def get_bid_or_offer(self, min_price: float, max_price: float,
                         budget_constraint: bool) -> Optional[float]:
        """
        Generate a random bid or offer.

        For ZI traders (no constraint): random price in [min_price, max_price]
        For ZI-C traders (with constraint):
            - Buyers: random price in [min_price, min(value, max_price)]
            - Sellers: random price in [max(cost, min_price), max_price]

        Args:
            min_price: Minimum allowed price in the market
            max_price: Maximum allowed price in the market
            budget_constraint: Whether to enforce budget constraints

        Returns:
            A random price, or None if trader is inactive
        """
        if not self.active:
            return None

        if budget_constraint:
            # ZI-C: Apply budget constraint
            if self.trader_type == 'buyer':
                # Buyers can't bid above their value
                upper_limit = min(self.value, max_price)
                if upper_limit < min_price:
                    return None  # Can't make a valid bid
                return random.uniform(min_price, upper_limit)
            else:  # seller
                # Sellers can't offer below their cost
                lower_limit = max(self.value, min_price)
                if lower_limit > max_price:
                    return None  # Can't make a valid offer
                return random.uniform(lower_limit, max_price)
        else:
            # ZI: No constraint, completely random
            return random.uniform(min_price, max_price)


class Buyer(ZeroIntelligenceTrader):
    """Buyer trader (convenience class)."""

    def __init__(self, trader_id: int, value: float):
        """
        Initialize a buyer.

        Args:
            trader_id: Unique identifier
            value: Maximum willingness to pay
        """
        super().__init__(trader_id, 'buyer', value)


class Seller(ZeroIntelligenceTrader):
    """Seller trader (convenience class)."""

    def __init__(self, trader_id: int, cost: float):
        """
        Initialize a seller.

        Args:
            trader_id: Unique identifier
            cost: Minimum cost to sell
        """
        super().__init__(trader_id, 'seller', cost)
