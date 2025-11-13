"""
Double auction market mechanism for Zero Intelligence traders.
"""
import random
from typing import List, Tuple, Optional
from src.trader import Trader


class DoubleAuction:
    """Double auction market mechanism."""

    def __init__(self, buyers: List[Trader], sellers: List[Trader],
                 min_price: float, max_price: float, budget_constraint: bool):
        """
        Initialize the double auction market.

        Args:
            buyers: List of buyer traders
            sellers: List of seller traders
            min_price: Minimum allowed price
            max_price: Maximum allowed price
            budget_constraint: Whether to enforce budget constraints
        """
        self.buyers = buyers
        self.sellers = sellers
        self.min_price = min_price
        self.max_price = max_price
        self.budget_constraint = budget_constraint

        # Trading history
        self.trades = []  # List of (buyer_id, seller_id, price, buyer_surplus, seller_surplus)

    def reset_period(self):
        """Reset all traders for a new trading period."""
        for buyer in self.buyers:
            buyer.reset()
        for seller in self.sellers:
            seller.reset()
        self.trades = []

    def run_period(self, max_rounds: int = 100) -> List[Tuple]:
        """
        Run a single trading period.

        Args:
            max_rounds: Maximum number of trading rounds

        Returns:
            List of trades that occurred
        """
        self.reset_period()

        for round_num in range(max_rounds):
            trade = self.run_round()
            if trade is None:
                break  # No more trades possible

        return self.trades

    def run_round(self) -> Optional[Tuple]:
        """
        Run a single trading round.

        Returns:
            Trade tuple if a trade occurred, None otherwise
        """
        # Collect bids from active buyers
        bids = []
        for buyer in self.buyers:
            if buyer.active:
                bid = buyer.get_bid_or_offer(self.min_price, self.max_price,
                                             self.budget_constraint)
                if bid is not None:
                    bids.append((buyer, bid))

        # Collect offers from active sellers
        offers = []
        for seller in self.sellers:
            if seller.active:
                offer = seller.get_bid_or_offer(self.min_price, self.max_price,
                                                self.budget_constraint)
                if offer is not None:
                    offers.append((seller, offer))

        # Check if trade is possible
        if not bids or not offers:
            return None

        # Find highest bid and lowest offer
        buyer, highest_bid = max(bids, key=lambda x: x[1])
        seller, lowest_offer = min(offers, key=lambda x: x[1])

        # Trade occurs if bid >= offer
        if highest_bid >= lowest_offer:
            # Trading price is the average of bid and offer
            # (This is one common convention; could also use bid or offer)
            trade_price = (highest_bid + lowest_offer) / 2.0

            # Execute trade
            buyer_surplus = buyer.execute_trade(trade_price)
            seller_surplus = seller.execute_trade(trade_price)

            trade = (buyer.trader_id, seller.trader_id, trade_price,
                    buyer_surplus, seller_surplus)
            self.trades.append(trade)

            return trade

        return None

    def get_actual_surplus(self) -> float:
        """
        Calculate total surplus from all trades.

        Returns:
            Total surplus (sum of buyer and seller surplus)
        """
        total_surplus = 0.0
        for trade in self.trades:
            buyer_surplus = trade[3]
            seller_surplus = trade[4]
            total_surplus += buyer_surplus + seller_surplus
        return total_surplus

    @staticmethod
    def calculate_theoretical_max_surplus(buyers: List[Trader],
                                         sellers: List[Trader]) -> float:
        """
        Calculate theoretical maximum surplus with perfect allocation.

        This is achieved by matching buyers with highest values to
        sellers with lowest costs, as long as value >= cost.

        Args:
            buyers: List of buyer traders
            sellers: List of seller traders

        Returns:
            Maximum possible surplus
        """
        # Sort buyers by value (descending)
        sorted_buyers = sorted(buyers, key=lambda b: b.value, reverse=True)
        # Sort sellers by cost (ascending)
        sorted_sellers = sorted(sellers, key=lambda s: s.value)

        max_surplus = 0.0
        for buyer, seller in zip(sorted_buyers, sorted_sellers):
            if buyer.value >= seller.value:  # Efficient trade
                max_surplus += buyer.value - seller.value
            else:
                break  # No more efficient trades possible

        return max_surplus

    def get_allocative_efficiency(self) -> float:
        """
        Calculate allocative efficiency as a percentage.

        Efficiency = (Actual Surplus / Theoretical Max Surplus) * 100

        Returns:
            Allocative efficiency percentage
        """
        max_surplus = self.calculate_theoretical_max_surplus(
            self.buyers, self.sellers)

        if max_surplus == 0:
            return 100.0 if len(self.trades) == 0 else 0.0

        actual_surplus = self.get_actual_surplus()
        return (actual_surplus / max_surplus) * 100.0
