"""
Feature engineering module for football match prediction.

Computes various features including:
- Team attack/defense strengths
- Elo ratings with home advantage adjustment
- Rolling form statistics
- Rest days
- Head-to-head records
"""

from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import List, Dict, Optional, Tuple, Any
from collections import defaultdict
import numpy as np

from .data_loading import Match


@dataclass
class TeamStats:
    """Statistics for a single team."""
    name: str
    matches_played: int = 0
    wins: int = 0
    draws: int = 0
    losses: int = 0
    goals_for: int = 0
    goals_against: int = 0
    points: int = 0
    elo: float = 1500.0
    attack_strength: float = 0.0
    defense_strength: float = 0.0

    @property
    def goal_difference(self) -> int:
        return self.goals_for - self.goals_against

    @property
    def avg_goals_for(self) -> float:
        return self.goals_for / max(self.matches_played, 1)

    @property
    def avg_goals_against(self) -> float:
        return self.goals_against / max(self.matches_played, 1)


@dataclass
class MatchFeatures:
    """
    Feature vector for a single match.

    Contains all engineered features used for prediction.
    """
    # Team identifiers
    home_team: str
    away_team: str
    match_date: date

    # Elo features
    home_elo: float = 1500.0
    away_elo: float = 1500.0
    elo_diff: float = 0.0

    # Strength features (from Poisson model)
    home_attack: float = 0.0
    home_defense: float = 0.0
    away_attack: float = 0.0
    away_defense: float = 0.0

    # Form features (rolling window)
    home_form_goals_for: float = 0.0
    home_form_goals_against: float = 0.0
    home_form_points: float = 0.0
    away_form_goals_for: float = 0.0
    away_form_goals_against: float = 0.0
    away_form_points: float = 0.0

    # Rest days
    home_rest_days: int = 7
    away_rest_days: int = 7

    # Head-to-head
    h2h_home_wins: int = 0
    h2h_draws: int = 0
    h2h_away_wins: int = 0
    h2h_home_goals: float = 0.0
    h2h_away_goals: float = 0.0

    # Market odds (if available)
    home_odds: Optional[float] = None
    draw_odds: Optional[float] = None
    away_odds: Optional[float] = None

    # Odds-implied probabilities
    implied_home_prob: Optional[float] = None
    implied_draw_prob: Optional[float] = None
    implied_away_prob: Optional[float] = None

    # Expected goals (from Poisson model)
    lambda_home: float = 1.4
    lambda_away: float = 1.1

    def to_vector(self, include_odds: bool = False) -> np.ndarray:
        """Convert to feature vector for ML models."""
        features = [
            self.elo_diff,
            self.home_elo,
            self.away_elo,
            self.home_attack,
            self.home_defense,
            self.away_attack,
            self.away_defense,
            self.home_form_goals_for,
            self.home_form_goals_against,
            self.home_form_points,
            self.away_form_goals_for,
            self.away_form_goals_against,
            self.away_form_points,
            self.home_rest_days,
            self.away_rest_days,
            self.h2h_home_wins,
            self.h2h_draws,
            self.h2h_away_wins,
            self.lambda_home,
            self.lambda_away,
        ]

        if include_odds and self.implied_home_prob is not None:
            features.extend([
                self.implied_home_prob,
                self.implied_draw_prob,
                self.implied_away_prob,
            ])

        return np.array(features)

    @staticmethod
    def feature_names(include_odds: bool = False) -> List[str]:
        """Get feature names for the vector."""
        names = [
            'elo_diff',
            'home_elo',
            'away_elo',
            'home_attack',
            'home_defense',
            'away_attack',
            'away_defense',
            'home_form_gf',
            'home_form_ga',
            'home_form_pts',
            'away_form_gf',
            'away_form_ga',
            'away_form_pts',
            'home_rest_days',
            'away_rest_days',
            'h2h_home_wins',
            'h2h_draws',
            'h2h_away_wins',
            'lambda_home',
            'lambda_away',
        ]

        if include_odds:
            names.extend([
                'implied_home_prob',
                'implied_draw_prob',
                'implied_away_prob',
            ])

        return names

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'home_team': self.home_team,
            'away_team': self.away_team,
            'match_date': self.match_date.isoformat() if self.match_date else None,
            'home_elo': self.home_elo,
            'away_elo': self.away_elo,
            'elo_diff': self.elo_diff,
            'home_attack': self.home_attack,
            'home_defense': self.home_defense,
            'away_attack': self.away_attack,
            'away_defense': self.away_defense,
            'home_form_goals_for': self.home_form_goals_for,
            'home_form_goals_against': self.home_form_goals_against,
            'home_form_points': self.home_form_points,
            'away_form_goals_for': self.away_form_goals_for,
            'away_form_goals_against': self.away_form_goals_against,
            'away_form_points': self.away_form_points,
            'home_rest_days': self.home_rest_days,
            'away_rest_days': self.away_rest_days,
            'lambda_home': self.lambda_home,
            'lambda_away': self.lambda_away,
        }


class EloRatingSystem:
    """
    Elo rating system for football teams.

    Based on the approach in Hvattum & Arntzen (2010),
    with adjustments for home advantage and goal difference.
    """

    def __init__(
        self,
        initial_rating: float = 1500.0,
        k_factor: float = 20.0,
        home_advantage: float = 100.0,
        goal_diff_weight: float = 0.5
    ):
        """
        Initialize Elo system.

        Args:
            initial_rating: Starting Elo for new teams
            k_factor: K-factor for rating updates
            home_advantage: Elo points added for home team
            goal_diff_weight: Weight for goal difference multiplier
        """
        self.initial_rating = initial_rating
        self.k_factor = k_factor
        self.home_advantage = home_advantage
        self.goal_diff_weight = goal_diff_weight
        self.ratings: Dict[str, float] = {}
        self.history: Dict[str, List[Tuple[date, float]]] = defaultdict(list)

    def get_rating(self, team: str) -> float:
        """Get current Elo rating for a team."""
        if team not in self.ratings:
            self.ratings[team] = self.initial_rating
        return self.ratings[team]

    def expected_result(self, home_elo: float, away_elo: float) -> Tuple[float, float]:
        """
        Calculate expected result probabilities.

        Args:
            home_elo: Home team Elo (already includes home advantage)
            away_elo: Away team Elo

        Returns:
            (expected_home, expected_away) probabilities
        """
        diff = home_elo - away_elo
        expected_home = 1 / (1 + 10 ** (-diff / 400))
        expected_away = 1 - expected_home
        return expected_home, expected_away

    def _goal_diff_multiplier(self, goal_diff: int) -> float:
        """
        Calculate goal difference multiplier.

        Larger margins result in larger rating changes.
        """
        if goal_diff <= 1:
            return 1.0
        elif goal_diff == 2:
            return 1.5
        else:
            return (11 + goal_diff) / 8

    def update(
        self,
        home_team: str,
        away_team: str,
        home_goals: int,
        away_goals: int,
        match_date: date = None
    ) -> Tuple[float, float]:
        """
        Update Elo ratings after a match.

        Args:
            home_team: Home team name
            away_team: Away team name
            home_goals: Goals scored by home team
            away_goals: Goals scored by away team
            match_date: Date of match (for history tracking)

        Returns:
            (new_home_elo, new_away_elo)
        """
        home_elo = self.get_rating(home_team)
        away_elo = self.get_rating(away_team)

        # Add home advantage to expectation calculation
        home_elo_adjusted = home_elo + self.home_advantage

        # Calculate expected results
        exp_home, exp_away = self.expected_result(home_elo_adjusted, away_elo)

        # Actual result (1=win, 0.5=draw, 0=loss)
        if home_goals > away_goals:
            actual_home = 1.0
            actual_away = 0.0
            goal_diff = home_goals - away_goals
        elif home_goals < away_goals:
            actual_home = 0.0
            actual_away = 1.0
            goal_diff = away_goals - home_goals
        else:
            actual_home = 0.5
            actual_away = 0.5
            goal_diff = 0

        # Goal difference multiplier
        multiplier = self._goal_diff_multiplier(goal_diff)

        # Update ratings
        k_effective = self.k_factor * multiplier
        home_change = k_effective * (actual_home - exp_home)
        away_change = k_effective * (actual_away - exp_away)

        self.ratings[home_team] = home_elo + home_change
        self.ratings[away_team] = away_elo + away_change

        # Track history
        if match_date:
            self.history[home_team].append((match_date, self.ratings[home_team]))
            self.history[away_team].append((match_date, self.ratings[away_team]))

        return self.ratings[home_team], self.ratings[away_team]

    def get_ratings_at_date(self, target_date: date) -> Dict[str, float]:
        """Get ratings as they were at a specific date."""
        ratings = {}
        for team, history in self.history.items():
            # Find the most recent rating before target_date
            past_ratings = [(d, r) for d, r in history if d < target_date]
            if past_ratings:
                ratings[team] = past_ratings[-1][1]
            else:
                ratings[team] = self.initial_rating
        return ratings


class FeatureEngineer:
    """
    Main feature engineering class.

    Computes all features needed for match prediction models.
    """

    def __init__(
        self,
        form_window: int = 5,
        h2h_window: int = 10,
        elo_k_factor: float = 20.0,
        elo_home_advantage: float = 100.0
    ):
        """
        Initialize feature engineer.

        Args:
            form_window: Number of recent matches for form calculation
            h2h_window: Number of head-to-head matches to consider
            elo_k_factor: K-factor for Elo updates
            elo_home_advantage: Elo points for home advantage
        """
        self.form_window = form_window
        self.h2h_window = h2h_window

        # Initialize Elo system
        self.elo_system = EloRatingSystem(
            k_factor=elo_k_factor,
            home_advantage=elo_home_advantage
        )

        # Team statistics
        self.team_stats: Dict[str, TeamStats] = {}

        # Match history for form calculation
        self.team_matches: Dict[str, List[Match]] = defaultdict(list)

        # Head-to-head history
        self.h2h_matches: Dict[Tuple[str, str], List[Match]] = defaultdict(list)

        # Last match dates for rest calculation
        self.last_match_date: Dict[str, date] = {}

        # Attack/defense strengths (from Poisson model)
        self.attack_strength: Dict[str, float] = {}
        self.defense_strength: Dict[str, float] = {}
        self.home_advantage: float = 0.25

        # League average goals
        self.league_avg_goals: float = 2.5

    def _get_or_create_stats(self, team: str) -> TeamStats:
        """Get or create team statistics."""
        if team not in self.team_stats:
            self.team_stats[team] = TeamStats(name=team)
        return self.team_stats[team]

    def _update_team_stats(self, match: Match):
        """Update team statistics after a match."""
        if match.is_fixture:
            return

        home_stats = self._get_or_create_stats(match.home_team)
        away_stats = self._get_or_create_stats(match.away_team)

        # Update match counts
        home_stats.matches_played += 1
        away_stats.matches_played += 1

        # Update goals
        home_stats.goals_for += match.home_goals
        home_stats.goals_against += match.away_goals
        away_stats.goals_for += match.away_goals
        away_stats.goals_against += match.home_goals

        # Update results and points
        if match.result == 'H':
            home_stats.wins += 1
            home_stats.points += 3
            away_stats.losses += 1
        elif match.result == 'A':
            away_stats.wins += 1
            away_stats.points += 3
            home_stats.losses += 1
        else:
            home_stats.draws += 1
            away_stats.draws += 1
            home_stats.points += 1
            away_stats.points += 1

    def _compute_form(self, team: str, before_date: date) -> Tuple[float, float, float]:
        """
        Compute rolling form statistics.

        Args:
            team: Team name
            before_date: Only consider matches before this date

        Returns:
            (avg_goals_for, avg_goals_against, avg_points)
        """
        recent_matches = [
            m for m in self.team_matches[team]
            if m.date < before_date and not m.is_fixture
        ][-self.form_window:]

        if not recent_matches:
            return 0.0, 0.0, 0.0

        goals_for = 0
        goals_against = 0
        points = 0

        for m in recent_matches:
            if m.home_team == team:
                goals_for += m.home_goals
                goals_against += m.away_goals
                if m.result == 'H':
                    points += 3
                elif m.result == 'D':
                    points += 1
            else:
                goals_for += m.away_goals
                goals_against += m.home_goals
                if m.result == 'A':
                    points += 3
                elif m.result == 'D':
                    points += 1

        n = len(recent_matches)
        return goals_for / n, goals_against / n, points / n

    def _compute_h2h(
        self,
        home_team: str,
        away_team: str,
        before_date: date
    ) -> Tuple[int, int, int, float, float]:
        """
        Compute head-to-head statistics.

        Args:
            home_team: Home team
            away_team: Away team
            before_date: Only consider matches before this date

        Returns:
            (home_wins, draws, away_wins, home_avg_goals, away_avg_goals)
        """
        # Get H2H matches in both directions
        key1 = (home_team, away_team)
        key2 = (away_team, home_team)

        h2h = []
        for m in self.h2h_matches[key1]:
            if m.date < before_date and not m.is_fixture:
                h2h.append((m.home_goals, m.away_goals, 'H' if m.result == 'H' else ('D' if m.result == 'D' else 'A')))

        for m in self.h2h_matches[key2]:
            if m.date < before_date and not m.is_fixture:
                # Reverse perspective
                h2h.append((m.away_goals, m.home_goals, 'A' if m.result == 'H' else ('D' if m.result == 'D' else 'H')))

        h2h = h2h[-self.h2h_window:]

        if not h2h:
            return 0, 0, 0, 0.0, 0.0

        home_wins = sum(1 for _, _, r in h2h if r == 'H')
        draws = sum(1 for _, _, r in h2h if r == 'D')
        away_wins = sum(1 for _, _, r in h2h if r == 'A')
        home_goals = sum(hg for hg, _, _ in h2h) / len(h2h)
        away_goals = sum(ag for _, ag, _ in h2h) / len(h2h)

        return home_wins, draws, away_wins, home_goals, away_goals

    def _compute_rest_days(self, team: str, match_date: date) -> int:
        """Compute days since last match."""
        if team not in self.last_match_date:
            return 7  # Default to a week

        last_date = self.last_match_date[team]
        delta = (match_date - last_date).days
        return max(1, min(delta, 30))  # Cap at 30 days

    def _odds_to_probs(
        self,
        home_odds: float,
        draw_odds: float,
        away_odds: float
    ) -> Tuple[float, float, float]:
        """
        Convert bookmaker odds to implied probabilities.

        Removes the bookmaker margin using the basic method.
        """
        if home_odds is None or draw_odds is None or away_odds is None:
            return None, None, None

        # Raw implied probabilities (with margin)
        raw_home = 1 / home_odds
        raw_draw = 1 / draw_odds
        raw_away = 1 / away_odds

        # Total (includes margin)
        total = raw_home + raw_draw + raw_away

        # Normalize to remove margin
        return raw_home / total, raw_draw / total, raw_away / total

    def process_historical_matches(self, matches: List[Match]):
        """
        Process historical matches to build feature history.

        This should be called with matches sorted by date.

        Args:
            matches: List of completed matches sorted by date
        """
        # Sort by date
        sorted_matches = sorted(matches, key=lambda m: m.date)

        for match in sorted_matches:
            if match.is_fixture:
                continue

            # Store in team match history
            self.team_matches[match.home_team].append(match)
            self.team_matches[match.away_team].append(match)

            # Store in H2H history
            key = (match.home_team, match.away_team)
            self.h2h_matches[key].append(match)

            # Update Elo ratings
            self.elo_system.update(
                match.home_team,
                match.away_team,
                match.home_goals,
                match.away_goals,
                match.date
            )

            # Update team stats
            self._update_team_stats(match)

            # Update last match dates
            self.last_match_date[match.home_team] = match.date
            self.last_match_date[match.away_team] = match.date

        # Compute league average
        total_goals = sum(m.home_goals + m.away_goals for m in sorted_matches if not m.is_fixture)
        total_matches = len([m for m in sorted_matches if not m.is_fixture])
        if total_matches > 0:
            self.league_avg_goals = total_goals / total_matches

    def set_team_strengths(
        self,
        attack: Dict[str, float],
        defense: Dict[str, float],
        home_advantage: float
    ):
        """
        Set team attack/defense strengths from fitted Poisson model.

        Args:
            attack: Dictionary of team attack strengths
            defense: Dictionary of team defense strengths
            home_advantage: Home advantage parameter
        """
        self.attack_strength = attack
        self.defense_strength = defense
        self.home_advantage = home_advantage

    def compute_features(
        self,
        match: Match,
        use_current_state: bool = True
    ) -> MatchFeatures:
        """
        Compute all features for a match.

        Args:
            match: Match to compute features for
            use_current_state: If True, use current Elo/stats; if False,
                              use state as of match date (for backtesting)

        Returns:
            MatchFeatures object
        """
        home = match.home_team
        away = match.away_team
        match_date = match.date

        # Elo ratings
        if use_current_state:
            home_elo = self.elo_system.get_rating(home)
            away_elo = self.elo_system.get_rating(away)
        else:
            ratings = self.elo_system.get_ratings_at_date(match_date)
            home_elo = ratings.get(home, 1500.0)
            away_elo = ratings.get(away, 1500.0)

        # Form statistics
        home_form = self._compute_form(home, match_date)
        away_form = self._compute_form(away, match_date)

        # Head-to-head
        h2h = self._compute_h2h(home, away, match_date)

        # Rest days
        home_rest = self._compute_rest_days(home, match_date)
        away_rest = self._compute_rest_days(away, match_date)

        # Attack/defense strengths
        home_attack = self.attack_strength.get(home, 0.0)
        home_defense = self.defense_strength.get(home, 0.0)
        away_attack = self.attack_strength.get(away, 0.0)
        away_defense = self.defense_strength.get(away, 0.0)

        # Expected goals from Poisson model
        avg_goals = self.league_avg_goals / 2
        lambda_home = avg_goals * np.exp(self.home_advantage + home_attack - away_defense)
        lambda_away = avg_goals * np.exp(away_attack - home_defense)

        # Odds-implied probabilities
        implied_probs = self._odds_to_probs(
            match.home_odds, match.draw_odds, match.away_odds
        )

        return MatchFeatures(
            home_team=home,
            away_team=away,
            match_date=match_date,
            home_elo=home_elo,
            away_elo=away_elo,
            elo_diff=home_elo - away_elo + self.elo_system.home_advantage,
            home_attack=home_attack,
            home_defense=home_defense,
            away_attack=away_attack,
            away_defense=away_defense,
            home_form_goals_for=home_form[0],
            home_form_goals_against=home_form[1],
            home_form_points=home_form[2],
            away_form_goals_for=away_form[0],
            away_form_goals_against=away_form[1],
            away_form_points=away_form[2],
            home_rest_days=home_rest,
            away_rest_days=away_rest,
            h2h_home_wins=h2h[0],
            h2h_draws=h2h[1],
            h2h_away_wins=h2h[2],
            h2h_home_goals=h2h[3],
            h2h_away_goals=h2h[4],
            home_odds=match.home_odds,
            draw_odds=match.draw_odds,
            away_odds=match.away_odds,
            implied_home_prob=implied_probs[0],
            implied_draw_prob=implied_probs[1],
            implied_away_prob=implied_probs[2],
            lambda_home=lambda_home,
            lambda_away=lambda_away,
        )

    def compute_features_batch(
        self,
        matches: List[Match],
        use_current_state: bool = True
    ) -> List[MatchFeatures]:
        """
        Compute features for multiple matches.

        Args:
            matches: List of matches
            use_current_state: Whether to use current state or historical

        Returns:
            List of MatchFeatures
        """
        return [self.compute_features(m, use_current_state) for m in matches]

    def get_feature_matrix(
        self,
        matches: List[Match],
        include_odds: bool = False
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Get feature matrix for ML models.

        Args:
            matches: List of matches
            include_odds: Whether to include odds-based features

        Returns:
            (feature_matrix, feature_names)
        """
        features_list = self.compute_features_batch(matches)
        X = np.array([f.to_vector(include_odds) for f in features_list])
        names = MatchFeatures.feature_names(include_odds)
        return X, names
