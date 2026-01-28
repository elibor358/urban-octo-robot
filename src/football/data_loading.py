"""
Data loading module for football match data.

Handles loading match results from CSV files, data validation,
and provides a unified Match dataclass for the pipeline.
"""

import csv
import json
from dataclasses import dataclass, field
from datetime import datetime, date
from pathlib import Path
from typing import List, Dict, Optional, Any, Tuple
import numpy as np


@dataclass
class Match:
    """
    Represents a single football match.

    Attributes:
        date: Match date
        home_team: Name of home team
        away_team: Name of away team
        home_goals: Goals scored by home team (None if fixture)
        away_goals: Goals scored by away team (None if fixture)
        league: League/competition name
        season: Season identifier (e.g., "2024-25")
        home_odds: Bookmaker odds for home win (optional)
        draw_odds: Bookmaker odds for draw (optional)
        away_odds: Bookmaker odds for away win (optional)
        home_xg: Expected goals for home team (optional)
        away_xg: Expected goals for away team (optional)
    """
    date: date
    home_team: str
    away_team: str
    home_goals: Optional[int] = None
    away_goals: Optional[int] = None
    league: str = "Unknown"
    season: str = "Unknown"
    home_odds: Optional[float] = None
    draw_odds: Optional[float] = None
    away_odds: Optional[float] = None
    home_xg: Optional[float] = None
    away_xg: Optional[float] = None

    @property
    def is_fixture(self) -> bool:
        """Check if this is an unplayed fixture."""
        return self.home_goals is None or self.away_goals is None

    @property
    def result(self) -> Optional[str]:
        """Get match result: 'H' (home win), 'D' (draw), 'A' (away win)."""
        if self.is_fixture:
            return None
        if self.home_goals > self.away_goals:
            return 'H'
        elif self.home_goals < self.away_goals:
            return 'A'
        else:
            return 'D'

    @property
    def result_idx(self) -> Optional[int]:
        """Get result as index: 0=Home, 1=Draw, 2=Away."""
        result_map = {'H': 0, 'D': 1, 'A': 2}
        return result_map.get(self.result)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'date': self.date.isoformat(),
            'home_team': self.home_team,
            'away_team': self.away_team,
            'home_goals': self.home_goals,
            'away_goals': self.away_goals,
            'league': self.league,
            'season': self.season,
            'home_odds': self.home_odds,
            'draw_odds': self.draw_odds,
            'away_odds': self.away_odds,
            'home_xg': self.home_xg,
            'away_xg': self.away_xg,
            'result': self.result,
        }


class MatchDataLoader:
    """
    Loads and processes football match data from various sources.

    Expected CSV schema:
        - date: Match date (YYYY-MM-DD or DD/MM/YYYY)
        - home_team: Home team name
        - away_team: Away team name
        - home_goals (or FTHG): Full-time home goals
        - away_goals (or FTAG): Full-time away goals
        - league: League name (optional)
        - season: Season identifier (optional)
        - B365H, B365D, B365A: Bet365 odds (optional)
        - home_xg, away_xg: Expected goals (optional)

    Also supports football-data.co.uk format with columns:
        Date, HomeTeam, AwayTeam, FTHG, FTAG, FTR, etc.
    """

    # Common column mappings for different data sources
    COLUMN_MAPPINGS = {
        'date': ['date', 'Date', 'DATE', 'match_date'],
        'home_team': ['home_team', 'HomeTeam', 'Home', 'home', 'HT'],
        'away_team': ['away_team', 'AwayTeam', 'Away', 'away', 'AT'],
        'home_goals': ['home_goals', 'FTHG', 'HG', 'home_score', 'HomeGoals'],
        'away_goals': ['away_goals', 'FTAG', 'AG', 'away_score', 'AwayGoals'],
        'league': ['league', 'League', 'Div', 'division', 'competition'],
        'season': ['season', 'Season', 'year'],
        'home_odds': ['home_odds', 'B365H', 'PSH', 'BWH', 'IWH', 'WHH'],
        'draw_odds': ['draw_odds', 'B365D', 'PSD', 'BWD', 'IWD', 'WHD'],
        'away_odds': ['away_odds', 'B365A', 'PSA', 'BWA', 'IWA', 'WHA'],
        'home_xg': ['home_xg', 'xG_home', 'HxG'],
        'away_xg': ['away_xg', 'xG_away', 'AxG'],
    }

    # Team name standardization mappings
    TEAM_NAME_MAPPINGS = {
        # English teams
        'Man United': 'Manchester United',
        'Man City': 'Manchester City',
        'Tottenham': 'Tottenham Hotspur',
        'Spurs': 'Tottenham Hotspur',
        'Wolves': 'Wolverhampton Wanderers',
        'West Ham': 'West Ham United',
        'Newcastle': 'Newcastle United',
        'Sheffield Utd': 'Sheffield United',
        'Nottingham': "Nottingham Forest",
        "Nott'm Forest": "Nottingham Forest",
        'Brighton': 'Brighton & Hove Albion',
        'Leeds': 'Leeds United',
        # German teams
        'Bayern': 'Bayern Munich',
        'FC Bayern': 'Bayern Munich',
        'Bayern Munchen': 'Bayern Munich',
        'Dortmund': 'Borussia Dortmund',
        'BVB': 'Borussia Dortmund',
        'Leverkusen': 'Bayer Leverkusen',
        'Bayer 04': 'Bayer Leverkusen',
        'Frankfurt': 'Eintracht Frankfurt',
        'Eintracht': 'Eintracht Frankfurt',
        'Gladbach': 'Borussia Monchengladbach',
        "M'gladbach": 'Borussia Monchengladbach',
        # Spanish teams
        'Atletico': 'Atletico Madrid',
        'Atlético': 'Atletico Madrid',
        'Athletic': 'Athletic Bilbao',
        'Real': 'Real Madrid',
        'Barca': 'Barcelona',
        'Sociedad': 'Real Sociedad',
        # Italian teams
        'Inter': 'Inter Milan',
        'Internazionale': 'Inter Milan',
        'Milan': 'AC Milan',
        'Juve': 'Juventus',
        'Roma': 'AS Roma',
        'Napoli': 'SSC Napoli',
        'Lazio': 'SS Lazio',
        # French teams
        'PSG': 'Paris Saint-Germain',
        'Paris SG': 'Paris Saint-Germain',
        'Paris': 'Paris Saint-Germain',
        'Marseille': 'Olympique de Marseille',
        'OM': 'Olympique de Marseille',
        'Lyon': 'Olympique Lyonnais',
        'OL': 'Olympique Lyonnais',
        # Portuguese teams
        'Sporting': 'Sporting CP',
        'Sporting Lisbon': 'Sporting CP',
        'Porto': 'FC Porto',
        # Dutch teams
        'PSV': 'PSV Eindhoven',
        # Belgian teams
        'Brugge': 'Club Brugge',
        'Club Bruges': 'Club Brugge',
        # Norwegian teams
        'Bodo Glimt': 'Bodo/Glimt',
        'Bodø/Glimt': 'Bodo/Glimt',
        # Other
        'Qarabag': 'FK Qarabag',
        'Kairat': 'Kairat Almaty',
    }

    def __init__(self, data_dir: Optional[Path] = None):
        """
        Initialize the data loader.

        Args:
            data_dir: Directory containing CSV files (optional)
        """
        self.data_dir = Path(data_dir) if data_dir else None
        self.matches: List[Match] = []
        self._team_names: Dict[str, str] = {}

    def _find_column(self, headers: List[str], field: str) -> Optional[str]:
        """Find the actual column name for a field."""
        possible_names = self.COLUMN_MAPPINGS.get(field, [field])
        for name in possible_names:
            if name in headers:
                return name
        return None

    def _parse_date(self, date_str: str) -> date:
        """Parse date from various formats."""
        date_str = date_str.strip()
        formats = [
            '%Y-%m-%d',
            '%d/%m/%Y',
            '%d/%m/%y',
            '%Y/%m/%d',
            '%d-%m-%Y',
            '%m/%d/%Y',
        ]
        for fmt in formats:
            try:
                return datetime.strptime(date_str, fmt).date()
            except ValueError:
                continue
        raise ValueError(f"Unable to parse date: {date_str}")

    def _standardize_team_name(self, name: str) -> str:
        """Standardize team names for consistency."""
        name = name.strip()
        # Check direct mapping
        if name in self.TEAM_NAME_MAPPINGS:
            return self.TEAM_NAME_MAPPINGS[name]
        # Check case-insensitive mapping
        name_lower = name.lower()
        for key, value in self.TEAM_NAME_MAPPINGS.items():
            if key.lower() == name_lower:
                return value
        return name

    def _parse_optional_float(self, value: Any) -> Optional[float]:
        """Parse optional float value."""
        if value is None or value == '' or value == 'NA':
            return None
        try:
            return float(value)
        except (ValueError, TypeError):
            return None

    def _parse_optional_int(self, value: Any) -> Optional[int]:
        """Parse optional int value."""
        if value is None or value == '' or value == 'NA':
            return None
        try:
            return int(float(value))
        except (ValueError, TypeError):
            return None

    def load_csv(self, filepath: Path, league: str = None, season: str = None) -> List[Match]:
        """
        Load matches from a CSV file.

        Args:
            filepath: Path to CSV file
            league: League name (overrides file content if provided)
            season: Season identifier (overrides file content if provided)

        Returns:
            List of Match objects
        """
        filepath = Path(filepath)
        matches = []

        with open(filepath, 'r', encoding='utf-8-sig') as f:
            reader = csv.DictReader(f)
            headers = reader.fieldnames

            # Find column mappings
            date_col = self._find_column(headers, 'date')
            home_col = self._find_column(headers, 'home_team')
            away_col = self._find_column(headers, 'away_team')
            hg_col = self._find_column(headers, 'home_goals')
            ag_col = self._find_column(headers, 'away_goals')
            league_col = self._find_column(headers, 'league')
            season_col = self._find_column(headers, 'season')
            ho_col = self._find_column(headers, 'home_odds')
            do_col = self._find_column(headers, 'draw_odds')
            ao_col = self._find_column(headers, 'away_odds')
            hxg_col = self._find_column(headers, 'home_xg')
            axg_col = self._find_column(headers, 'away_xg')

            if not all([date_col, home_col, away_col]):
                raise ValueError(
                    f"CSV must contain date, home_team, and away_team columns. "
                    f"Found: {headers}"
                )

            for row in reader:
                try:
                    match = Match(
                        date=self._parse_date(row[date_col]),
                        home_team=self._standardize_team_name(row[home_col]),
                        away_team=self._standardize_team_name(row[away_col]),
                        home_goals=self._parse_optional_int(row.get(hg_col)),
                        away_goals=self._parse_optional_int(row.get(ag_col)),
                        league=league or (row.get(league_col) if league_col else "Unknown"),
                        season=season or (row.get(season_col) if season_col else "Unknown"),
                        home_odds=self._parse_optional_float(row.get(ho_col)),
                        draw_odds=self._parse_optional_float(row.get(do_col)),
                        away_odds=self._parse_optional_float(row.get(ao_col)),
                        home_xg=self._parse_optional_float(row.get(hxg_col)),
                        away_xg=self._parse_optional_float(row.get(axg_col)),
                    )
                    matches.append(match)
                except Exception as e:
                    print(f"Warning: Skipping row due to error: {e}")
                    continue

        self.matches.extend(matches)
        return matches

    def load_directory(self, directory: Path = None) -> List[Match]:
        """
        Load all CSV files from a directory.

        Args:
            directory: Directory path (uses self.data_dir if not provided)

        Returns:
            List of all loaded matches
        """
        directory = Path(directory) if directory else self.data_dir
        if not directory:
            raise ValueError("No directory specified")

        all_matches = []
        for csv_file in sorted(directory.glob("*.csv")):
            print(f"Loading {csv_file.name}...")
            matches = self.load_csv(csv_file)
            all_matches.extend(matches)
            print(f"  Loaded {len(matches)} matches")

        return all_matches

    def load_fixtures_json(self, filepath: Path) -> List[Match]:
        """
        Load fixtures (future matches) from a JSON file.

        Expected format:
        [
            {"home": "Team A", "away": "Team B"},
            {"home": "Team C", "away": "Team D", "date": "2025-01-15"}
        ]

        Args:
            filepath: Path to JSON file

        Returns:
            List of Match objects (fixtures)
        """
        with open(filepath, 'r') as f:
            fixtures_data = json.load(f)

        fixtures = []
        default_date = date.today()

        for item in fixtures_data:
            fixture_date = default_date
            if 'date' in item:
                fixture_date = self._parse_date(item['date'])

            fixture = Match(
                date=fixture_date,
                home_team=self._standardize_team_name(item['home']),
                away_team=self._standardize_team_name(item['away']),
                league=item.get('league', 'UCL'),
                season=item.get('season', '2025-26'),
            )
            fixtures.append(fixture)

        return fixtures

    def get_completed_matches(self) -> List[Match]:
        """Get only completed matches (with results)."""
        return [m for m in self.matches if not m.is_fixture]

    def get_teams(self) -> List[str]:
        """Get list of all unique teams."""
        teams = set()
        for match in self.matches:
            teams.add(match.home_team)
            teams.add(match.away_team)
        return sorted(teams)

    def filter_by_date(
        self,
        start_date: date = None,
        end_date: date = None
    ) -> List[Match]:
        """Filter matches by date range."""
        matches = self.matches
        if start_date:
            matches = [m for m in matches if m.date >= start_date]
        if end_date:
            matches = [m for m in matches if m.date <= end_date]
        return matches

    def filter_by_teams(self, teams: List[str]) -> List[Match]:
        """Filter matches involving specific teams."""
        teams_set = set(teams)
        return [
            m for m in self.matches
            if m.home_team in teams_set or m.away_team in teams_set
        ]

    def get_statistics(self) -> Dict[str, Any]:
        """Get dataset statistics."""
        completed = self.get_completed_matches()
        if not completed:
            return {"error": "No completed matches"}

        home_wins = sum(1 for m in completed if m.result == 'H')
        draws = sum(1 for m in completed if m.result == 'D')
        away_wins = sum(1 for m in completed if m.result == 'A')
        total = len(completed)

        home_goals = [m.home_goals for m in completed]
        away_goals = [m.away_goals for m in completed]

        return {
            'total_matches': total,
            'home_wins': home_wins,
            'draws': draws,
            'away_wins': away_wins,
            'home_win_pct': home_wins / total,
            'draw_pct': draws / total,
            'away_win_pct': away_wins / total,
            'avg_home_goals': np.mean(home_goals),
            'avg_away_goals': np.mean(away_goals),
            'avg_total_goals': np.mean(home_goals) + np.mean(away_goals),
            'teams': len(self.get_teams()),
            'date_range': (
                min(m.date for m in completed),
                max(m.date for m in completed)
            ),
        }


def generate_synthetic_data(
    n_teams: int = 20,
    n_seasons: int = 3,
    matches_per_season: int = 380,
    seed: int = 42
) -> List[Match]:
    """
    Generate synthetic football match data for testing.

    Creates realistic-looking data with:
    - Home advantage
    - Team strength variation
    - Seasonal patterns

    Args:
        n_teams: Number of teams
        n_seasons: Number of seasons to generate
        matches_per_season: Matches per season
        seed: Random seed for reproducibility

    Returns:
        List of Match objects
    """
    np.random.seed(seed)

    # Generate team names
    team_names = [
        "FC Alpha", "United Beta", "City Gamma", "Athletic Delta",
        "Sporting Epsilon", "Real Zeta", "Dynamo Eta", "Racing Theta",
        "Olympic Iota", "Rovers Kappa", "Wanderers Lambda", "Town Mu",
        "County Nu", "Rangers Xi", "Celtic Omicron", "Hearts Pi",
        "Palace Rho", "Villa Sigma", "Forest Tau", "Wolves Upsilon"
    ][:n_teams]

    # Generate team strengths (attack and defense)
    team_attack = {team: np.random.normal(0, 0.3) for team in team_names}
    team_defense = {team: np.random.normal(0, 0.3) for team in team_names}

    matches = []
    base_date = date(2022, 8, 1)

    for season_idx in range(n_seasons):
        season = f"{2022 + season_idx}-{23 + season_idx}"

        # Slightly adjust strengths each season
        for team in team_names:
            team_attack[team] += np.random.normal(0, 0.1)
            team_defense[team] += np.random.normal(0, 0.1)

        # Generate round-robin fixtures
        fixtures = []
        for home in team_names:
            for away in team_names:
                if home != away:
                    fixtures.append((home, away))

        # Limit to matches_per_season
        if len(fixtures) > matches_per_season:
            np.random.shuffle(fixtures)
            fixtures = fixtures[:matches_per_season]

        # Generate match results
        for match_idx, (home, away) in enumerate(fixtures):
            # Calculate expected goals using Poisson model
            home_advantage = 0.25  # Home advantage parameter

            log_lambda_home = home_advantage + team_attack[home] - team_defense[away]
            log_lambda_away = team_attack[away] - team_defense[home]

            lambda_home = np.exp(log_lambda_home + 0.3)  # Base rate ~1.4
            lambda_away = np.exp(log_lambda_away + 0.1)  # Base rate ~1.1

            # Sample goals from Poisson distribution
            home_goals = np.random.poisson(lambda_home)
            away_goals = np.random.poisson(lambda_away)

            # Calculate match date
            days_offset = season_idx * 365 + match_idx * 3 + np.random.randint(0, 3)
            match_date = date.fromordinal(base_date.toordinal() + days_offset)

            # Generate synthetic odds (with some noise)
            home_prob = 0.4 + 0.2 * (team_attack[home] - team_attack[away])
            away_prob = 0.3 - 0.2 * (team_attack[home] - team_attack[away])
            draw_prob = 1 - home_prob - away_prob

            # Add bookmaker margin (~5%)
            margin = 1.05
            home_odds = margin / max(home_prob, 0.05)
            draw_odds = margin / max(draw_prob, 0.05)
            away_odds = margin / max(away_prob, 0.05)

            match = Match(
                date=match_date,
                home_team=home,
                away_team=away,
                home_goals=home_goals,
                away_goals=away_goals,
                league="Synthetic League",
                season=season,
                home_odds=round(home_odds, 2),
                draw_odds=round(draw_odds, 2),
                away_odds=round(away_odds, 2),
                home_xg=round(lambda_home, 2),
                away_xg=round(lambda_away, 2),
            )
            matches.append(match)

    return matches


def save_synthetic_data_csv(
    filepath: Path,
    n_teams: int = 20,
    n_seasons: int = 3,
    seed: int = 42
):
    """
    Generate and save synthetic data to a CSV file.

    Args:
        filepath: Output file path
        n_teams: Number of teams
        n_seasons: Number of seasons
        seed: Random seed
    """
    matches = generate_synthetic_data(n_teams=n_teams, n_seasons=n_seasons, seed=seed)

    with open(filepath, 'w', newline='') as f:
        fieldnames = [
            'date', 'home_team', 'away_team', 'home_goals', 'away_goals',
            'league', 'season', 'home_odds', 'draw_odds', 'away_odds',
            'home_xg', 'away_xg'
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for match in matches:
            writer.writerow({
                'date': match.date.isoformat(),
                'home_team': match.home_team,
                'away_team': match.away_team,
                'home_goals': match.home_goals,
                'away_goals': match.away_goals,
                'league': match.league,
                'season': match.season,
                'home_odds': match.home_odds,
                'draw_odds': match.draw_odds,
                'away_odds': match.away_odds,
                'home_xg': match.home_xg,
                'away_xg': match.away_xg,
            })

    print(f"Saved {len(matches)} matches to {filepath}")
