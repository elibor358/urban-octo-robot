"""
UEFA Champions League 2025-26 Matches Schedule Data

This module contains the match schedule data for the UEFA Champions League
2025-26 season, covering the league phase and knockout rounds.
"""

from dataclasses import dataclass
from typing import List
from datetime import datetime


@dataclass
class Match:
    """Represents a single match in the schedule."""
    home_team: str
    away_team: str
    date: str
    time: str
    competition: str = "UEFA Champions League"


# Today's matches - January 28, 2026
TODAYS_MATCHES: List[Match] = [
    Match("Athletic Bilbao", "Sporting CP", "2026-01-28", "21:00"),
    Match("Liverpool", "FK Qarabag", "2026-01-28", "21:00"),
    Match("Barcelona", "Copenhagen", "2026-01-28", "21:00"),
    Match("Monaco", "Juventus", "2026-01-28", "21:00"),
    Match("Ajax", "Olympiakos", "2026-01-28", "21:00"),
    Match("Paris Saint-Germain", "Newcastle", "2026-01-28", "21:00"),
    Match("Borussia Dortmund", "Inter Milan", "2026-01-28", "21:00"),
    Match("Napoli", "Chelsea", "2026-01-28", "21:00"),
    Match("Eintracht Frankfurt", "Tottenham", "2026-01-28", "21:00"),
    Match("Atletico Madrid", "Bodo/Glimt", "2026-01-28", "21:00"),
    Match("Bayer Leverkusen", "Villarreal", "2026-01-28", "21:00"),
    Match("Arsenal", "Kairat Almaty", "2026-01-28", "21:00"),
    Match("Paphos", "Slavia Prague", "2026-01-28", "21:00"),
    Match("Manchester City", "Galatasaray", "2026-01-28", "21:00"),
    Match("Club Brugge", "Marseille", "2026-01-28", "21:00"),
    Match("Benfica", "Real Madrid", "2026-01-28", "21:00"),
    Match("Union Saint-Gilloise", "Atalanta", "2026-01-28", "21:00"),
    Match("PSV Eindhoven", "Bayern Munich", "2026-01-28", "21:00"),
]


def get_todays_matches() -> List[Match]:
    """Return all matches scheduled for today."""
    return TODAYS_MATCHES


def get_matches_by_team(team_name: str) -> List[Match]:
    """Return all matches involving a specific team."""
    team_lower = team_name.lower()
    return [
        match for match in TODAYS_MATCHES
        if team_lower in match.home_team.lower() or team_lower in match.away_team.lower()
    ]
