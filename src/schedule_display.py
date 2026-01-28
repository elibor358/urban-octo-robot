"""
UEFA Champions League 2025-26 Match Schedule Display

This module provides functions to display match schedules in various formats.
"""

from typing import List, Optional
from .matches_data import Match, get_todays_matches, get_matches_by_team


def display_schedule(matches: Optional[List[Match]] = None, title: str = "UEFA Champions League 2025-26") -> str:
    """
    Display the match schedule in a formatted table.

    Args:
        matches: List of matches to display. If None, displays today's matches.
        title: Title to display above the schedule.

    Returns:
        Formatted string representation of the schedule.
    """
    if matches is None:
        matches = get_todays_matches()

    if not matches:
        return "No matches scheduled."

    # Build the output
    lines = []

    # Header
    lines.append("=" * 70)
    lines.append(f"  {title}")
    lines.append(f"  Match Day Schedule - {matches[0].date}")
    lines.append("=" * 70)
    lines.append("")

    # Column headers
    header = f"{'Time':<8} {'Home Team':<25} {'vs':<4} {'Away Team':<25}"
    lines.append(header)
    lines.append("-" * 70)

    # Matches
    for match in matches:
        row = f"{match.time:<8} {match.home_team:<25} {'vs':<4} {match.away_team:<25}"
        lines.append(row)

    lines.append("-" * 70)
    lines.append(f"Total matches: {len(matches)}")
    lines.append("")

    return "\n".join(lines)


def display_schedule_compact(matches: Optional[List[Match]] = None) -> str:
    """
    Display the match schedule in a compact format.

    Args:
        matches: List of matches to display. If None, displays today's matches.

    Returns:
        Compact string representation of the schedule.
    """
    if matches is None:
        matches = get_todays_matches()

    if not matches:
        return "No matches scheduled."

    lines = []
    lines.append("UEFA Champions League - Today's Matches")
    lines.append("")

    for i, match in enumerate(matches, 1):
        lines.append(f"  {i:2}. {match.home_team} vs {match.away_team} ({match.time})")

    return "\n".join(lines)


def display_schedule_grouped(matches: Optional[List[Match]] = None) -> str:
    """
    Display the match schedule grouped by kickoff time.

    Args:
        matches: List of matches to display. If None, displays today's matches.

    Returns:
        Grouped string representation of the schedule.
    """
    if matches is None:
        matches = get_todays_matches()

    if not matches:
        return "No matches scheduled."

    # Group by time
    grouped = {}
    for match in matches:
        if match.time not in grouped:
            grouped[match.time] = []
        grouped[match.time].append(match)

    lines = []
    lines.append("=" * 70)
    lines.append("  UEFA Champions League 2025-26")
    lines.append("  Match Day Schedule")
    lines.append("=" * 70)

    for time, time_matches in sorted(grouped.items()):
        lines.append("")
        lines.append(f"  Kickoff: {time}")
        lines.append("  " + "-" * 50)
        for match in time_matches:
            lines.append(f"    {match.home_team:<25} vs {match.away_team}")

    lines.append("")
    lines.append(f"  Total: {len(matches)} matches")
    lines.append("=" * 70)

    return "\n".join(lines)


def search_team_matches(team_name: str) -> str:
    """
    Search and display matches for a specific team.

    Args:
        team_name: Name or partial name of the team to search.

    Returns:
        Formatted string with matches involving the team.
    """
    matches = get_matches_by_team(team_name)

    if not matches:
        return f"No matches found for '{team_name}'."

    lines = []
    lines.append(f"Matches for '{team_name}':")
    lines.append("")

    for match in matches:
        lines.append(f"  {match.home_team} vs {match.away_team} - {match.date} at {match.time}")

    return "\n".join(lines)
