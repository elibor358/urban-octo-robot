#!/usr/bin/env python3
"""
UEFA Champions League 2025-26 Match Schedule Display

Command-line tool to display the match schedule for the UEFA Champions League
2025-26 season.

Usage:
    python matches_schedule.py              # Display all today's matches
    python matches_schedule.py --compact    # Display compact format
    python matches_schedule.py --grouped    # Display grouped by kickoff time
    python matches_schedule.py --team NAME  # Search matches for a team
"""

import argparse
import sys

from src.schedule_display import (
    display_schedule,
    display_schedule_compact,
    display_schedule_grouped,
    search_team_matches,
)


def main():
    """Main entry point for the match schedule display tool."""
    parser = argparse.ArgumentParser(
        description="Display UEFA Champions League 2025-26 match schedule",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python matches_schedule.py
    python matches_schedule.py --compact
    python matches_schedule.py --grouped
    python matches_schedule.py --team Barcelona
    python matches_schedule.py --team "Manchester City"
        """,
    )

    parser.add_argument(
        "--compact",
        "-c",
        action="store_true",
        help="Display schedule in compact format",
    )

    parser.add_argument(
        "--grouped",
        "-g",
        action="store_true",
        help="Display schedule grouped by kickoff time",
    )

    parser.add_argument(
        "--team",
        "-t",
        type=str,
        help="Search matches for a specific team",
    )

    args = parser.parse_args()

    # Display based on arguments
    if args.team:
        output = search_team_matches(args.team)
    elif args.compact:
        output = display_schedule_compact()
    elif args.grouped:
        output = display_schedule_grouped()
    else:
        output = display_schedule()

    print(output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
