#!/usr/bin/env python3
"""
ENGIE Unlevered Beta Analysis - Main Orchestration Script

This script runs the complete beta analysis pipeline:
1. Data collection (market prices and index)
2. Beta regression (5Y and 2Y)
3. Unlevering analysis
4. Report generation

Author: Claude Code
Date: 2025-11-14
"""

import os
import sys
import argparse
from datetime import datetime

# Add scripts directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'scripts'))

from data_collection import MarketDataCollector
from beta_regression import BetaRegression
from unlevering_analysis import UnleveringAnalysis
from report_generator import ReportGenerator


def print_header(text):
    """Print a formatted section header."""
    print("\n" + "="*80)
    print(" " * ((80 - len(text)) // 2) + text)
    print("="*80 + "\n")


def run_full_analysis(skip_data_collection=False, use_blume=False):
    """Run the complete beta analysis pipeline.

    Args:
        skip_data_collection: If True, skip downloading market data
        use_blume: If True, use Blume-adjusted betas
    """
    start_time = datetime.now()

    print_header("ENGIE UNLEVERED BETA ANALYSIS")
    print(f"Analysis started at: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Use Blume adjustment: {use_blume}")
    print(f"Skip data collection: {skip_data_collection}")

    # Set up directories
    base_dir = os.path.dirname(__file__)
    data_dir = os.path.join(base_dir, 'data')
    output_dir = os.path.join(base_dir, 'output')

    # Step 1: Data Collection
    if not skip_data_collection:
        print_header("STEP 1: MARKET DATA COLLECTION")
        try:
            collector = MarketDataCollector(data_dir=data_dir)
            data = collector.collect_all_data(lookback_years_5y=5, lookback_years_2y=2)
            print("\n✓ Data collection completed successfully")
        except Exception as e:
            print(f"\n✗ Error during data collection: {e}")
            print("You can skip this step with --skip-data if data is already downloaded")
            return False
    else:
        print_header("STEP 1: MARKET DATA COLLECTION [SKIPPED]")
        print("Using existing data files...")

    # Step 2: Beta Regression
    print_header("STEP 2: BETA REGRESSION ANALYSIS")
    try:
        analyzer = BetaRegression(data_dir=data_dir)

        # Analyze 5Y period
        print("\n--- 5-Year Analysis ---")
        results_5y = analyzer.analyze_all_companies('5Y', apply_blume=use_blume)
        summary_5y = analyzer.generate_summary_statistics('5Y')

        # Analyze 2Y period
        print("\n--- 2-Year Analysis ---")
        results_2y = analyzer.analyze_all_companies('2Y', apply_blume=use_blume)
        summary_2y = analyzer.generate_summary_statistics('2Y')

        # Compare periods
        print("\n--- Period Comparison ---")
        comparison = analyzer.compare_periods()

        print("\n✓ Beta regression completed successfully")
    except Exception as e:
        print(f"\n✗ Error during beta regression: {e}")
        import traceback
        traceback.print_exc()
        return False

    # Step 3: Unlevering Analysis
    print_header("STEP 3: UNLEVERING ANALYSIS")
    try:
        unlev_analyzer = UnleveringAnalysis(data_dir=data_dir)

        # Load balance sheet data
        unlev_analyzer.load_balance_sheet_data()

        # Unlever betas for both periods
        print("\n--- 5-Year Unlevering ---")
        unlev_5y = unlev_analyzer.unlever_all_peers('5Y', use_blume=use_blume)
        stats_5y = unlev_analyzer.compute_peer_statistics('5Y', use_blume=use_blume,
                                                          exclude_engie=True)

        print("\n--- 2-Year Unlevering ---")
        unlev_2y = unlev_analyzer.unlever_all_peers('2Y', use_blume=use_blume)
        stats_2y = unlev_analyzer.compute_peer_statistics('2Y', use_blume=use_blume,
                                                          exclude_engie=True)

        # Get recommended beta
        recommended_beta_u = stats_5y['beta_u_winsorized_median']

        print(f"\n\n{'─'*80}")
        print(f"RECOMMENDED UNLEVERED BETA: {recommended_beta_u:.4f}")
        print(f"IQR: [{stats_5y['beta_u_25pct']:.4f}, {stats_5y['beta_u_75pct']:.4f}]")
        print(f"{'─'*80}")

        # Re-lever to target structures
        print("\n--- Re-levering Analysis ---")
        engie_current_de = stats_5y.get('engie_D_E', 0.656)
        peer_median_de = unlev_5y['D_E'].median()

        target_structures = [
            ("ENGIE Current D/E", engie_current_de),
            ("Peer Median D/E", peer_median_de),
            ("Target D/E = 0.50", 0.50),
            ("Target D/E = 0.75", 0.75),
            ("Target D/E = 1.00", 1.00)
        ]

        relevered = unlev_analyzer.relever_to_target_structures(
            recommended_beta_u,
            0.258,  # ENGIE tax rate
            target_structures
        )

        print("\n✓ Unlevering analysis completed successfully")
    except Exception as e:
        print(f"\n✗ Error during unlevering analysis: {e}")
        import traceback
        traceback.print_exc()
        return False

    # Step 4: Report Generation
    print_header("STEP 4: REPORT GENERATION")
    try:
        reporter = ReportGenerator(data_dir=data_dir, output_dir=output_dir)
        reporter.generate_full_report()

        print("\n✓ Report generation completed successfully")
    except Exception as e:
        print(f"\n✗ Error during report generation: {e}")
        import traceback
        traceback.print_exc()
        return False

    # Summary
    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()

    print_header("ANALYSIS COMPLETE")
    print(f"Start time:  {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"End time:    {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Duration:    {duration:.1f} seconds")
    print(f"\nRecommended Unlevered Beta: {recommended_beta_u:.4f}")
    print(f"\nAll outputs saved to: {output_dir}/")
    print("\n" + "="*80)

    return True


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='ENGIE Unlevered Beta Analysis',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run full analysis (download data + compute betas + generate report)
  python run_analysis.py

  # Skip data download (use existing data)
  python run_analysis.py --skip-data

  # Use Blume-adjusted betas
  python run_analysis.py --blume

  # Skip data download and use Blume adjustment
  python run_analysis.py --skip-data --blume
        """
    )

    parser.add_argument('--skip-data', action='store_true',
                       help='Skip market data download (use existing data)')
    parser.add_argument('--blume', action='store_true',
                       help='Use Blume-adjusted betas (beta_adj = 0.67*beta + 0.33)')

    args = parser.parse_args()

    # Run analysis
    success = run_full_analysis(
        skip_data_collection=args.skip_data,
        use_blume=args.blume
    )

    # Exit with appropriate code
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
