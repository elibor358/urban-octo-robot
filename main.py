#!/usr/bin/env python3
"""
Main entry point for Zero Intelligence Traders simulation.

This replicates the experiments from:
Gode, D.K., & Sunder, S. (1993). Allocative Efficiency of Markets with
Zero-Intelligence Traders: Market as a Partial Substitute for Individual
Rationality. Journal of Political Economy, 101(1), 119-137.
"""
import argparse
import sys
from src.config_loader import SimulationConfig
from src.simulation import MarketSimulation
from src.plotting import plot_results, plot_comparison


def run_single_simulation(config_file: str):
    """
    Run a single simulation from a configuration file.

    Args:
        config_file: Path to configuration file
    """
    print(f"Loading configuration from {config_file}")
    config = SimulationConfig.from_file(config_file)

    print("Initializing simulation...")
    simulation = MarketSimulation(config)

    print("Running simulation...")
    results = simulation.run()

    print("\nGenerating plots...")
    plot_results(results, config,
                output_file=config.output_file,
                show=config.show_plots)

    print("\nSimulation complete!")
    return results


def run_comparison(config_files: list):
    """
    Run multiple simulations and compare results.

    Args:
        config_files: List of paths to configuration files
    """
    results_list = []
    labels = []

    for config_file in config_files:
        print(f"\nRunning simulation: {config_file}")
        config = SimulationConfig.from_file(config_file)
        simulation = MarketSimulation(config)
        results = simulation.run()
        results_list.append(results)

        # Create label from budget constraint status
        label = "ZI-C" if config.budget_constraint else "ZI"
        labels.append(label)

    print("\nGenerating comparison plots...")
    plot_comparison(results_list, labels,
                   output_file="comparison.png",
                   show=True)

    print("\nComparison complete!")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Zero Intelligence Traders Market Simulation',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run single simulation
  python main.py config/example_zic.yaml

  # Compare ZI vs ZI-C
  python main.py --compare config/example_zi.yaml config/example_zic.yaml
        """)

    parser.add_argument('config_files', nargs='+',
                       help='Configuration file(s) to run')
    parser.add_argument('--compare', action='store_true',
                       help='Compare multiple simulations')

    args = parser.parse_args()

    try:
        if args.compare:
            if len(args.config_files) < 2:
                print("Error: Comparison requires at least 2 configuration files")
                sys.exit(1)
            run_comparison(args.config_files)
        else:
            if len(args.config_files) > 1:
                print("Warning: Multiple config files provided but --compare not specified.")
                print("Running only the first configuration.")
            run_single_simulation(args.config_files[0])

    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
