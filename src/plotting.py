"""
Visualization module for Zero Intelligence Traders simulation results.
"""
import matplotlib.pyplot as plt
import numpy as np
from typing import Dict, Any, List


def plot_results(results: Dict[str, Any], config, output_file: str = None,
                show: bool = True):
    """
    Create plots similar to those in the Gode & Sunder (1993) paper.

    Args:
        results: Dictionary containing simulation results
        config: SimulationConfig instance
        output_file: Path to save the plot (optional)
        show: Whether to display the plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f'Zero Intelligence Traders Simulation\n'
                f'Budget Constraint: {config.budget_constraint}',
                fontsize=14, fontweight='bold')

    # Plot 1: Allocative Efficiency over time
    ax1 = axes[0, 0]
    efficiencies = results['efficiencies']
    ax1.plot(efficiencies, linewidth=0.5, alpha=0.7)
    ax1.axhline(y=results['mean_efficiency'], color='r', linestyle='--',
               label=f'Mean: {results["mean_efficiency"]:.2f}%')
    ax1.set_xlabel('Period')
    ax1.set_ylabel('Allocative Efficiency (%)')
    ax1.set_title('Allocative Efficiency Over Time')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim([0, 105])

    # Plot 2: Distribution of Allocative Efficiency
    ax2 = axes[0, 1]
    ax2.hist(efficiencies, bins=30, edgecolor='black', alpha=0.7)
    ax2.axvline(x=results['mean_efficiency'], color='r', linestyle='--',
               label=f'Mean: {results["mean_efficiency"]:.2f}%')
    ax2.set_xlabel('Allocative Efficiency (%)')
    ax2.set_ylabel('Frequency')
    ax2.set_title('Distribution of Allocative Efficiency')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Plot 3: Number of Trades per Period
    ax3 = axes[1, 0]
    num_trades = results['num_trades']
    ax3.plot(num_trades, linewidth=0.5, alpha=0.7)
    ax3.axhline(y=results['mean_num_trades'], color='r', linestyle='--',
               label=f'Mean: {results["mean_num_trades"]:.2f}')
    ax3.set_xlabel('Period')
    ax3.set_ylabel('Number of Trades')
    ax3.set_title('Number of Trades per Period')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # Plot 4: Distribution of Trade Prices
    ax4 = axes[1, 1]
    if results['prices']:
        ax4.hist(results['prices'], bins=30, edgecolor='black', alpha=0.7)
        ax4.axvline(x=results['mean_price'], color='r', linestyle='--',
                   label=f'Mean: {results["mean_price"]:.2f}')
        ax4.set_xlabel('Price')
        ax4.set_ylabel('Frequency')
        ax4.set_title('Distribution of Trade Prices')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
    else:
        ax4.text(0.5, 0.5, 'No trades occurred',
                ha='center', va='center', transform=ax4.transAxes)
        ax4.set_title('Distribution of Trade Prices')

    plt.tight_layout()

    if output_file:
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        print(f"Plot saved to {output_file}")

    if show:
        plt.show()
    else:
        plt.close()


def plot_comparison(results_list: List[Dict[str, Any]],
                   labels: List[str],
                   output_file: str = None,
                   show: bool = True):
    """
    Create comparison plots for multiple simulation runs.
    Useful for comparing ZI vs ZI-C traders.

    Args:
        results_list: List of result dictionaries
        labels: Labels for each simulation
        output_file: Path to save the plot (optional)
        show: Whether to display the plot
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Comparison of Simulations', fontsize=14, fontweight='bold')

    # Plot 1: Mean Allocative Efficiency Comparison
    ax1 = axes[0]
    mean_effs = [r['mean_efficiency'] for r in results_list]
    colors = ['skyblue', 'lightcoral', 'lightgreen', 'gold']
    bars = ax1.bar(labels, mean_effs, color=colors[:len(labels)],
                   edgecolor='black', alpha=0.7)
    ax1.set_ylabel('Mean Allocative Efficiency (%)')
    ax1.set_title('Mean Allocative Efficiency Comparison')
    ax1.set_ylim([0, 105])
    ax1.grid(True, alpha=0.3, axis='y')

    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}%',
                ha='center', va='bottom')

    # Plot 2: Efficiency Distribution Comparison
    ax2 = axes[1]
    for i, (results, label) in enumerate(zip(results_list, labels)):
        ax2.hist(results['efficiencies'], bins=30, alpha=0.5,
                label=label, edgecolor='black')
    ax2.set_xlabel('Allocative Efficiency (%)')
    ax2.set_ylabel('Frequency')
    ax2.set_title('Efficiency Distribution Comparison')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if output_file:
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        print(f"Comparison plot saved to {output_file}")

    if show:
        plt.show()
    else:
        plt.close()
