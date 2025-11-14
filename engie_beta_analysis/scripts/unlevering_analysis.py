"""
ENGIE Unlevered Beta Analysis - Unlevering & Re-levering Module

This module:
1. Unleverages equity betas using the Hamada formula
2. Computes robust statistics (median, IQR, winsorization)
3. Re-levers betas to target capital structures

Author: Claude Code
Date: 2025-11-14
"""

import pandas as pd
import numpy as np
import yaml
import os
from scipy import stats


class UnleveringAnalysis:
    """Performs unlevering and re-levering of betas."""

    def __init__(self, data_dir='../data'):
        """Initialize the unlevering analyzer.

        Args:
            data_dir: Directory containing beta results and balance sheet data
        """
        self.data_dir = data_dir
        self.balance_sheet_data = None
        self.beta_results = {}
        self.unlevered_results = {}

    def load_balance_sheet_data(self):
        """Load balance sheet data from YAML file."""
        bs_file = os.path.join(self.data_dir, 'balance_sheet_data.yaml')

        with open(bs_file, 'r') as f:
            data = yaml.safe_load(f)

        self.balance_sheet_data = data['companies']
        print(f"Loaded balance sheet data for {len(self.balance_sheet_data)} companies")

        return self.balance_sheet_data

    def load_beta_results(self, period='5Y'):
        """Load beta regression results.

        Args:
            period: '5Y' or '2Y'

        Returns:
            DataFrame with beta results
        """
        beta_file = os.path.join(self.data_dir, f'beta_results_{period}.csv')
        df = pd.read_csv(beta_file, index_col=0)
        self.beta_results[period] = df

        return df

    def compute_unlevered_beta_hamada(self, beta_e, debt_to_equity, tax_rate):
        """Compute unlevered beta using Hamada formula.

        Formula: β_u = β_e / (1 + (1 - t) * D/E)

        Args:
            beta_e: Levered (equity) beta
            debt_to_equity: Market D/E ratio
            tax_rate: Marginal tax rate

        Returns:
            Unlevered beta
        """
        if debt_to_equity < 0:
            # Net cash position - use D/E = 0
            debt_to_equity = 0

        beta_u = beta_e / (1 + (1 - tax_rate) * debt_to_equity)

        return beta_u

    def compute_relevered_beta_hamada(self, beta_u, debt_to_equity, tax_rate):
        """Compute re-levered beta using Hamada formula.

        Formula: β_e = β_u * (1 + (1 - t) * D/E)

        Args:
            beta_u: Unlevered beta
            debt_to_equity: Target market D/E ratio
            tax_rate: Marginal tax rate

        Returns:
            Re-levered (equity) beta
        """
        beta_e = beta_u * (1 + (1 - tax_rate) * debt_to_equity)

        return beta_e

    def winsorize_data(self, data, lower_pct=0.05, upper_pct=0.95):
        """Winsorize data at specified percentiles.

        Args:
            data: Array or Series of values
            lower_pct: Lower percentile (default 5%)
            upper_pct: Upper percentile (default 95%)

        Returns:
            Winsorized data
        """
        return stats.mstats.winsorize(data, limits=[lower_pct, 1-upper_pct])

    def unlever_all_peers(self, period='5Y', use_blume=False):
        """Unlever all peer betas.

        Args:
            period: '5Y' or '2Y'
            use_blume: Whether to use Blume-adjusted betas

        Returns:
            DataFrame with unlevering results
        """
        print(f"\n{'='*60}")
        print(f"Unlevering Peer Betas - {period} Period")
        print(f"{'='*60}")

        # Load data
        if period not in self.beta_results:
            self.load_beta_results(period)
        if self.balance_sheet_data is None:
            self.load_balance_sheet_data()

        beta_df = self.beta_results[period]
        results_list = []

        for company_code in beta_df.index:
            if company_code not in self.balance_sheet_data:
                print(f"Warning: No balance sheet data for {company_code}")
                continue

            bs_data = self.balance_sheet_data[company_code]
            beta_row = beta_df.loc[company_code]

            # Get equity beta
            if use_blume and 'beta_blume' in beta_row:
                beta_e = beta_row['beta_blume']
                beta_type = 'blume'
            else:
                beta_e = beta_row['beta']
                beta_type = 'raw'

            # Get balance sheet items
            market_cap = bs_data.get('market_cap_eur', 0)
            net_debt = bs_data.get('net_debt_eur', bs_data.get('net_debt', 0))
            tax_rate = bs_data.get('tax_rate', 0.25)

            # Compute D/E ratio
            if market_cap > 0:
                debt_to_equity = net_debt / market_cap
            else:
                print(f"Warning: Invalid market cap for {company_code}")
                continue

            # Handle net cash (negative D/E)
            if debt_to_equity < 0:
                print(f"Note: {company_code} is in net cash position (D/E = {debt_to_equity:.2f})")
                debt_to_equity = 0

            # Compute unlevered beta
            beta_u = self.compute_unlevered_beta_hamada(beta_e, debt_to_equity, tax_rate)

            result = {
                'company': company_code,
                'name': bs_data['name'],
                'country': bs_data['country'],
                'market_cap_eur': market_cap,
                'net_debt_eur': net_debt,
                'D_E': debt_to_equity,
                'tax_rate': tax_rate,
                'beta_e': beta_e,
                'beta_type': beta_type,
                'beta_u': beta_u,
                'r_squared': beta_row['r_squared'],
                'beta_tstat': beta_row['beta_tstat'],
                'n_obs': beta_row['n_obs']
            }

            results_list.append(result)

            print(f"\n{company_code} ({bs_data['name']}):")
            print(f"  Market Cap: €{market_cap:,.0f}M")
            print(f"  Net Debt: €{net_debt:,.0f}M")
            print(f"  D/E: {debt_to_equity:.3f}")
            print(f"  Tax Rate: {tax_rate:.1%}")
            print(f"  β_e ({beta_type}): {beta_e:.4f}")
            print(f"  β_u: {beta_u:.4f}")

        results_df = pd.DataFrame(results_list)
        results_df = results_df.set_index('company')

        # Save results
        suffix = '_blume' if use_blume else ''
        output_file = os.path.join(self.data_dir, f'unlevered_betas_{period}{suffix}.csv')
        results_df.to_csv(output_file)
        print(f"\nResults saved to {output_file}")

        self.unlevered_results[f'{period}{suffix}'] = results_df

        return results_df

    def compute_peer_statistics(self, period='5Y', use_blume=False, exclude_engie=True):
        """Compute peer group statistics for unlevered betas.

        Args:
            period: '5Y' or '2Y'
            use_blume: Whether to use Blume-adjusted results
            exclude_engie: Whether to exclude ENGIE from peer statistics

        Returns:
            Dictionary with statistics
        """
        suffix = '_blume' if use_blume else ''
        key = f'{period}{suffix}'

        if key not in self.unlevered_results:
            self.unlever_all_peers(period, use_blume)

        df = self.unlevered_results[key].copy()

        # Exclude ENGIE from peer group if requested
        if exclude_engie and 'ENGIE' in df.index:
            engie_data = df.loc['ENGIE'].to_dict()
            df = df.drop('ENGIE')
        else:
            engie_data = None

        # Get unlevered betas
        beta_u_values = df['beta_u'].values

        # Winsorize at 5% and 95%
        beta_u_winsorized = self.winsorize_data(beta_u_values, 0.05, 0.95)

        # Compute statistics
        stats_dict = {
            'period': period,
            'use_blume': use_blume,
            'n_peers': len(df),
            'beta_u_raw_mean': np.mean(beta_u_values),
            'beta_u_raw_median': np.median(beta_u_values),
            'beta_u_raw_std': np.std(beta_u_values),
            'beta_u_raw_min': np.min(beta_u_values),
            'beta_u_raw_max': np.max(beta_u_values),
            'beta_u_winsorized_mean': np.mean(beta_u_winsorized),
            'beta_u_winsorized_median': np.median(beta_u_winsorized),
            'beta_u_25pct': np.percentile(beta_u_values, 25),
            'beta_u_75pct': np.percentile(beta_u_values, 75),
            'beta_u_IQR': np.percentile(beta_u_values, 75) - np.percentile(beta_u_values, 25),
            'engie_beta_u': engie_data['beta_u'] if engie_data else None,
            'engie_beta_e': engie_data['beta_e'] if engie_data else None,
            'engie_D_E': engie_data['D_E'] if engie_data else None
        }

        print(f"\n{'='*60}")
        print(f"Peer Group Unlevered Beta Statistics - {period}")
        if use_blume:
            print("(Using Blume-adjusted equity betas)")
        print(f"{'='*60}")
        print(f"Number of peers: {stats_dict['n_peers']}")
        print(f"\nRaw (before winsorization):")
        print(f"  Mean: {stats_dict['beta_u_raw_mean']:.4f}")
        print(f"  Median: {stats_dict['beta_u_raw_median']:.4f}")
        print(f"  Std Dev: {stats_dict['beta_u_raw_std']:.4f}")
        print(f"  Range: [{stats_dict['beta_u_raw_min']:.4f}, {stats_dict['beta_u_raw_max']:.4f}]")
        print(f"\nWinsorized (5%-95%):")
        print(f"  Mean: {stats_dict['beta_u_winsorized_mean']:.4f}")
        print(f"  Median: {stats_dict['beta_u_winsorized_median']:.4f}")
        print(f"\nInterquartile Range:")
        print(f"  25th percentile: {stats_dict['beta_u_25pct']:.4f}")
        print(f"  75th percentile: {stats_dict['beta_u_75pct']:.4f}")
        print(f"  IQR: {stats_dict['beta_u_IQR']:.4f}")

        if engie_data:
            print(f"\nENGIE (for comparison):")
            print(f"  β_e: {stats_dict['engie_beta_e']:.4f}")
            print(f"  D/E: {stats_dict['engie_D_E']:.3f}")
            print(f"  β_u: {stats_dict['engie_beta_u']:.4f}")
            print(f"  Difference from peer median: {stats_dict['engie_beta_u'] - stats_dict['beta_u_winsorized_median']:.4f}")

        return stats_dict

    def relever_to_target_structures(self, recommended_beta_u, engie_tax_rate,
                                     target_structures):
        """Re-lever unlevered beta to different target capital structures.

        Args:
            recommended_beta_u: Recommended unlevered beta
            engie_tax_rate: ENGIE's tax rate
            target_structures: List of (name, D/E) tuples

        Returns:
            DataFrame with re-levered betas
        """
        print(f"\n{'='*60}")
        print("Re-levering to Target Capital Structures")
        print(f"{'='*60}")
        print(f"Recommended β_u: {recommended_beta_u:.4f}")
        print(f"ENGIE Tax Rate: {engie_tax_rate:.1%}")

        results = []

        for name, target_de in target_structures:
            beta_e = self.compute_relevered_beta_hamada(
                recommended_beta_u, target_de, engie_tax_rate
            )

            result = {
                'scenario': name,
                'D_E': target_de,
                'beta_u': recommended_beta_u,
                'tax_rate': engie_tax_rate,
                'beta_e_relevered': beta_e
            }

            results.append(result)

            print(f"\n{name}:")
            print(f"  D/E: {target_de:.3f}")
            print(f"  β_e (re-levered): {beta_e:.4f}")

        results_df = pd.DataFrame(results)

        # Save results
        output_file = os.path.join(self.data_dir, 'relevered_betas.csv')
        results_df.to_csv(output_file, index=False)
        print(f"\nResults saved to {output_file}")

        return results_df


if __name__ == '__main__':
    # Run unlevering analysis
    analyzer = UnleveringAnalysis(data_dir='../data')

    # Load balance sheet data
    analyzer.load_balance_sheet_data()

    # Unlever betas for both periods
    print("\n" + "="*60)
    print("5-YEAR ANALYSIS")
    print("="*60)
    unlev_5y = analyzer.unlever_all_peers('5Y', use_blume=False)
    unlev_5y_blume = analyzer.unlever_all_peers('5Y', use_blume=True)

    print("\n" + "="*60)
    print("2-YEAR ANALYSIS")
    print("="*60)
    unlev_2y = analyzer.unlever_all_peers('2Y', use_blume=False)
    unlev_2y_blume = analyzer.unlever_all_peers('2Y', use_blume=True)

    # Compute peer statistics (primary: 5Y, raw)
    stats_5y = analyzer.compute_peer_statistics('5Y', use_blume=False, exclude_engie=True)
    stats_5y_blume = analyzer.compute_peer_statistics('5Y', use_blume=True, exclude_engie=True)
    stats_2y = analyzer.compute_peer_statistics('2Y', use_blume=False, exclude_engie=True)

    # Recommended beta_u (peer median, 5Y, winsorized)
    recommended_beta_u = stats_5y['beta_u_winsorized_median']

    print(f"\n{'='*60}")
    print("RECOMMENDED UNLEVERED BETA FOR ENGIE")
    print(f"{'='*60}")
    print(f"β_u (recommended): {recommended_beta_u:.4f}")
    print(f"IQR: [{stats_5y['beta_u_25pct']:.4f}, {stats_5y['beta_u_75pct']:.4f}]")
    print(f"Based on: Peer median (5Y weekly vs STOXX 600, winsorized)")

    # Re-lever to target structures
    engie_current_de = stats_5y.get('engie_D_E', 0.656)  # From balance sheet
    peer_median_de = analyzer.unlevered_results['5Y']['D_E'].median()

    target_structures = [
        ("ENGIE Current D/E", engie_current_de),
        ("Peer Median D/E", peer_median_de),
        ("Target D/E = 0.50", 0.50),
        ("Target D/E = 0.75", 0.75),
        ("Target D/E = 1.00", 1.00)
    ]

    relevered = analyzer.relever_to_target_structures(
        recommended_beta_u,
        0.258,  # ENGIE tax rate
        target_structures
    )

    print("\n" + "="*60)
    print("Unlevering Analysis Complete!")
    print("="*60)
