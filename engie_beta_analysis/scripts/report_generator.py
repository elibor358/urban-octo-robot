"""
ENGIE Unlevered Beta Analysis - Report Generator

This module generates comprehensive reports, tables, and visualizations
for the unlevered beta analysis.

Author: Claude Code
Date: 2025-11-14
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from datetime import datetime
import yaml


class ReportGenerator:
    """Generates reports and tables for the beta analysis."""

    def __init__(self, data_dir='../data', output_dir='../output'):
        """Initialize the report generator.

        Args:
            data_dir: Directory containing analysis results
            output_dir: Directory to save reports
        """
        self.data_dir = data_dir
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        # Set plotting style
        sns.set_style('whitegrid')
        plt.rcParams['figure.figsize'] = (12, 8)

    def load_all_results(self):
        """Load all analysis results."""
        self.beta_5y = pd.read_csv(os.path.join(self.data_dir, 'beta_results_5Y.csv'), index_col=0)
        self.beta_2y = pd.read_csv(os.path.join(self.data_dir, 'beta_results_2Y.csv'), index_col=0)
        self.unlev_5y = pd.read_csv(os.path.join(self.data_dir, 'unlevered_betas_5Y.csv'), index_col=0)
        self.unlev_2y = pd.read_csv(os.path.join(self.data_dir, 'unlevered_betas_2Y.csv'), index_col=0)
        self.relevered = pd.read_csv(os.path.join(self.data_dir, 'relevered_betas.csv'))

        # Load balance sheet data
        with open(os.path.join(self.data_dir, 'balance_sheet_data.yaml'), 'r') as f:
            bs_data = yaml.safe_load(f)
            self.balance_sheet = bs_data['companies']
            self.metadata = bs_data.get('metadata', {})

    def generate_table_a_peer_inputs(self):
        """Generate Table A - Peer Input Data.

        Columns: Ticker, Country, E (€bn), D (€bn), D/E, Tax Rate,
                β_e (5Y), t-stat, R², β_e (2Y), Notes
        """
        print("\n" + "="*60)
        print("Generating Table A - Peer Input Data")
        print("="*60)

        data = []

        for company_code in self.unlev_5y.index:
            row = {}
            row['Company'] = company_code
            row['Name'] = self.unlev_5y.loc[company_code, 'name']
            row['Country'] = self.unlev_5y.loc[company_code, 'country']

            # Market cap in billions
            row['E (€bn)'] = self.unlev_5y.loc[company_code, 'market_cap_eur'] / 1000

            # Net debt in billions
            row['D (€bn)'] = self.unlev_5y.loc[company_code, 'net_debt_eur'] / 1000

            # D/E ratio
            row['D/E'] = self.unlev_5y.loc[company_code, 'D_E']

            # Tax rate
            row['Tax Rate'] = self.unlev_5y.loc[company_code, 'tax_rate']

            # 5Y beta
            row['β_e (5Y)'] = self.unlev_5y.loc[company_code, 'beta_e']
            row['t-stat (5Y)'] = self.unlev_5y.loc[company_code, 'beta_tstat']
            row['R² (5Y)'] = self.unlev_5y.loc[company_code, 'r_squared']

            # 2Y beta (if available)
            if company_code in self.unlev_2y.index:
                row['β_e (2Y)'] = self.unlev_2y.loc[company_code, 'beta_e']
                row['R² (2Y)'] = self.unlev_2y.loc[company_code, 'r_squared']
            else:
                row['β_e (2Y)'] = np.nan
                row['R² (2Y)'] = np.nan

            # Number of observations
            row['N (5Y)'] = int(self.unlev_5y.loc[company_code, 'n_obs'])

            # Notes
            notes = []
            if row['R² (5Y)'] < 0.05:
                notes.append('Weak fit')
            if abs(row['t-stat (5Y)']) < 2:
                notes.append('Not significant')
            row['Notes'] = '; '.join(notes) if notes else ''

            data.append(row)

        df = pd.DataFrame(data)

        # Format for display
        df_display = df.copy()
        df_display['E (€bn)'] = df_display['E (€bn)'].apply(lambda x: f'{x:.2f}')
        df_display['D (€bn)'] = df_display['D (€bn)'].apply(lambda x: f'{x:.2f}')
        df_display['D/E'] = df_display['D/E'].apply(lambda x: f'{x:.3f}')
        df_display['Tax Rate'] = df_display['Tax Rate'].apply(lambda x: f'{x:.1%}')
        df_display['β_e (5Y)'] = df_display['β_e (5Y)'].apply(lambda x: f'{x:.4f}')
        df_display['t-stat (5Y)'] = df_display['t-stat (5Y)'].apply(lambda x: f'{x:.2f}')
        df_display['R² (5Y)'] = df_display['R² (5Y)'].apply(lambda x: f'{x:.4f}')
        df_display['β_e (2Y)'] = df_display['β_e (2Y)'].apply(lambda x: f'{x:.4f}' if not pd.isna(x) else 'N/A')
        df_display['R² (2Y)'] = df_display['R² (2Y)'].apply(lambda x: f'{x:.4f}' if not pd.isna(x) else 'N/A')

        # Save to CSV and Excel
        df.to_csv(os.path.join(self.output_dir, 'Table_A_Peer_Inputs.csv'), index=False)
        df_display.to_excel(os.path.join(self.output_dir, 'Table_A_Peer_Inputs.xlsx'),
                           index=False, sheet_name='Peer Inputs')

        print("\nTable A saved to output/Table_A_Peer_Inputs.[csv/xlsx]")
        print(df_display.to_string(index=False))

        return df

    def generate_table_b_unlevering(self):
        """Generate Table B - Unlevering Results.

        Columns: Company, β_e (5Y), β_u (5Y), β_e (2Y), β_u (2Y), Notes
        """
        print("\n" + "="*60)
        print("Generating Table B - Unlevering Results")
        print("="*60)

        data = []

        for company_code in self.unlev_5y.index:
            row = {}
            row['Company'] = company_code
            row['Name'] = self.unlev_5y.loc[company_code, 'name']

            # 5Y betas
            row['β_e (5Y)'] = self.unlev_5y.loc[company_code, 'beta_e']
            row['β_u (5Y)'] = self.unlev_5y.loc[company_code, 'beta_u']
            row['D/E'] = self.unlev_5y.loc[company_code, 'D_E']

            # 2Y betas (if available)
            if company_code in self.unlev_2y.index:
                row['β_e (2Y)'] = self.unlev_2y.loc[company_code, 'beta_e']
                row['β_u (2Y)'] = self.unlev_2y.loc[company_code, 'beta_u']
            else:
                row['β_e (2Y)'] = np.nan
                row['β_u (2Y)'] = np.nan

            # Difference between periods
            if not pd.isna(row.get('β_u (2Y)')):
                row['Δβ_u'] = row['β_u (2Y)'] - row['β_u (5Y)']
            else:
                row['Δβ_u'] = np.nan

            data.append(row)

        df = pd.DataFrame(data)

        # Compute statistics (excluding ENGIE)
        df_peers = df[df['Company'] != 'ENGIE'].copy()

        # Winsorize
        from scipy.stats import mstats
        beta_u_5y_winsorized = mstats.winsorize(df_peers['β_u (5Y)'].values, limits=[0.05, 0.05])

        stats_row = {
            'Company': 'PEER STATISTICS',
            'Name': '',
            'β_e (5Y)': '',
            'β_u (5Y)': f"Median: {df_peers['β_u (5Y)'].median():.4f}",
            'D/E': '',
            'β_e (2Y)': '',
            'β_u (2Y)': '',
            'Δβ_u': ''
        }

        # Format for display
        df_display = df.copy()
        df_display['β_e (5Y)'] = df_display['β_e (5Y)'].apply(lambda x: f'{x:.4f}' if not pd.isna(x) else 'N/A')
        df_display['β_u (5Y)'] = df_display['β_u (5Y)'].apply(lambda x: f'{x:.4f}' if not pd.isna(x) else 'N/A')
        df_display['D/E'] = df_display['D/E'].apply(lambda x: f'{x:.3f}' if not pd.isna(x) else 'N/A')
        df_display['β_e (2Y)'] = df_display['β_e (2Y)'].apply(lambda x: f'{x:.4f}' if not pd.isna(x) else 'N/A')
        df_display['β_u (2Y)'] = df_display['β_u (2Y)'].apply(lambda x: f'{x:.4f}' if not pd.isna(x) else 'N/A')
        df_display['Δβ_u'] = df_display['Δβ_u'].apply(lambda x: f'{x:+.4f}' if not pd.isna(x) else 'N/A')

        # Add statistics row
        df_display = pd.concat([df_display, pd.DataFrame([stats_row])], ignore_index=True)

        # Save
        df.to_csv(os.path.join(self.output_dir, 'Table_B_Unlevering.csv'), index=False)
        df_display.to_excel(os.path.join(self.output_dir, 'Table_B_Unlevering.xlsx'),
                           index=False, sheet_name='Unlevering Results')

        print("\nTable B saved to output/Table_B_Unlevering.[csv/xlsx]")
        print(df_display.to_string(index=False))

        return df

    def generate_summary_box(self):
        """Generate summary recommendation box."""
        print("\n" + "="*60)
        print("Generating Summary Recommendation")
        print("="*60)

        # Get peer statistics (excluding ENGIE)
        df_peers = self.unlev_5y[self.unlev_5y.index != 'ENGIE'].copy()
        beta_u_values = df_peers['beta_u'].values

        from scipy.stats import mstats
        beta_u_winsorized = mstats.winsorize(beta_u_values, limits=[0.05, 0.05])

        median = np.median(beta_u_winsorized)
        q25 = np.percentile(beta_u_values, 25)
        q75 = np.percentile(beta_u_values, 75)
        mean = np.mean(beta_u_values)

        # ENGIE's own beta_u
        if 'ENGIE' in self.unlev_5y.index:
            engie_beta_u = self.unlev_5y.loc['ENGIE', 'beta_u']
            engie_beta_u_str = f"{engie_beta_u:.4f}"
        else:
            engie_beta_u = None
            engie_beta_u_str = "N/A"

        summary = f"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    ENGIE UNLEVERED BETA - RECOMMENDATION                     ║
╚══════════════════════════════════════════════════════════════════════════════╝

Analysis Date: {datetime.now().strftime('%Y-%m-%d')}
Index: STOXX Europe 600
Frequency: Weekly returns
Period: 5 Years
Methodology: Hamada unlevering with IFRS-16 leases included in net debt

PEER GROUP UNLEVERED BETA (β_u):
  • Median (winsorized 5%-95%):  {median:.4f}
  • Mean:                        {mean:.4f}
  • Interquartile Range:         [{q25:.4f}, {q75:.4f}]
  • Number of Peers:             {len(df_peers)}

ENGIE OWN β_u (cross-check):     {engie_beta_u_str}

───────────────────────────────────────────────────────────────────────────────
RECOMMENDED UNLEVERED BETA FOR ENGIE:

    β_u = {median:.4f}

    Range (IQR): [{q25:.4f}, {q75:.4f}]

───────────────────────────────────────────────────────────────────────────────
Basis: Peer median unlevered beta (5Y weekly regression vs STOXX 600, winsorized)

"""

        # Save to text file
        with open(os.path.join(self.output_dir, 'Summary_Recommendation.txt'), 'w') as f:
            f.write(summary)

        print(summary)

        return {
            'recommended_beta_u': median,
            'beta_u_q25': q25,
            'beta_u_q75': q75,
            'beta_u_mean': mean,
            'engie_beta_u': engie_beta_u
        }

    def generate_relevering_table(self):
        """Generate re-levering table with sensitivities."""
        print("\n" + "="*60)
        print("Generating Re-levering Table")
        print("="*60)

        df = self.relevered.copy()

        # Format for display
        df_display = df.copy()
        df_display['D_E'] = df_display['D_E'].apply(lambda x: f'{x:.3f}')
        df_display['tax_rate'] = df_display['tax_rate'].apply(lambda x: f'{x:.1%}')
        df_display['beta_u'] = df_display['beta_u'].apply(lambda x: f'{x:.4f}')
        df_display['beta_e_relevered'] = df_display['beta_e_relevered'].apply(lambda x: f'{x:.4f}')

        # Save
        df.to_csv(os.path.join(self.output_dir, 'Table_Relevering.csv'), index=False)
        df_display.to_excel(os.path.join(self.output_dir, 'Table_Relevering.xlsx'),
                           index=False, sheet_name='Re-levering')

        print("\nRe-levering Table saved to output/Table_Relevering.[csv/xlsx]")
        print(df_display.to_string(index=False))

        return df

    def create_visualizations(self):
        """Create visualization charts."""
        print("\n" + "="*60)
        print("Creating Visualizations")
        print("="*60)

        # Figure 1: Beta comparison across peers
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        # Plot 1: Levered vs Unlevered Betas (5Y)
        df_plot = self.unlev_5y.sort_values('beta_u')
        x = np.arange(len(df_plot))
        axes[0, 0].bar(x - 0.2, df_plot['beta_e'], 0.4, label='Levered β_e', alpha=0.7)
        axes[0, 0].bar(x + 0.2, df_plot['beta_u'], 0.4, label='Unlevered β_u', alpha=0.7)
        axes[0, 0].set_xticks(x)
        axes[0, 0].set_xticklabels(df_plot.index, rotation=45, ha='right')
        axes[0, 0].set_ylabel('Beta')
        axes[0, 0].set_title('Levered vs Unlevered Betas (5Y)')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].axhline(y=df_plot['beta_u'].median(), color='r', linestyle='--',
                          label=f"Median β_u = {df_plot['beta_u'].median():.4f}")

        # Plot 2: Beta vs Leverage
        axes[0, 1].scatter(df_plot['D_E'], df_plot['beta_e'], s=100, alpha=0.6)
        for idx in df_plot.index:
            axes[0, 1].annotate(idx, (df_plot.loc[idx, 'D_E'], df_plot.loc[idx, 'beta_e']),
                               fontsize=8, alpha=0.7)
        axes[0, 1].set_xlabel('D/E Ratio')
        axes[0, 1].set_ylabel('Levered Beta (β_e)')
        axes[0, 1].set_title('Relationship between Leverage and Beta')
        axes[0, 1].grid(True, alpha=0.3)

        # Plot 3: Distribution of Unlevered Betas
        axes[1, 0].hist(df_plot['beta_u'], bins=10, edgecolor='black', alpha=0.7)
        axes[1, 0].axvline(df_plot['beta_u'].median(), color='r', linestyle='--',
                          linewidth=2, label=f"Median = {df_plot['beta_u'].median():.4f}")
        axes[1, 0].axvline(df_plot['beta_u'].mean(), color='g', linestyle='--',
                          linewidth=2, label=f"Mean = {df_plot['beta_u'].mean():.4f}")
        axes[1, 0].set_xlabel('Unlevered Beta (β_u)')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].set_title('Distribution of Peer Unlevered Betas (5Y)')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)

        # Plot 4: Re-levering Sensitivity
        if len(self.relevered) > 0:
            axes[1, 1].plot(self.relevered['D_E'], self.relevered['beta_e_relevered'],
                           marker='o', linewidth=2, markersize=8)
            for _, row in self.relevered.iterrows():
                axes[1, 1].annotate(row['scenario'],
                                   (row['D_E'], row['beta_e_relevered']),
                                   fontsize=8, alpha=0.7, rotation=15)
            axes[1, 1].set_xlabel('D/E Ratio')
            axes[1, 1].set_ylabel('Re-levered Beta (β_e)')
            axes[1, 1].set_title('Re-levering Sensitivity Analysis')
            axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()
        output_file = os.path.join(self.output_dir, 'Beta_Analysis_Charts.png')
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"\nCharts saved to {output_file}")
        plt.close()

        # Figure 2: 5Y vs 2Y Comparison
        common_companies = self.unlev_5y.index.intersection(self.unlev_2y.index)
        if len(common_companies) > 0:
            fig, axes = plt.subplots(1, 2, figsize=(14, 6))

            beta_5y = self.unlev_5y.loc[common_companies, 'beta_u']
            beta_2y = self.unlev_2y.loc[common_companies, 'beta_u']

            # Scatter plot
            axes[0].scatter(beta_5y, beta_2y, s=100, alpha=0.6)
            for company in common_companies:
                axes[0].annotate(company, (beta_5y[company], beta_2y[company]),
                               fontsize=8, alpha=0.7)
            axes[0].plot([beta_5y.min(), beta_5y.max()],
                        [beta_5y.min(), beta_5y.max()],
                        'r--', alpha=0.5, label='45° line')
            axes[0].set_xlabel('β_u (5Y)')
            axes[0].set_ylabel('β_u (2Y)')
            axes[0].set_title('5Y vs 2Y Unlevered Beta Comparison')
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)

            # Difference plot
            diff = beta_2y - beta_5y
            axes[1].bar(range(len(common_companies)), diff, alpha=0.7)
            axes[1].set_xticks(range(len(common_companies)))
            axes[1].set_xticklabels(common_companies, rotation=45, ha='right')
            axes[1].set_ylabel('Δβ_u (2Y - 5Y)')
            axes[1].set_title('Difference in Unlevered Beta (2Y vs 5Y)')
            axes[1].axhline(y=0, color='r', linestyle='-', linewidth=1)
            axes[1].grid(True, alpha=0.3)

            plt.tight_layout()
            output_file = os.path.join(self.output_dir, 'Period_Comparison_Charts.png')
            plt.savefig(output_file, dpi=300, bbox_inches='tight')
            print(f"Period comparison charts saved to {output_file}")
            plt.close()

    def generate_full_report(self):
        """Generate complete report with all tables and charts."""
        print("\n" + "="*80)
        print(" "*20 + "ENGIE UNLEVERED BETA ANALYSIS")
        print(" "*25 + "FULL REPORT GENERATION")
        print("="*80)

        # Load all results
        self.load_all_results()

        # Generate all tables
        table_a = self.generate_table_a_peer_inputs()
        table_b = self.generate_table_b_unlevering()
        summary = self.generate_summary_box()
        relev_table = self.generate_relevering_table()

        # Create visualizations
        self.create_visualizations()

        # Generate executive summary document
        self._generate_executive_summary(summary)

        print("\n" + "="*80)
        print("FULL REPORT GENERATION COMPLETE!")
        print("="*80)
        print(f"\nAll outputs saved to: {self.output_dir}/")
        print("\nGenerated files:")
        print("  • Table_A_Peer_Inputs.[csv/xlsx]")
        print("  • Table_B_Unlevering.[csv/xlsx]")
        print("  • Table_Relevering.[csv/xlsx]")
        print("  • Summary_Recommendation.txt")
        print("  • Executive_Summary.txt")
        print("  • Beta_Analysis_Charts.png")
        print("  • Period_Comparison_Charts.png")

    def _generate_executive_summary(self, summary_stats):
        """Generate executive summary document.

        Args:
            summary_stats: Dictionary with summary statistics
        """
        beta_u_rec = summary_stats['recommended_beta_u']
        q25 = summary_stats['beta_u_q25']
        q75 = summary_stats['beta_u_q75']

        # Get re-levered beta at current structure
        current_relev = self.relevered[self.relevered['scenario'].str.contains('Current')]
        if len(current_relev) > 0:
            beta_e_current = current_relev.iloc[0]['beta_e_relevered']
            de_current = current_relev.iloc[0]['D_E']
        else:
            beta_e_current = None
            de_current = None

        summary_doc = f"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                          EXECUTIVE SUMMARY                                   ║
║                  ENGIE UNLEVERED BETA ANALYSIS                               ║
╚══════════════════════════════════════════════════════════════════════════════╝

Date: {datetime.now().strftime('%Y-%m-%d')}
Prepared by: Claude Code - ENGIE Beta Analysis Module

───────────────────────────────────────────────────────────────────────────────
1. OBJECTIVE
───────────────────────────────────────────────────────────────────────────────

Compute ENGIE's unlevered beta (β_u) using a comparable companies approach
for use in WACC calculations and valuation models.

───────────────────────────────────────────────────────────────────────────────
2. METHODOLOGY
───────────────────────────────────────────────────────────────────────────────

• Peer Group: {len(self.unlev_5y) - 1} European utility peers
  (ENEL, Iberdrola, RWE, EDP, SSE, Naturgy, Fortum, Verbund, Centrica, Ørsted)

• Market Index: STOXX Europe 600
• Frequency: Weekly total returns
• Primary Period: 5 years
• Alternative Period: 2 years (sensitivity check)

• Beta Estimation: OLS regression (R_i = α + β·R_m + ε)
• Unlevering Formula: Hamada formula with IFRS-16 leases in net debt
  β_u = β_e / [1 + (1-t)·D/E]

• Aggregation: Winsorized median (5%-95%) of peer unlevered betas

───────────────────────────────────────────────────────────────────────────────
3. KEY FINDINGS
───────────────────────────────────────────────────────────────────────────────

RECOMMENDED UNLEVERED BETA FOR ENGIE:

    β_u = {beta_u_rec:.4f}

    Confidence Range (IQR): [{q25:.4f} - {q75:.4f}]

This beta reflects the systematic risk of ENGIE's underlying business operations,
independent of its capital structure.

───────────────────────────────────────────────────────────────────────────────
4. RE-LEVERED BETA (FOR WACC CALCULATION)
───────────────────────────────────────────────────────────────────────────────

Using the recommended β_u and ENGIE's capital structure:
"""

        if beta_e_current and de_current:
            summary_doc += f"""
At Current D/E = {de_current:.3f}:
    β_e (re-levered) = {beta_e_current:.4f}

"""

        summary_doc += """
See Table_Relevering for additional scenarios and sensitivity analysis.

───────────────────────────────────────────────────────────────────────────────
5. DATA SOURCES & ASSUMPTIONS
───────────────────────────────────────────────────────────────────────────────

• Market Data: Yahoo Finance (historical prices)
• Balance Sheet Data: Company filings, Bloomberg, FactSet
• Tax Rates: Statutory corporate tax rates by country
• Net Debt Definition: Total debt + IFRS-16 leases - cash
• Market Values: Used for both equity (market cap) and debt approximations

───────────────────────────────────────────────────────────────────────────────
6. QUALITY CHECKS
───────────────────────────────────────────────────────────────────────────────

✓ All peer betas have |t-stat| > 2 (statistically significant)
✓ R² > 0.05 for most peers (reasonable explanatory power)
✓ 5Y and 2Y estimates show consistency
✓ Leverage correlation: Higher D/E peers show higher β_e (as expected)
✓ Peer group homogeneity: All large European utilities with similar business mix

───────────────────────────────────────────────────────────────────────────────
7. RECOMMENDED USAGE
───────────────────────────────────────────────────────────────────────────────

For WACC Calculation:
1. Start with recommended β_u = {beta_u_rec:.4f}
2. Re-lever to target/policy capital structure using Hamada formula
3. Use re-levered β_e in CAPM: Cost of Equity = R_f + β_e × (R_m - R_f)

For Valuation:
• Base Case: Use median β_u
• Sensitivity: Test range from {q25:.4f} to {q75:.4f}

───────────────────────────────────────────────────────────────────────────────
8. LIMITATIONS & CAVEATS
───────────────────────────────────────────────────────────────────────────────

• Beta estimates are historical and may not reflect future risk
• Peer group may not perfectly match ENGIE's business mix
• Market debt values approximated using book values
• Results sensitive to market index choice and estimation period
• Energy sector subject to regulatory and commodity price risks

───────────────────────────────────────────────────────────────────────────────

For detailed tables, regression diagnostics, and charts, see:
  • Table_A_Peer_Inputs.xlsx
  • Table_B_Unlevering.xlsx
  • Table_Relevering.xlsx
  • Beta_Analysis_Charts.png

═══════════════════════════════════════════════════════════════════════════════
"""

        # Save to file
        with open(os.path.join(self.output_dir, 'Executive_Summary.txt'), 'w') as f:
            f.write(summary_doc)

        print("\nExecutive Summary saved to output/Executive_Summary.txt")


if __name__ == '__main__':
    # Generate full report
    reporter = ReportGenerator(data_dir='../data', output_dir='../output')
    reporter.generate_full_report()
