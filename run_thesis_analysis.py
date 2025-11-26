"""
Main Analysis Pipeline for Thesis
Master's Thesis: Commodity Pricing and Financialization

This script runs the complete analysis pipeline for the thesis:
1. Data collection
2. Data preprocessing
3. Descriptive statistics
4. Stochastic model simulations
5. Econometric tests
6. VECM/VAR analysis
7. GARCH volatility modeling
8. Price transmission analysis
9. Visualization and table generation
"""

import yaml
import pandas as pd
import numpy as np
import logging
from pathlib import Path
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent / 'src'))

from src.data.collectors import collect_all_data
from src.data.preprocessing import load_and_preprocess
from src.analysis.descriptive import (
    DescriptiveAnalyzer,
    generate_table_4_1,
    generate_table_4_2
)
from src.models.stochastic_processes import calibrate_model_to_data
from src.analysis.econometric_tests import (
    UnitRootTests,
    CointegrationTests,
    GrangerCausalityTests,
    generate_table_5_1,
    generate_table_5_2
)
from src.models.vecm_var import VECMAnalysis, generate_table_5_3
from src.models.volatility import GARCHAnalysis, analyze_volatility_vs_speculation
from src.analysis.price_transmission import (
    PriceTransmissionAnalysis,
    generate_table_5_4,
    subsample_analysis
)
from src.visualization.plots import (
    figure_3_1_stochastic_processes,
    figure_3_2_futures_term_structure,
    figure_4_1_price_series,
    figure_5_1_impulse_responses,
    figure_5_2_conditional_volatility,
    figure_5_3_volatility_speculation,
    plot_correlation_heatmap,
    plot_acf_pacf,
    plot_price_spread,
    save_table_to_latex
)

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('thesis_analysis.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def load_config(config_path: str = 'config.yaml') -> dict:
    """Load configuration file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    logger.info(f"Configuration loaded from {config_path}")
    return config


def main():
    """Main analysis pipeline"""

    logger.info("=" * 80)
    logger.info("STARTING THESIS ANALYSIS PIPELINE")
    logger.info("=" * 80)

    # Load configuration
    config = load_config()

    # Create output directories
    Path(config['output']['figures_dir']).mkdir(parents=True, exist_ok=True)
    Path(config['output']['tables_dir']).mkdir(parents=True, exist_ok=True)
    Path('data/raw').mkdir(parents=True, exist_ok=True)
    Path('data/processed').mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # STEP 1: Data Collection
    # =========================================================================
    logger.info("\n" + "=" * 80)
    logger.info("STEP 1: DATA COLLECTION")
    logger.info("=" * 80)

    try:
        raw_data = collect_all_data(config)

        # Save raw data
        for name, data in raw_data.items():
            if isinstance(data, pd.DataFrame):
                data.to_csv(f'data/raw/{name}.csv')
            elif isinstance(data, pd.Series):
                data.to_csv(f'data/raw/{name}.csv')

        logger.info("✓ Data collection completed successfully")

    except Exception as e:
        logger.error(f"✗ Data collection failed: {str(e)}")
        logger.error("Please check your API keys and internet connection")
        return

    # =========================================================================
    # STEP 2: Data Preprocessing
    # =========================================================================
    logger.info("\n" + "=" * 80)
    logger.info("STEP 2: DATA PREPROCESSING")
    logger.info("=" * 80)

    processed_data = load_and_preprocess(raw_data, config)

    # Save processed data
    for name, data in processed_data.items():
        if isinstance(data, pd.DataFrame) and not data.empty:
            data.to_csv(f'data/processed/{name}.csv')

    master_df = processed_data['master']
    daily_df = processed_data['daily']

    logger.info("✓ Data preprocessing completed")

    # =========================================================================
    # STEP 3: Descriptive Statistics
    # =========================================================================
    logger.info("\n" + "=" * 80)
    logger.info("STEP 3: DESCRIPTIVE STATISTICS")
    logger.info("=" * 80)

    # Table 4.1: Variable definitions
    table_4_1 = generate_table_4_1(master_df)
    save_table_to_latex(
        table_4_1,
        f"{config['output']['tables_dir']}/table_4_1_variables.tex",
        "Variable Definitions, Sources, and Sample Periods",
        "tab:variables"
    )

    # Table 4.2: Descriptive statistics
    price_vars = ['cocoa_spot', 'cocoa_futures', 'us_chocolate_ppi',
                  'eu_chocolate_hicp']
    price_vars = [v for v in price_vars if v in master_df.columns]

    table_4_2 = generate_table_4_2(master_df, price_vars)
    save_table_to_latex(
        table_4_2,
        f"{config['output']['tables_dir']}/table_4_2_descriptive.tex",
        "Descriptive Statistics",
        "tab:descriptive"
    )

    # Figure 4.1: Price series plot
    figure_4_1_price_series(
        master_df,
        price_vars,
        labels=['Cocoa Spot', 'Cocoa Futures', 'US Chocolate PPI', 'EU Chocolate HICP'],
        save_path=f"{config['output']['figures_dir']}/figure_4_1_price_series.png"
    )

    # Correlation analysis
    analyzer = DescriptiveAnalyzer(master_df)
    corr_matrix = analyzer.correlation_matrix(price_vars)
    plot_correlation_heatmap(
        corr_matrix,
        save_path=f"{config['output']['figures_dir']}/correlation_matrix.png"
    )

    logger.info("✓ Descriptive statistics completed")

    # =========================================================================
    # STEP 4: Stochastic Process Simulations (Chapter 3)
    # =========================================================================
    logger.info("\n" + "=" * 80)
    logger.info("STEP 4: STOCHASTIC PROCESS SIMULATIONS")
    logger.info("=" * 80)

    # Figure 3.1: GBM vs Mean-Reverting
    figure_3_1_stochastic_processes(
        S0=master_df['cocoa_spot'].iloc[-1],
        save_path=f"{config['output']['figures_dir']}/figure_3_1_stochastic_processes.png"
    )

    # Figure 3.2: Futures term structure
    figure_3_2_futures_term_structure(
        spot_price=master_df['cocoa_spot'].iloc[-1],
        save_path=f"{config['output']['figures_dir']}/figure_3_2_term_structure.png"
    )

    # Calibrate models to data
    if 'cocoa_spot' in master_df.columns:
        cocoa_prices = master_df['cocoa_spot'].dropna()

        gbm_calib = calibrate_model_to_data(cocoa_prices, 'gbm', dt=1/12)
        logger.info(f"GBM calibration: μ={gbm_calib['parameters']['mu']:.4f}, "
                   f"σ={gbm_calib['parameters']['sigma']:.4f}")

        schwartz_calib = calibrate_model_to_data(cocoa_prices, 'schwartz', dt=1/12)
        logger.info(f"Schwartz calibration: κ={schwartz_calib['parameters']['kappa']:.4f}, "
                   f"μ={schwartz_calib['parameters']['mu']:.4f}")

    logger.info("✓ Stochastic simulations completed")

    # =========================================================================
    # STEP 5: Unit Root and Cointegration Tests
    # =========================================================================
    logger.info("\n" + "=" * 80)
    logger.info("STEP 5: UNIT ROOT AND COINTEGRATION TESTS")
    logger.info("=" * 80)

    # Table 5.1: Unit root tests
    table_5_1 = generate_table_5_1(master_df, price_vars)
    save_table_to_latex(
        table_5_1,
        f"{config['output']['tables_dir']}/table_5_1_unit_root.tex",
        "Unit Root Test Results",
        "tab:unitroot"
    )

    # Table 5.2: Johansen cointegration
    if len(price_vars) >= 2:
        table_5_2 = generate_table_5_2(master_df, price_vars)
        save_table_to_latex(
            table_5_2,
            f"{config['output']['tables_dir']}/table_5_2_cointegration.tex",
            "Johansen Cointegration Test Results",
            "tab:cointegration"
        )

    logger.info("✓ Unit root and cointegration tests completed")

    # =========================================================================
    # STEP 6: VECM Analysis
    # =========================================================================
    logger.info("\n" + "=" * 80)
    logger.info("STEP 6: VECM ANALYSIS")
    logger.info("=" * 80)

    if len(price_vars) >= 2:
        vecm = VECMAnalysis(master_df, price_vars)
        vecm_results = vecm.estimate(k_ar_diff=1, coint_rank=1)

        # Table 5.3: VECM parameters
        tables_5_3 = generate_table_5_3(vecm_results, price_vars)

        for table_name, table_df in tables_5_3.items():
            save_table_to_latex(
                table_df,
                f"{config['output']['tables_dir']}/table_5_3_{table_name}.tex",
                f"VECM {table_name.replace('_', ' ').title()}",
                f"tab:vecm_{table_name}"
            )

        # Figure 5.1: Impulse response functions
        irf_dict = vecm.impulse_response_analysis(periods=24)

        if 'cocoa_futures' in price_vars and 'us_chocolate_ppi' in price_vars:
            figure_5_1_impulse_responses(
                irf_dict,
                periods=24,
                shock_var='cocoa_futures',
                response_vars=['cocoa_spot', 'us_chocolate_ppi'],
                save_path=f"{config['output']['figures_dir']}/figure_5_1_impulse_responses.png"
            )

    logger.info("✓ VECM analysis completed")

    # =========================================================================
    # STEP 7: GARCH Volatility Analysis
    # =========================================================================
    logger.info("\n" + "=" * 80)
    logger.info("STEP 7: GARCH VOLATILITY ANALYSIS")
    logger.info("=" * 80)

    if not daily_df.empty and 'Returns' in daily_df.columns:
        returns = daily_df['Returns'].dropna()
        returns.name = 'Cocoa Futures Returns'

        garch = GARCHAnalysis(returns)
        garch_results = garch.estimate_garch(p=1, q=1)

        # Extract conditional volatility
        cond_vol = garch.get_conditional_volatility()

        # Figure 5.2: Conditional volatility
        figure_5_2_conditional_volatility(
            cond_vol.index,
            cond_vol,
            save_path=f"{config['output']['figures_dir']}/figure_5_2_conditional_volatility.png"
        )

        # Volatility vs speculation analysis
        if 'NonComm_Net' in master_df.columns:
            # Resample daily volatility to monthly
            monthly_vol = cond_vol.resample('M').mean()

            vol_spec_results = analyze_volatility_vs_speculation(
                returns,
                master_df['NonComm_Net']
            )

            # Figure 5.3: Volatility vs speculation
            figure_5_3_volatility_speculation(
                monthly_vol,
                master_df['NonComm_Net'],
                save_path=f"{config['output']['figures_dir']}/figure_5_3_vol_speculation.png"
            )

    logger.info("✓ GARCH volatility analysis completed")

    # =========================================================================
    # STEP 8: Price Transmission Analysis
    # =========================================================================
    logger.info("\n" + "=" * 80)
    logger.info("STEP 8: PRICE TRANSMISSION ANALYSIS")
    logger.info("=" * 80)

    if 'cocoa_spot' in master_df.columns and 'us_chocolate_ppi' in master_df.columns:
        # Full sample analysis
        transmission = PriceTransmissionAnalysis(
            master_df,
            'cocoa_spot',
            'us_chocolate_ppi'
        )

        long_run = transmission.estimate_long_run_elasticity()
        short_run = transmission.estimate_short_run_dynamics(lags=6)
        asymmetry = transmission.test_asymmetric_transmission()

        # Table 5.4: Pass-through elasticities
        table_5_4 = generate_table_5_4(long_run, short_run, asymmetry)
        save_table_to_latex(
            table_5_4,
            f"{config['output']['tables_dir']}/table_5_4_passthrough.tex",
            "Price Pass-Through Elasticities",
            "tab:passthrough"
        )

        # Subsample analysis
        subsample_results = subsample_analysis(
            master_df,
            'cocoa_spot',
            'us_chocolate_ppi',
            config['analysis']['financialization_break']
        )

        logger.info(f"Pre-financialization LR elasticity: "
                   f"{subsample_results['pre']['long_run']['elasticity']:.4f}")
        logger.info(f"Post-financialization LR elasticity: "
                   f"{subsample_results['post']['long_run']['elasticity']:.4f}")

    logger.info("✓ Price transmission analysis completed")

    # =========================================================================
    # STEP 9: Additional Visualizations
    # =========================================================================
    logger.info("\n" + "=" * 80)
    logger.info("STEP 9: ADDITIONAL VISUALIZATIONS")
    logger.info("=" * 80)

    # Plot basis (spot-futures spread)
    if 'cocoa_spot' in master_df.columns and 'cocoa_futures' in master_df.columns:
        plot_price_spread(
            master_df['cocoa_spot'],
            master_df['cocoa_futures'],
            save_path=f"{config['output']['figures_dir']}/price_spread.png"
        )

    # ACF/PACF for returns
    if not daily_df.empty and 'Returns' in daily_df.columns:
        plot_acf_pacf(
            daily_df['Returns'].dropna(),
            lags=30,
            save_path=f"{config['output']['figures_dir']}/acf_pacf_returns.png"
        )

    logger.info("✓ Additional visualizations completed")

    # =========================================================================
    # FINAL SUMMARY
    # =========================================================================
    logger.info("\n" + "=" * 80)
    logger.info("ANALYSIS PIPELINE COMPLETED SUCCESSFULLY")
    logger.info("=" * 80)
    logger.info(f"\nResults saved to:")
    logger.info(f"  - Figures: {config['output']['figures_dir']}/")
    logger.info(f"  - Tables: {config['output']['tables_dir']}/")
    logger.info(f"  - Processed data: data/processed/")
    logger.info(f"  - Log file: thesis_analysis.log")
    logger.info("\n" + "=" * 80)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.error(f"Pipeline failed with error: {str(e)}", exc_info=True)
        sys.exit(1)
