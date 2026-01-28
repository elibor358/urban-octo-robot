# Zero Intelligence Traders Simulation

This project replicates the computer experiments described in:

**Allocative Efficiency of Markets with Zero-Intelligence Traders: Market as a Partial Substitute for Individual Rationality**
Dhananjay K. Gode & Shyam Sunder
*The Journal of Political Economy*, Vol. 101, No. 1 (Feb., 1993), pp. 119-137
[Link to paper](https://www.jstor.org/stable/2138676)

## Abstract Summary

The paper demonstrates that market structure alone can generate high allocative efficiency, even when traders have zero intelligence. By replacing human traders with programs that submit random bids and offers, the researchers showed that:

- **ZI-C traders** (with budget constraints): Cannot sell below their costs or buy above their values
- **ZI traders** (without constraints): Submit completely random bids and offers

Remarkably, ZI-C traders achieve nearly 100% allocative efficiency in double auction markets, suggesting that Adam Smith's "invisible hand" derives more from market structure than individual rationality.

## Features

- Computer-simulated zero intelligence traders (no human traders)
- Support for simulations with and without budget constraints
- Configurable market parameters (price ranges, number of traders, etc.)
- Modular architecture with clear separation of concerns
- Configuration loading from YAML files
- Visualization of results with plots similar to those in the paper
- Calculation of allocative efficiency metrics

## Project Structure

```
urban-octo-robot/
├── main.py                 # Main entry point
├── requirements.txt        # Python dependencies
├── README.md              # This file
├── config/                # Configuration files
│   ├── example_zic.yaml   # ZI-C configuration (with constraints)
│   ├── example_zi.yaml    # ZI configuration (without constraints)
│   └── simple_example.yaml # Simple test configuration
└── src/                   # Source code modules
    ├── __init__.py
    ├── config_loader.py   # Configuration file loading
    ├── trader.py          # Trader classes (ZI and ZI-C)
    ├── market.py          # Double auction market mechanism
    ├── simulation.py      # Simulation runner
    └── plotting.py        # Visualization functions
```

## Installation

1. Clone this repository:
```bash
git clone <repository-url>
cd urban-octo-robot
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Running a Single Simulation

To run a simulation with a specific configuration:

```bash
python main.py config/example_zic.yaml
```

This will:
1. Load the configuration from the YAML file
2. Run the simulation for the specified number of periods
3. Calculate allocative efficiency and other metrics
4. Generate plots and save them to the specified output file

### Comparing ZI vs ZI-C

To compare simulations with and without budget constraints:

```bash
python main.py --compare config/example_zi.yaml config/example_zic.yaml
```

This will run both simulations and generate comparison plots showing the difference in allocative efficiency.

### Quick Test

For a quick test with a simple configuration:

```bash
python main.py config/simple_example.yaml
```

## Configuration

Configuration files are written in YAML format. Here's an example:

```yaml
# Market parameters
min_price: 1
max_price: 200
budget_constraint: true  # true for ZI-C, false for ZI

# Simulation parameters
num_periods: 500
max_rounds_per_period: 100

# Buyer configuration
buyers:
  - value: 190  # Maximum willingness to pay
    count: 1    # Number of buyers with this value
  - value: 180
    count: 1
  # ... more buyers

# Seller configuration
sellers:
  - cost: 20    # Minimum cost to sell
    count: 1    # Number of sellers with this cost
  - cost: 30
    count: 1
  # ... more sellers

# Output configuration
output_file: 'results.png'
show_plots: false
verbose: true
```

### Configuration Parameters

#### Market Parameters
- `min_price`: Minimum allowed price in the market
- `max_price`: Maximum allowed price in the market
- `budget_constraint`: Whether to enforce budget constraints (ZI-C if true, ZI if false)

#### Simulation Parameters
- `num_periods`: Number of trading periods to simulate
- `max_rounds_per_period`: Maximum trading rounds per period

#### Trader Configuration
- `buyers`: List of buyer configurations
  - `value`: Maximum price the buyer is willing to pay
  - `count`: Number of buyers with this value
- `sellers`: List of seller configurations
  - `cost`: Minimum price the seller will accept
  - `count`: Number of sellers with this cost

#### Output Configuration
- `output_file`: Filename for saving plots
- `show_plots`: Whether to display plots interactively
- `verbose`: Whether to print detailed progress information

## Understanding the Results

The simulation generates several plots:

1. **Allocative Efficiency Over Time**: Shows how efficiency varies across trading periods
2. **Distribution of Allocative Efficiency**: Histogram showing the distribution of efficiency values
3. **Number of Trades per Period**: Shows trading activity over time
4. **Distribution of Trade Prices**: Histogram of all transaction prices

### Key Metrics

- **Allocative Efficiency**: Percentage of theoretical maximum surplus achieved
  - Formula: (Actual Surplus / Theoretical Max Surplus) × 100
  - ZI-C traders typically achieve ~95-100% efficiency
  - ZI traders (without constraints) achieve much lower efficiency

- **Surplus**: Total gains from trade (sum of buyer and seller surplus)
  - Buyer surplus: value - price paid
  - Seller surplus: price received - cost

## Implementation Details

### Modules

1. **config_loader.py**: Handles loading and validation of YAML configuration files

2. **trader.py**: Implements trader classes
   - `Trader`: Base class
   - `ZeroIntelligenceTrader`: Implements random bid/offer generation
   - `Buyer` and `Seller`: Convenience classes

3. **market.py**: Implements the double auction mechanism
   - Collects bids and offers each round
   - Matches highest bid with lowest offer
   - Executes trades when bid ≥ offer
   - Calculates allocative efficiency

4. **simulation.py**: Coordinates the simulation
   - Creates traders from configuration
   - Runs multiple trading periods
   - Collects and aggregates results

5. **plotting.py**: Generates visualizations
   - Individual simulation plots
   - Comparison plots for multiple simulations

### Double Auction Mechanism

The market operates as follows:

1. Each round, active traders submit bids (buyers) or offers (sellers)
2. For ZI-C traders, bids/offers respect budget constraints:
   - Buyers: bid ≤ value
   - Sellers: offer ≥ cost
3. For ZI traders, bids/offers are completely random within [min_price, max_price]
4. The highest bid and lowest offer are matched
5. If bid ≥ offer, trade occurs at the average price: (bid + offer) / 2
6. Trading continues until no more valid matches exist

## Customization

You can easily customize the simulation by:

1. **Changing trader values/costs**: Edit the buyer and seller configurations
2. **Adjusting price ranges**: Modify `min_price` and `max_price`
3. **Varying market size**: Add more traders with different values/costs
4. **Changing simulation length**: Adjust `num_periods` and `max_rounds_per_period`
5. **Testing different scenarios**: Create new YAML configuration files

## Expected Results

Based on the Gode & Sunder (1993) findings:

- **ZI-C simulations** should achieve allocative efficiency near 100%
- **ZI simulations** should achieve much lower efficiency (typically 50-80%)
- This demonstrates that market structure (the double auction) can generate efficiency even with "irrational" traders
- The budget constraint is crucial for achieving high efficiency

## References

Gode, D. K., & Sunder, S. (1993). Allocative Efficiency of Markets with Zero-Intelligence Traders: Market as a Partial Substitute for Individual Rationality. *Journal of Political Economy*, 101(1), 119-137.

## License

This is an educational implementation created for academic purposes.

---

# Football Match Prediction System

A modular system for predicting football match outcomes (Home/Draw/Away) using statistical models and machine learning, with calibrated probabilities.

## Overview

This system implements several well-established models from sports analytics research:

- **Poisson/Maher (1982)**: Independent Poisson model for goals
- **Dixon-Coles (1997)**: Correlation adjustment for low scores + time decay
- **Elo-Logit (Hvattum & Arntzen 2010)**: Elo ratings with logistic regression
- **ML Ensemble**: Gradient boosting with calibrated probabilities

## Quick Start

```bash
# Generate sample data (if you don't have real data)
python predict_fixtures.py --generate-sample-data

# Run predictions with default settings
python predict_fixtures.py

# Run with specific model
python predict_fixtures.py --model dixon_coles

# Compare all models
python predict_fixtures.py --model all --evaluate

# Use custom data and fixtures
python predict_fixtures.py --data my_data/ --fixtures my_fixtures.json
```

## Project Structure (Football)

```
urban-octo-robot/
├── predict_fixtures.py          # CLI entry point
├── config/football/
│   └── default.yaml             # Default configuration
├── data/
│   └── fixtures.json            # Default fixtures
├── results/                     # Output directory
│   ├── predictions.csv
│   └── predictions.json
└── src/football/
    ├── __init__.py
    ├── data_loading.py          # Data loading and preprocessing
    ├── features.py              # Feature engineering
    ├── evaluation.py            # Model evaluation
    ├── calibration.py           # Probability calibration
    ├── reporting.py             # Output formatting
    └── models/
        ├── base.py              # Base model class
        ├── poisson_maher.py     # Poisson model
        ├── dixon_coles.py       # Dixon-Coles model
        ├── elo_logit.py         # Elo + logistic regression
        └── ml_ensemble.py       # ML ensemble
```

## Data Format

### Match Data (CSV)

The system accepts CSV files with the following columns:

**Required columns:**
- `date`: Match date (YYYY-MM-DD, DD/MM/YYYY, etc.)
- `home_team` or `HomeTeam`: Home team name
- `away_team` or `AwayTeam`: Away team name
- `home_goals` or `FTHG`: Full-time home goals
- `away_goals` or `FTAG`: Full-time away goals

**Optional columns:**
- `league` or `Div`: League/division name
- `season`: Season identifier
- `B365H`, `B365D`, `B365A`: Bookmaker odds (Bet365)
- `home_xg`, `away_xg`: Expected goals

Example CSV:
```csv
date,home_team,away_team,home_goals,away_goals,league
2024-08-15,Arsenal,Liverpool,2,1,Premier League
2024-08-15,Barcelona,Real Madrid,1,1,La Liga
```

### Fixtures (JSON)

Fixtures for prediction should be in JSON format:

```json
[
  {"home": "Liverpool", "away": "Manchester City"},
  {"home": "Barcelona", "away": "Real Madrid", "date": "2025-01-15"}
]
```

## Command-Line Options

```
Usage: predict_fixtures.py [OPTIONS]

Options:
  --data, -d PATH           Directory with match CSV files
  --fixtures, -f PATH       JSON file with fixtures to predict
  --config, -c PATH         Configuration file (YAML)
  --model, -m MODEL         Model: poisson, dixon_coles, elo_logit, ml_ensemble, all
  --evaluate                Run cross-validation evaluation
  --train                   Train model
  --no-calibrate            Disable probability calibration
  --season-cutoff DATE      Date cutoff for training data (YYYY-MM-DD)
  --export-model PATH       Export trained model
  --load-model PATH         Load pre-trained model
  --output, -o PATH         Output directory
  --plot                    Generate visualization plots
  --generate-sample-data    Generate synthetic sample data
```

## Models

### Poisson/Maher Model

Based on Maher (1982), assumes goals follow independent Poisson distributions:

```
Home goals ~ Poisson(λ_home)
Away goals ~ Poisson(λ_away)

log(λ_home) = μ + home_advantage + attack_home - defense_away
log(λ_away) = μ + attack_away - defense_home
```

### Dixon-Coles Model

Extends Poisson with:
1. **Correlation adjustment (ρ)**: Adjusts probabilities for low-scoring games (0-0, 1-0, 0-1, 1-1)
2. **Time decay**: Recent matches weighted more heavily

### Elo-Logit Model

- Maintains Elo ratings for each team
- Uses Elo difference as feature for multinomial logistic regression
- Goal difference affects rating changes

### ML Ensemble

Combines:
- Gradient boosting classifier
- Logistic regression baseline
- Statistical model predictions as features
- Isotonic calibration for probabilities

## Evaluation

The system uses **time-series cross-validation** to ensure no data leakage:
- Training only on past matches
- Testing on future matches
- Rolling origin approach

Metrics reported:
- **Log Loss**: Cross-entropy loss (lower is better)
- **Brier Score**: Mean squared error of probabilities
- **Accuracy**: Classification accuracy
- **RPS**: Ranked Probability Score
- **Calibration Error**: Expected Calibration Error (ECE)

## Output Example

```
====================================================================================================
 Match Predictions
====================================================================================================
Match                                         | P(H)    P(D)    P(A)    | Pick   | xG H  xG A
----------------------------------------------------------------------------------------------------
Liverpool vs FK Qarabag                       |  78.2%  13.5%   8.3%   | Home***|  2.31  0.87
Barcelona vs Copenhagen                       |  71.4%  17.2%  11.4%   | Home***|  2.15  1.02
...
----------------------------------------------------------------------------------------------------
Total matches: 18
Confidence: * = moderate, ** = high, *** = very high
====================================================================================================
```

## Research References

1. Maher, M.J. (1982). Modelling association football scores. *Statistica Neerlandica*, 36(3), 109-118.

2. Dixon, M.J. & Coles, S.G. (1997). Modelling Association Football Scores and Inefficiencies in the Football Betting Market. *Journal of the Royal Statistical Society: Series C*, 46(2), 265-280.

3. Hvattum, L.M. & Arntzen, H. (2010). Using ELO ratings for match result prediction in association football. *International Journal of Forecasting*, 26(3), 460-470.

4. Rue, H. & Salvesen, O. (2000). Prediction and Retrospective Analysis of Soccer Matches in a League. *Journal of the Royal Statistical Society: Series D*, 49(3), 399-418.

## Limitations and Disclaimer

**IMPORTANT**: These predictions are probabilistic estimates based on historical data and statistical models. They do NOT guarantee outcomes.

Limitations:
- Models cannot account for injuries, transfers, or other recent news
- Team strength estimates require sufficient historical data
- Draws are inherently difficult to predict
- Market odds (if available) often outperform statistical models
- Past performance does not guarantee future results

Use these predictions responsibly and at your own risk. This system is intended for educational and research purposes only.
