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
