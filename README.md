# EV Fleet RL Charging Optimization System

Reinforcement learning system for optimizing EV depot charging using real-world data from Kaggle datasets. Implements SAC agent with baseline policies (FIFO, EDF) and interactive Streamlit dashboard.

## Quick Start

### 1. Install Dependencies

**Important**: Install all required packages before running the system.

```bash
pip install -r requirements.txt
```

Or install packages individually if preferred:
```bash
pip install gymnasium numpy pandas polars pyarrow scipy matplotlib seaborn plotly stable-baselines3 torch optuna pyyaml tqdm cvxpy networkx kaggle streamlit tensorboard pytest
```

### 2. Download Data

```powershell
powershell -ExecutionPolicy Bypass -File scripts/download_data.ps1
```

Or manually download datasets from Kaggle and place them in the respective folders.

### 3. Process Data

```bash
python features/build_sessions.py
python features/price_signal.py
```

### 4. Train SAC Agent (Optional)

```bash
python training/train_sac.py
```

Expected training time: ~30-60 minutes on CPU, ~10-15 minutes on GPU.

### 5. Launch Streamlit Dashboard

```bash
streamlit run app.py
```

Open in browser: http://localhost:8501

## Project Structure

```
ev-fleet-rl/
├── app.py                 # Streamlit dashboard
├── config.yaml            # Configuration file
├── requirements.txt       # Python dependencies
├── envs/                  # RL environment
│   ├── __init__.py
│   ├── sim_config.py     # Simulation constants
│   └── ev_depot_env.py   # Gymnasium environment
├── policies/              # Baseline policies
│   ├── __init__.py
│   └── baselines.py      # FIFO, EDF policies
├── training/              # Training scripts
│   ├── __init__.py
│   └── train_sac.py      # SAC training
├── evaluation/           # Evaluation framework
│   ├── __init__.py
│   ├── eval_policy.py    # Policy evaluation
│   └── visualize.py      # Visualization functions
├── features/             # Data processing
│   ├── __init__.py
│   ├── build_sessions.py # Unify EV datasets
│   └── price_signal.py   # Process price data
├── tests/                # Unit tests
│   ├── __init__.py
│   └── test_env.py       # Environment tests
├── data/                 # Data directory
│   ├── ev_patterns/      # Generic EV dataset
│   ├── nrel_workplace/   # NREL workplace data
│   ├── market/           # CAISO price data
│   └── processed/        # Processed data
├── models/               # Saved models
└── tb/                   # Tensorboard logs
```

## Key Hyperparameters

Edit `config.yaml` to modify:

- `site_limit_kw`: Total depot power capacity (default: 200.0 kW)
- `step_min`: Simulation timestep (default: 15 minutes)
- `k_slots`: Maximum vehicles managed concurrently (default: 12)
- `lambda_peak`: Peak demand penalty weight (default: 5.0)
- `lambda_deadline`: Deadline violation penalty weight (default: 10.0)
- `total_timesteps`: Training timesteps (default: 400000)

## Running Tests

```bash
pytest tests/test_env.py -v
```

## Running Custom Scenarios

### Run a Single Scenario

Test the trained SAC agent on a single day:

```bash
python run_single_scenario.py
```

This will:
- Load the trained SAC model
- Run one random day scenario
- Display real-time power allocation decisions
- Show episode summary (peak load, cost, energy delivered)
- Save timeline to `scenario_output.csv`

### Compare All Policies

Run a comprehensive evaluation of SAC, FIFO, and EDF:

```bash
python compare_all_policies.py
```

This will:
- Evaluate all 3 policies on 20 random days
- Generate comparison statistics
- Calculate percentage improvements
- Save results to:
  - `policy_comparison_results.csv` (summary)
  - `detailed_episode_results.csv` (per-episode metrics)

## Expected Results

After training for 400k timesteps (~4000 episodes), SAC should achieve:

- **15-25% peak demand reduction** vs FIFO baseline
- **10-20% cost reduction** vs FIFO baseline
- **Near-zero deadline violations** with proper tuning

## Datasets

1. **Electric Vehicle Charging Patterns** (`valakhorasani/electric-vehicle-charging-patterns`)
   - Generic EV charging sessions
   - ~1,250 sessions

2. **NREL Workplace Charging Data** (`alameensanusii/nrel-workplace-charging-data`)
   - Workplace charging over 5 years
   - ~14,000 sessions, 400 vehicles

3. **Day-Ahead Electricity Price Forecasting** (`pythonafroz/day-ahead-electricity-price-forecasting`)
   - CAISO hourly prices (2016-2022)
   - Used for dynamic pricing in reward function

## Vehicle-to-Grid (V2G) Extension

The environment supports bidirectional charging (V2G), allowing vehicles to discharge energy back to the grid for price arbitrage and peak shaving.

### Enabling V2G

V2G is enabled by default. To disable it, set in `config.yaml`:
```yaml
v2g:
  enabled: false
```

Or when creating the environment:
```python
env = EVDepotEnv(v2g_enabled=False)  # Charging-only mode
env = EVDepotEnv(v2g_enabled=True)   # V2G mode (default)
```

### V2G Configuration

In `config.yaml`:
```yaml
v2g:
  enabled: true           # Enable/disable V2G
  efficiency: 0.90        # Round-trip efficiency (90%)
  min_soc_buffer: 0.05   # 5% safety buffer above deadline requirement
```

### V2G Features

- **Bidirectional Power Flow**: Actions in `[-1, 1]` range
  - Positive values: Charge from grid
  - Negative values: Discharge to grid
  - Zero: No power flow

- **Arbitrage Revenue**: Vehicles earn revenue when discharging at grid price
  - Net cost = Charging cost - Discharge revenue
  - Enables buy-low/sell-high strategies

- **Safety Constraints**: Discharge only allowed when:
  - Vehicle has excess energy above minimum required by deadline
  - SOC > (required_energy + buffer) / battery_capacity

- **Efficiency Losses**: 90% round-trip efficiency (10% loss each direction)
  - Applied automatically when charging/discharging

### V2G Observation Space

With V2G enabled, each vehicle slot includes 6 dimensions (vs 4 for charging-only):
- `remaining_kwh`: Energy remaining to charge
- `time_to_deadline_hr`: Hours until departure deadline
- `max_port_kw`: Maximum charging/discharging rate
- `connected`: Vehicle connection status (0 or 1)
- `capacity`: Battery capacity (normalized /100)
- `soc`: State of charge (0-1)

### V2G Baselines

```python
from policies.baselines import make_arbitrage_policy

env = EVDepotEnv(v2g_enabled=True)
policy = make_arbitrage_policy(env, price_threshold=0.20)

# Evaluates V2G policies
action, _ = policy.predict(obs)
```

### Evaluating V2G Policies

```bash
python evaluation/eval_v2g.py
```

This compares:
- Charging-only policies
- V2G-enabled policies
- Arbitrage revenue analysis

### Retraining for V2G

**Important**: Models trained for charging-only mode (`[0, 1]` actions) **cannot** be used with V2G mode (`[-1, 1]` actions). You must retrain:

```bash
# Train new SAC model for V2G
python training/train_sac.py  # Will use V2G if enabled in config.yaml
```

The environment automatically uses the correct action space based on `v2g_enabled` setting.

### Expected Benefits

- **15-30% cost reduction** through price arbitrage
- **Improved peak shaving** by discharging during high-demand periods
- **Grid stabilization** by providing flexibility during price spikes

## Troubleshooting

- **Kaggle API error**: Ensure `.kaggle/kaggle.json` has correct credentials
- **Import errors**: Run from project root directory
- **Memory errors**: Reduce `k_slots` or process data in batches
- **Training stalls**: Check tensorboard logs at `tb/` directory
- **V2G action space error**: Ensure models are trained for the correct mode (V2G vs charging-only)
- **No discharge happening**: Check that vehicles have excess energy above minimum SOC requirements

## License

MIT License. Datasets subject to their respective licenses (Apache 2.0, CC0-1.0).

