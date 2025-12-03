from __future__ import annotations
import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple
import numpy as np
from envs.ev_depot_env import EVDepotEnv
from policies.baselines import make_fifo_policy, make_edf_policy
from stable_baselines3 import SAC, TD3, PPO

def _load_model_any(model_path: str, env: EVDepotEnv):
    for algo in (SAC, TD3, PPO):
        try:
            return algo.load(model_path, env=env)
        except Exception:
            continue
    raise ValueError(f'Unsupported model file or cannot load: {model_path}')

def _make_policy(name_or_path: str, env: EVDepotEnv):
    name = str(name_or_path).lower()
    if name == 'fifo':
        return make_fifo_policy(env)
    if name == 'edf':
        return make_edf_policy(env)
    return _load_model_any(str(name_or_path), env)

@dataclass
class CostStats:
    mean_daily_cost_usd: float
    std_daily_cost_usd: float
    mean_peak_kw: float

def _rollouts_cost(policy, env: EVDepotEnv, n_episodes: int=20) -> CostStats:
    daily_costs = []
    peaks = []
    for _ in range(n_episodes):
        obs, _ = env.reset()
        done = False
        while not done:
            if hasattr(policy, 'predict'):
                action, _ = policy.predict(obs, deterministic=True)
            else:
                action = policy.predict(obs)
            obs, reward, done, _, info = env.step(action)
        daily_costs.append(float(env.episode_stats.get('net_energy_cost', 0.0)))
        peaks.append(float(env.peak_kw))
    return CostStats(mean_daily_cost_usd=float(np.mean(daily_costs)), std_daily_cost_usd=float(np.std(daily_costs)), mean_peak_kw=float(np.mean(peaks)))

def compute_roi(baseline_cost_per_day: float, target_cost_per_day: float, capex_usd: float, annual_maintenance_usd: float=0.0, operating_days_per_year: int=365) -> Dict[str, float]:
    annual_baseline = baseline_cost_per_day * operating_days_per_year
    annual_target = target_cost_per_day * operating_days_per_year + annual_maintenance_usd
    annual_savings = max(0.0, annual_baseline - annual_target)
    if capex_usd <= 0:
        roi = float('inf') if annual_target < annual_baseline else 0.0
        payback_years = 0.0 if annual_savings > 0 else float('inf')
    else:
        roi = (annual_savings - capex_usd) / capex_usd
        payback_years = capex_usd / annual_savings if annual_savings > 0 else float('inf')
    return {'baseline_daily_cost_usd': baseline_cost_per_day, 'target_daily_cost_usd': target_cost_per_day, 'annual_baseline_cost_usd': annual_baseline, 'annual_target_cost_usd': annual_target, 'annual_savings_usd': annual_savings, 'roi': roi, 'payback_years': payback_years}

def main():
    parser = argparse.ArgumentParser(description='1-year ROI calculation for EV depot policies')
    parser.add_argument('--baseline', type=str, default='FIFO', help='Baseline: FIFO|EDF|path/to/model.zip')
    parser.add_argument('--target', type=str, required=True, help='Target policy: model path or FIFO/EDF')
    parser.add_argument('--episodes', type=int, default=20, help='Evaluation episodes (days)')
    parser.add_argument('--capex', type=float, required=True, help='Capital expenditure (USD)')
    parser.add_argument('--annual_maintenance', type=float, default=0.0, help='Annual maintenance cost (USD)')
    parser.add_argument('--stochastic', type=str, default='false', help='Use stochastic arrivals: true|false')
    parser.add_argument('--arrival_rates_path', type=str, default='data/processed/arrival_rates.parquet')
    args = parser.parse_args()
    stochastic = str(args.stochastic).lower() in {'1', 'true', 'yes', 'y'}
    env = EVDepotEnv(stochastic_arrivals=stochastic, arrival_rates_path=args.arrival_rates_path)
    baseline_policy = _make_policy(args.baseline, env)
    target_policy = _make_policy(args.target, env)
    print('Evaluating baseline policy...')
    base_stats = _rollouts_cost(baseline_policy, env, n_episodes=args.episodes)
    print(f'Baseline daily cost: ${base_stats.mean_daily_cost_usd:.2f} ± ${base_stats.std_daily_cost_usd:.2f}')
    print('Evaluating target policy...')
    tgt_stats = _rollouts_cost(target_policy, env, n_episodes=args.episodes)
    print(f'Target daily cost:   ${tgt_stats.mean_daily_cost_usd:.2f} ± ${tgt_stats.std_daily_cost_usd:.2f}')
    res = compute_roi(baseline_cost_per_day=base_stats.mean_daily_cost_usd, target_cost_per_day=tgt_stats.mean_daily_cost_usd, capex_usd=args.capex, annual_maintenance_usd=args.annual_maintenance)
    print('\n=== 1-Year ROI ===')
    print(f"Annual baseline cost: ${res['annual_baseline_cost_usd']:.2f}")
    print(f"Annual target cost:   ${res['annual_target_cost_usd']:.2f}")
    print(f"Annual savings:       ${res['annual_savings_usd']:.2f}")
    print(f"ROI:                  {res['roi'] * 100:.1f}%")
    print(f"Payback period:       {res['payback_years']:.2f} years")
if __name__ == '__main__':
    main()