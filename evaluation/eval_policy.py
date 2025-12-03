import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from envs.ev_depot_env import EVDepotEnv
from stable_baselines3 import SAC

def rollouts(policy, env: EVDepotEnv, n_episodes: int=10, deterministic: bool=True) -> pd.DataFrame:
    results = []
    for episode in range(n_episodes):
        obs, _ = env.reset()
        done = False
        episode_metrics = {'episode': episode, 'peak_kw': 0.0, 'total_cost_usd': 0.0, 'total_delivered_kwh': 0.0, 'unmet_kwh': 0.0, 'num_vehicles': 0, 'num_steps': 0}
        while not done:
            action, _ = policy.predict(obs, deterministic=deterministic)
            obs, reward, done, _, info = env.step(action)
            episode_metrics['peak_kw'] = max(episode_metrics['peak_kw'], info['site_kw'])
            episode_metrics['total_cost_usd'] += info['price'] * info['delivered_kwh']
            episode_metrics['total_delivered_kwh'] += info['delivered_kwh']
            episode_metrics['num_vehicles'] = max(episode_metrics['num_vehicles'], info['num_vehicles'])
            episode_metrics['num_steps'] += 1
        episode_metrics['unmet_kwh'] = info.get('unmet_kwh', 0.0)
        results.append(episode_metrics)
    return pd.DataFrame(results)

def compute_summary_stats(df: pd.DataFrame) -> Dict:
    summary = {}
    for col in df.columns:
        if col in ['peak_kw', 'total_cost_usd', 'total_delivered_kwh', 'unmet_kwh', 'num_vehicles', 'num_steps']:
            mean_val = df[col].mean()
            std_val = df[col].std()
            summary[f'{col}_mean'] = mean_val
            summary[f'{col}_std'] = std_val
            summary[f'{col}_str'] = f'{mean_val:.2f} ± {std_val:.2f}'
    return summary

def compare_policies(policies_dict: Dict, env: EVDepotEnv, n_episodes: int=50) -> pd.DataFrame:
    all_summaries = []
    for policy_name, policy in policies_dict.items():
        print(f'Evaluating {policy_name}...')
        results = rollouts(policy, env, n_episodes=n_episodes)
        summary = compute_summary_stats(results)
        summary['policy'] = policy_name
        all_summaries.append(summary)
    summary_df = pd.DataFrame(all_summaries)
    key_cols = ['policy'] + [col for col in summary_df.columns if col.endswith('_str')]
    other_cols = [col for col in summary_df.columns if col not in key_cols]
    summary_df = summary_df[key_cols + other_cols]
    return summary_df

def load_trained_model(model_path: str='models/sac_ev_depot.zip', env: EVDepotEnv=None) -> SAC:
    print(f'Loading model from {model_path}...')
    if env is None:
        env = EVDepotEnv()
    model = SAC.load(model_path, env=env)
    return model
if __name__ == '__main__':
    env = EVDepotEnv(stochastic_arrivals=True, arrival_rates_path='data/processed/arrival_rates.parquet')
    from policies.baselines import make_fifo_policy, make_edf_policy
    policies = {'FIFO': make_fifo_policy(env), 'EDF': make_edf_policy(env)}
    model_path = Path('models/sac_ev_depot.zip')
    if model_path.exists():
        policies['SAC'] = load_trained_model(str(model_path), env)
    results = compare_policies(policies, env, n_episodes=20)
    print('\n' + '=' * 80)
    print('EVALUATION RESULTS')
    print('=' * 80)
    print(results.to_string(index=False))