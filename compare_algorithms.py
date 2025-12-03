import sys
from pathlib import Path
import pandas as pd
import numpy as np
from stable_baselines3 import SAC, PPO, TD3
from stable_baselines3.common.monitor import Monitor
sys.path.insert(0, str(Path(__file__).parent))
from envs.ev_depot_env import EVDepotEnv
from policies.baselines import make_fifo_policy, make_edf_policy
from evaluation.eval_policy import rollouts

def load_all_models():
    models = {}
    model_path = Path('models')
    if (model_path / 'sac_ev_depot.zip').exists():
        env = EVDepotEnv()
        models['SAC'] = SAC.load(str(model_path / 'sac_ev_depot.zip'), env=env)
        print('[OK] Loaded SAC model')
    if (model_path / 'ppo_ev_depot.zip').exists():
        if 'env' not in locals():
            env = EVDepotEnv()
        models['PPO'] = PPO.load(str(model_path / 'ppo_ev_depot.zip'), env=env)
        print('[OK] Loaded PPO model')
    if (model_path / 'td3_ev_depot.zip').exists():
        models['TD3'] = TD3.load(str(model_path / 'td3_ev_depot.zip'), env=env)
        print('[OK] Loaded TD3 model')
    return (models, env)

def compare_all(n_episodes=50):
    print('=' * 70)
    print('ALGORITHM COMPARISON: SAC vs PPO vs TD3')
    print('=' * 70)
    models, env = load_all_models()
    if not models:
        print('\n[ERROR] No trained models found!')
        print('Train models first:')
        print('  python training/train_sac.py')
        print('  python training/train_ppo.py')
        return None
    all_policies = {}
    for name, model in models.items():
        all_policies[name] = model
    all_policies['FIFO'] = make_fifo_policy(env)
    all_policies['EDF'] = make_edf_policy(env)
    print(f'\nEvaluating {len(all_policies)} policies on {n_episodes} episodes...')
    print('-' * 70)
    results = {}
    for policy_name, policy in all_policies.items():
        print(f'\nEvaluating {policy_name}...')
        episode_results = rollouts(policy, env, n_episodes=n_episodes, deterministic=True)
        results[policy_name] = episode_results
        summary = {'Peak (kW)': f"{episode_results['peak_kw'].mean():.2f} ± {episode_results['peak_kw'].std():.2f}", 'Cost ($)': f"{episode_results['total_cost_usd'].mean():.2f} ± {episode_results['total_cost_usd'].std():.2f}", 'Energy (kWh)': f"{episode_results['total_delivered_kwh'].mean():.2f} ± {episode_results['total_delivered_kwh'].std():.2f}", 'Unmet (kWh)': f"{episode_results['unmet_kwh'].mean():.3f} ± {episode_results['unmet_kwh'].std():.3f}"}
        print(f'  {policy_name}:')
        for metric, value in summary.items():
            print(f'    {metric}: {value}')
    print('\n' + '=' * 70)
    print('STATISTICAL COMPARISON')
    print('=' * 70)
    if 'SAC' in results and 'PPO' in results:
        sac_results = results['SAC']
        ppo_results = results['PPO']
        print('\nSAC vs PPO:')
        print('-' * 70)
        from scipy import stats
        t_stat, p_value = stats.ttest_rel(sac_results['peak_kw'], ppo_results['peak_kw'])
        sac_wins = (sac_results['peak_kw'] < ppo_results['peak_kw']).sum()
        print(f'  Peak reduction: SAC achieves lower peak in {sac_wins}/{n_episodes} episodes')
        print(f"  Mean difference: {ppo_results['peak_kw'].mean() - sac_results['peak_kw'].mean():.2f} kW")
        print(f"  P-value: {p_value:.4f} {('(statistically significant)' if p_value < 0.05 else '(not significant)')}")
        t_stat_cost, p_value_cost = stats.ttest_rel(sac_results['total_cost_usd'], ppo_results['total_cost_usd'])
        print(f"\n  Cost savings: ${ppo_results['total_cost_usd'].mean() - sac_results['total_cost_usd'].mean():.2f} per episode")
        print(f"  P-value: {p_value_cost:.4f} {('(statistically significant)' if p_value_cost < 0.05 else '(not significant)')}")
    combined_df = pd.concat([results[name].assign(policy=name) for name in results.keys()], ignore_index=True)
    output_file = 'algorithm_comparison_results.csv'
    combined_df.to_csv(output_file, index=False)
    print(f'\n[OK] Results saved to {output_file}')
    summary_data = []
    for name in sorted(results.keys()):
        df = results[name]
        summary_data.append({'Policy': name, 'Peak_Mean': df['peak_kw'].mean(), 'Peak_Std': df['peak_kw'].std(), 'Cost_Mean': df['total_cost_usd'].mean(), 'Cost_Std': df['total_cost_usd'].std(), 'Energy_Mean': df['total_delivered_kwh'].mean(), 'Energy_Std': df['total_delivered_kwh'].std(), 'Unmet_Mean': df['unmet_kwh'].mean(), 'Unmet_Std': df['unmet_kwh'].std()})
    summary_df = pd.DataFrame(summary_data)
    print('\n' + '=' * 70)
    print('SUMMARY TABLE')
    print('=' * 70)
    print(summary_df.to_string(index=False))
    summary_file = 'algorithm_comparison_summary.csv'
    summary_df.to_csv(summary_file, index=False)
    print(f'\n[OK] Summary saved to {summary_file}')
    return summary_df
if __name__ == '__main__':
    results = compare_all(n_episodes=50)
    print('\n' + '=' * 70)
    print('COMPARISON COMPLETE')
    print('=' * 70)
    print('\nFiles generated:')
    print('  - algorithm_comparison_results.csv (detailed per-episode)')
    print('  - algorithm_comparison_summary.csv (summary statistics)')
    print('\nTo view training curves:')
    print('  tensorboard --logdir tb')