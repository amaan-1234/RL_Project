from envs.ev_depot_env import EVDepotEnv
from stable_baselines3 import SAC
from policies.baselines import make_fifo_policy, make_edf_policy
from evaluation.eval_policy import compare_policies, rollouts, compute_summary_stats
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

def compare_all_policies(n_episodes=20):
    print('=' * 70)
    print('COMPREHENSIVE POLICY COMPARISON')
    print('=' * 70)
    print('\nCreating environment...')
    env = EVDepotEnv()
    print('Loading policies...')
    try:
        sac_model = SAC.load('models/sac_ev_depot.zip', env=env)
        print('  [OK] SAC model loaded')
    except Exception as e:
        print(f'  [ERROR] Failed to load SAC model: {e}')
        print('  Run training first: python training/train_sac.py')
        return None
    fifo_policy = make_fifo_policy(env)
    print('  [OK] FIFO baseline loaded')
    edf_policy = make_edf_policy(env)
    print('  [OK] EDF baseline loaded')
    policies = {'SAC': sac_model, 'FIFO': fifo_policy, 'EDF': edf_policy}
    print(f"\n{'=' * 70}")
    print(f'Evaluating {n_episodes} episodes per policy...')
    print(f"{'=' * 70}\n")
    summary_df = compare_policies(policies, env, n_episodes=n_episodes)
    print('\n' + '=' * 70)
    print('RESULTS SUMMARY')
    print('=' * 70)
    print('\nPolicy Comparison (Mean ± Std):')
    print('-' * 70)
    display_cols = ['policy']
    for col in summary_df.columns:
        if col.endswith('_str'):
            display_cols.append(col)
    display_df = summary_df[display_cols].copy()
    display_df.columns = [col.replace('_str', '').replace('_', ' ').title() for col in display_df.columns]
    print(display_df.to_string(index=False))
    print('\n' + '-' * 70)
    print('SAC vs FIFO Improvements:')
    print('-' * 70)
    for col in summary_df.columns:
        if col.endswith('_mean'):
            metric_name = col.replace('_mean', '').replace('_', ' ').title()
            if 'SAC' in summary_df['policy'].values and 'FIFO' in summary_df['policy'].values:
                sac_val = summary_df.loc[summary_df['policy'] == 'SAC', col].values[0]
                fifo_val = summary_df.loc[summary_df['policy'] == 'FIFO', col].values[0]
                if fifo_val != 0:
                    improvement = (fifo_val - sac_val) / abs(fifo_val) * 100
                    print(f'  {metric_name}: {improvement:+.1f}%')
    summary_df.to_csv('policy_comparison_results.csv', index=False)
    print(f'\n[OK] Results saved to policy_comparison_results.csv')
    return summary_df

def generate_detailed_report():
    print('\n' + '=' * 70)
    print('GENERATING DETAILED EPISODE REPORT')
    print('=' * 70)
    env = EVDepotEnv()
    try:
        model = SAC.load('models/sac_ev_depot.zip', env=env)
        policies = {'SAC': model, 'FIFO': make_fifo_policy(env), 'EDF': make_edf_policy(env)}
        all_results = []
        for policy_name, policy in policies.items():
            print(f'\nEvaluating {policy_name}...')
            results = rollouts(policy, env, n_episodes=10, deterministic=True)
            results['policy'] = policy_name
            all_results.append(results)
        combined_df = pd.concat(all_results, ignore_index=True)
        combined_df.to_csv('detailed_episode_results.csv', index=False)
        print(f'\n[OK] Detailed results saved to detailed_episode_results.csv')
        print('\nDetailed Statistics by Policy:')
        print('-' * 70)
        for policy in combined_df['policy'].unique():
            policy_data = combined_df[combined_df['policy'] == policy]
            print(f'\n{policy}:')
            print(f"  Peak kW:      {policy_data['peak_kw'].mean():.2f} ± {policy_data['peak_kw'].std():.2f}")
            print(f"  Total Cost:   ${policy_data['total_cost_usd'].mean():.2f} ± ${policy_data['total_cost_usd'].std():.2f}")
            print(f"  Unmet Energy: {policy_data['unmet_kwh'].mean():.2f} ± {policy_data['unmet_kwh'].std():.2f} kWh")
        return combined_df
    except Exception as e:
        print(f'Error: {e}')
        return None
if __name__ == '__main__':
    summary = compare_all_policies(n_episodes=20)
    detailed = generate_detailed_report()
    print('\n' + '=' * 70)
    print('EVALUATION COMPLETE')
    print('=' * 70)
    print('\nGenerated files:')
    print('  - policy_comparison_results.csv (summary statistics)')
    print('  - detailed_episode_results.csv (per-episode metrics)')
    print('\nTo visualize results, open the Streamlit dashboard:')
    print('  python -m streamlit run app.py')
    print('  Then go to: http://localhost:8501')