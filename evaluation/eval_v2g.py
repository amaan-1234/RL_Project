import sys
from pathlib import Path
import pandas as pd
import numpy as np
sys.path.insert(0, str(Path(__file__).parent.parent))
from envs.ev_depot_env import EVDepotEnv
from policies.baselines import make_fifo_policy, make_edf_policy, make_arbitrage_policy
from evaluation.eval_policy import rollouts
from stable_baselines3 import SAC

def compare_v2g_vs_charging_only(n_episodes: int=50):
    print('=' * 70)
    print('V2G vs CHARGING-ONLY COMPARISON')
    print('=' * 70)
    env_v2g = EVDepotEnv(v2g_enabled=True)
    env_charging = EVDepotEnv(v2g_enabled=False)
    results = {}
    print('\n1. Evaluating FIFO (charging-only)...')
    fifo_v2g = make_fifo_policy(env_v2g)
    fifo_results_v2g = rollouts(fifo_v2g, env_v2g, n_episodes=n_episodes)
    results['FIFO (V2G env)'] = fifo_results_v2g
    fifo_charging = make_fifo_policy(env_charging)
    fifo_results_charging = rollouts(fifo_charging, env_charging, n_episodes=n_episodes)
    results['FIFO (charging-only)'] = fifo_results_charging
    print('\n2. Evaluating Arbitrage baseline (V2G)...')
    arb_policy = make_arbitrage_policy(env_v2g, price_threshold=0.2)
    arb_results = rollouts(arb_policy, env_v2g, n_episodes=n_episodes)
    results['Arbitrage (V2G)'] = arb_results
    print('\n3. Evaluating EDF...')
    edf_v2g = make_edf_policy(env_v2g)
    edf_results_v2g = rollouts(edf_v2g, env_v2g, n_episodes=n_episodes)
    results['EDF (V2G env)'] = edf_results_v2g
    sac_model_path = Path('models/sac_ev_depot.zip')
    if sac_model_path.exists():
        print('\n4. Evaluating trained SAC model...')
        print('   Note: Old SAC models were trained for charging-only (action space [0,1])')
        print("   They won't work with V2G-enabled environment (requires [-1,1] actions)")
        print('   You would need to retrain models for V2G mode.')
    comparison_data = []
    for policy_name, episode_data in results.items():
        comparison_data.append({'Policy': policy_name, 'Mean Reward': episode_data['total_reward'].mean(), 'Std Reward': episode_data['total_reward'].std(), 'Mean Peak (kW)': episode_data['peak_kw'].mean(), 'Mean Cost ($)': episode_data['total_cost_usd'].mean(), 'Mean Energy Delivered (kWh)': episode_data['total_delivered_kwh'].mean()})
        if 'total_discharged_kwh' in episode_data.columns:
            comparison_data[-1]['Mean Energy Discharged (kWh)'] = episode_data['total_discharged_kwh'].mean()
        if 'arbitrage_revenue' in episode_data.columns:
            comparison_data[-1]['Mean Arbitrage Revenue ($)'] = episode_data['arbitrage_revenue'].mean()
    comparison_df = pd.DataFrame(comparison_data)
    print('\n' + '=' * 70)
    print('COMPARISON RESULTS')
    print('=' * 70)
    print(comparison_df.to_string(index=False))
    fifo_charging_reward = comparison_df[comparison_df['Policy'] == 'FIFO (charging-only)']['Mean Reward'].values[0]
    if 'FIFO (V2G env)' in comparison_df['Policy'].values:
        fifo_v2g_reward = comparison_df[comparison_df['Policy'] == 'FIFO (V2G env)']['Mean Reward'].values[0]
        improvement = fifo_v2g_reward - fifo_charging_reward
        print(f'\nFIFO V2G vs Charging-only improvement: {improvement:.2f} ({improvement / fifo_charging_reward * 100:.1f}%)')
    if 'Arbitrage (V2G)' in comparison_df['Policy'].values:
        arb_reward = comparison_df[comparison_df['Policy'] == 'Arbitrage (V2G)']['Mean Reward'].values[0]
        improvement = arb_reward - fifo_charging_reward
        print(f'Arbitrage vs Charging-only improvement: {improvement:.2f} ({improvement / fifo_charging_reward * 100:.1f}%)')
    return (comparison_df, results)

def analyze_arbitrage_patterns(n_episodes: int=20):
    print('\n' + '=' * 70)
    print('ARBITRAGE PATTERN ANALYSIS')
    print('=' * 70)
    env = EVDepotEnv(v2g_enabled=True)
    policy = make_arbitrage_policy(env, price_threshold=0.2)
    arbitrage_events = []
    for episode in range(n_episodes):
        obs, _ = env.reset()
        done = False
        step = 0
        while not done:
            action, _ = policy.predict(obs)
            obs, reward, done, truncated, info = env.step(action)
            if truncated:
                done = True
            if info.get('discharged_kwh', 0) > 0:
                arbitrage_events.append({'episode': episode, 'step': step, 'price': info['price'], 'discharged_kwh': info['discharged_kwh'], 'arbitrage_revenue': info.get('arbitrage_revenue', 0), 'site_load_kw': info['site_kw']})
            step += 1
    if arbitrage_events:
        arb_df = pd.DataFrame(arbitrage_events)
        print(f'\nTotal arbitrage events: {len(arb_df)}')
        print(f"Average discharge per event: {arb_df['discharged_kwh'].mean():.2f} kWh")
        print(f"Average arbitrage revenue: ${arb_df['arbitrage_revenue'].mean():.4f}")
        print(f"Average price during discharge: ${arb_df['price'].mean():.4f}/kWh")
        print(f"Price range: ${arb_df['price'].min():.4f} - ${arb_df['price'].max():.4f}/kWh")
        return arb_df
    else:
        print('\nNo arbitrage events detected in this evaluation.')
        return pd.DataFrame()
if __name__ == '__main__':
    print('\nRunning V2G evaluation...')
    comparison_df, detailed_results = compare_v2g_vs_charging_only(n_episodes=50)
    output_file = 'v2g_comparison_results.csv'
    comparison_df.to_csv(output_file, index=False)
    print(f'\n[OK] Results saved to {output_file}')
    arb_df = analyze_arbitrage_patterns(n_episodes=20)
    if not arb_df.empty:
        arb_file = 'v2g_arbitrage_analysis.csv'
        arb_df.to_csv(arb_file, index=False)
        print(f'[OK] Arbitrage analysis saved to {arb_file}')