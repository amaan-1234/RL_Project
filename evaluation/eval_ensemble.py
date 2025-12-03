import sys
from pathlib import Path
import pandas as pd
import numpy as np
sys.path.insert(0, str(Path(__file__).parent.parent))
from envs.ev_depot_env import EVDepotEnv
from policies.ensemble_policy import load_ensemble, EnsemblePolicy
from stable_baselines3 import SAC
from evaluation.eval_policy import rollouts

def evaluate_ensemble_vs_individuals(n_episodes: int=50):
    print('=' * 70)
    print('ENSEMBLE EVALUATION')
    print('=' * 70)
    print('\n1. Loading ensemble...')
    try:
        ensemble = load_ensemble()
    except FileNotFoundError as e:
        print(f'\n[ERROR] {e}')
        print('Train ensemble first: python training/train_ensemble.py')
        return None
    print('\n2. Loading individual models...')
    individual_models = {}
    ensemble_dir = Path('models/ensemble')
    for model_file in sorted(ensemble_dir.glob('sac_seed_*.zip')):
        seed = model_file.stem.replace('sac_seed_', '')
        model_path = str(model_file)
        print(f'  Loading seed {seed}...')
        individual_models[f'SAC_seed_{seed}'] = SAC.load(model_path, device='cuda')
    env = EVDepotEnv()
    print(f'\n3. Evaluating on {n_episodes} episodes...')
    results = {}
    print('\n  Evaluating ensemble...')
    ensemble_results = rollouts(ensemble, env, n_episodes=n_episodes, deterministic=False)
    results['Ensemble'] = ensemble_results
    for name, model in individual_models.items():
        print(f'  Evaluating {name}...')
        individual_results = rollouts(model, env, n_episodes=n_episodes, deterministic=False)
        results[name] = individual_results
    comparison_data = []
    for policy_name, episode_data in results.items():
        comparison_data.append({'Policy': policy_name, 'Mean Reward': episode_data['total_reward'].mean(), 'Std Reward': episode_data['total_reward'].std(), 'Mean Peak (kW)': episode_data['peak_kw'].mean(), 'Std Peak (kW)': episode_data['peak_kw'].std(), 'Mean Cost ($)': episode_data['total_cost_usd'].mean(), 'Std Cost ($)': episode_data['total_cost_usd'].std(), 'Mean Energy (kWh)': episode_data['total_delivered_kwh'].mean(), 'Std Energy (kWh)': episode_data['total_delivered_kwh'].std()})
    comparison_df = pd.DataFrame(comparison_data)
    print('\n' + '=' * 70)
    print('STATISTICAL COMPARISON')
    print('=' * 70)
    ensemble_mean = comparison_df[comparison_df['Policy'] == 'Ensemble']['Mean Reward'].values[0]
    individual_means = comparison_df[comparison_df['Policy'] != 'Ensemble']['Mean Reward'].mean()
    individual_max = comparison_df[comparison_df['Policy'] != 'Ensemble']['Mean Reward'].max()
    print(f'\nEnsemble mean reward: {ensemble_mean:.2f}')
    print(f'Individual models mean: {individual_means:.2f}')
    print(f'Individual models max: {individual_max:.2f}')
    print(f'\nImprovement over mean individual: {ensemble_mean - individual_means:.2f}')
    print(f'Improvement over max individual: {ensemble_mean - individual_max:.2f}')
    ensemble_std = comparison_df[comparison_df['Policy'] == 'Ensemble']['Std Reward'].values[0]
    individual_std_mean = comparison_df[comparison_df['Policy'] != 'Ensemble']['Std Reward'].mean()
    print(f'\nRobustness:')
    print(f'  Ensemble std: {ensemble_std:.2f}')
    print(f'  Individual models avg std: {individual_std_mean:.2f}')
    return (comparison_df, results)

def analyze_ensemble_uncertainty(n_episodes: int=10):
    print('\n' + '=' * 70)
    print('UNCERTAINTY ANALYSIS')
    print('=' * 70)
    ensemble = load_ensemble()
    env = EVDepotEnv()
    uncertainty_data = []
    for episode in range(n_episodes):
        obs, _ = env.reset()
        done = False
        while not done:
            result = ensemble.predict_with_uncertainty(obs)
            uncertainty_data.append({'episode': episode, 'mean_action': result['mean_action'][0], 'std_dev': result['std_dev'][0], 'uncertainty_norm': np.linalg.norm(result['std_dev'])})
            action, _ = ensemble.predict(obs)
            obs, reward, done, truncated, info = env.step(action)
            if truncated:
                done = True
    uncertainty_df = pd.DataFrame(uncertainty_data)
    print(f'\nAnalyzed {len(uncertainty_df)} timesteps')
    print(f'\nUncertainty statistics:')
    print(f"  Mean std dev: {uncertainty_df['std_dev'].mean():.3f}")
    print(f"  Max std dev: {uncertainty_df['std_dev'].max():.3f}")
    print(f"  Min std dev: {uncertainty_df['std_dev'].min():.3f}")
    return uncertainty_df
if __name__ == '__main__':
    comparison_df, detailed_results = evaluate_ensemble_vs_individuals(n_episodes=50)
    if comparison_df is not None:
        output_file = 'ensemble_comparison_results.csv'
        comparison_df.to_csv(output_file, index=False)
        print(f'\n[OK] Results saved to {output_file}')
        uncertainty_df = analyze_ensemble_uncertainty(n_episodes=10)
        uncertainty_file = 'ensemble_uncertainty_analysis.csv'
        uncertainty_df.to_csv(uncertainty_file, index=False)
        print(f'[OK] Uncertainty analysis saved to {uncertainty_file}')