import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
sys.path.insert(0, str(Path(__file__).parent.parent))
from envs.ev_depot_env import EVDepotEnv
from policies.ensemble_policy import load_ensemble

def analyze_uncertainty_patterns(n_episodes: int=100):
    print('=' * 70)
    print('COMPREHENSIVE UNCERTAINTY ANALYSIS')
    print('=' * 70)
    ensemble = load_ensemble()
    env = EVDepotEnv()
    analysis_data = []
    high_uncertainty_count = 0
    low_uncertainty_count = 0
    for episode in range(n_episodes):
        obs, info = env.reset()
        done = False
        step = 0
        while not done:
            result = ensemble.predict_with_uncertainty(obs)
            time_feature = obs[0] if len(obs) > 0 else 0
            price_feature = obs[1] if len(obs) > 1 else 0
            uncertainty = np.mean(result['std_dev'])
            if uncertainty > 0.5:
                high_uncertainty_count += 1
            else:
                low_uncertainty_count += 1
            analysis_data.append({'episode': episode, 'step': step, 'time_feature': time_feature, 'price_feature': price_feature, 'uncertainty': uncertainty, 'max_uncertainty': np.max(result['std_dev']), 'mean_action': result['mean_action'][0], 'action_spread': np.std(result['raw_actions'][:, 0])})
            action, _ = ensemble.predict(obs)
            obs, reward, done, truncated, info = env.step(action)
            if truncated:
                done = True
            step += 1
    analysis_df = pd.DataFrame(analysis_data)
    print(f'\nAnalyzed {len(analysis_df)} timesteps across {n_episodes} episodes')
    print(f'\nUncertainty patterns:')
    print(f'  High uncertainty timesteps: {high_uncertainty_count} ({high_uncertainty_count / len(analysis_df) * 100:.1f}%)')
    print(f'  Low uncertainty timesteps: {low_uncertainty_count} ({low_uncertainty_count / len(analysis_df) * 100:.1f}%)')
    print(f'\nFeature correlations with uncertainty:')
    if 'time_feature' in analysis_df.columns:
        time_corr = analysis_df['time_feature'].corr(analysis_df['uncertainty'])
        print(f'  Time feature: {time_corr:.3f}')
    if 'price_feature' in analysis_df.columns:
        price_corr = analysis_df['price_feature'].corr(analysis_df['uncertainty'])
        print(f'  Price feature: {price_corr:.3f}')
    high_uncertainty_df = analysis_df[analysis_df['uncertainty'] > 0.5]
    if len(high_uncertainty_df) > 0:
        print(f'\nHigh uncertainty scenarios:')
        print(f"  Mean uncertainty: {high_uncertainty_df['uncertainty'].mean():.3f}")
        print(f"  Mean time feature: {high_uncertainty_df['time_feature'].mean():.3f}")
        print(f"  Mean price feature: {high_uncertainty_df['price_feature'].mean():.3f}")
    return analysis_df

def plot_uncertainty_analysis(df: pd.DataFrame, output_dir: str='analysis_output'):
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    sns.set_style('whitegrid')
    plt.rcParams['figure.figsize'] = (12, 6)
    plt.figure()
    plt.hist(df['uncertainty'], bins=50, edgecolor='black')
    plt.xlabel('Uncertainty (std dev)')
    plt.ylabel('Frequency')
    plt.title('Distribution of Ensemble Uncertainty')
    plt.savefig(output_dir / 'uncertainty_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    if 'step' in df.columns:
        plt.figure()
        df_sample = df[df['episode'] < 5]
        for ep in df_sample['episode'].unique():
            ep_data = df_sample[df_sample['episode'] == ep]
            plt.plot(ep_data['step'], ep_data['uncertainty'], label=f'Episode {ep}')
        plt.xlabel('Step')
        plt.ylabel('Uncertainty')
        plt.title('Uncertainty Over Time (First 5 Episodes)')
        plt.legend()
        plt.savefig(output_dir / 'uncertainty_over_time.png', dpi=150, bbox_inches='tight')
        plt.close()
    if 'time_feature' in df.columns and 'price_feature' in df.columns:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        ax1.scatter(df['time_feature'], df['uncertainty'], alpha=0.5, s=10)
        ax1.set_xlabel('Time Feature')
        ax1.set_ylabel('Uncertainty')
        ax1.set_title('Time Feature vs Uncertainty')
        ax2.scatter(df['price_feature'], df['uncertainty'], alpha=0.5, s=10)
        ax2.set_xlabel('Price Feature')
        ax2.set_ylabel('Uncertainty')
        ax2.set_title('Price Feature vs Uncertainty')
        plt.tight_layout()
        plt.savefig(output_dir / 'feature_uncertainty.png', dpi=150, bbox_inches='tight')
        plt.close()
    print(f'\n[OK] Plots saved to {output_dir}/')
if __name__ == '__main__':
    analysis_df = analyze_uncertainty_patterns(n_episodes=100)
    output_file = 'uncertainty_analysis.csv'
    analysis_df.to_csv(output_file, index=False)
    print(f'\n[OK] Analysis saved to {output_file}')
    try:
        plot_uncertainty_analysis(analysis_df)
    except Exception as e:
        print(f'[WARNING] Could not generate plots: {e}')
        print('Install matplotlib and seaborn: pip install matplotlib seaborn')