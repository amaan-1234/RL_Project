import sys
from pathlib import Path
import yaml
from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
from envs.ev_depot_env import EVDepotEnv

def make_env(config: dict, seed: int):
    env = EVDepotEnv(sessions_path=config['paths']['data_dir'] + '/sessions.parquet', prices_path=config['paths']['data_dir'] + '/prices.parquet', site_limit_kw=config['environment']['site_limit_kw'], step_min=config['environment']['step_min'], k_slots=config['environment']['k_slots'])
    env = Monitor(env, filename=str(Path(config['paths']['tb_dir']) / f'ensemble/seed_{seed}'))
    return env

def load_config(config_path: str='config.yaml') -> dict:
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def train_model(model_idx: int, seed: int):
    print(f"\n{'=' * 70}")
    print(f'Training Model {model_idx + 1}/5 (Seed: {seed})')
    print(f"{'=' * 70}\n")
    config = load_config()
    total_timesteps = config['training']['total_timesteps']
    env = make_env(config, seed)
    print(f'Initializing SAC with:')
    print(f'  - Seed: {seed}')
    print(f'  - Learning rate: 3e-4')
    print(f'  - Buffer size: 1,000,000')
    print(f'  - Batch size: 256')
    print(f'  - Gamma: 0.99')
    print(f'  - Tau: 0.005')
    model = SAC('MlpPolicy', env, learning_rate=0.0003, buffer_size=1000000, batch_size=256, gamma=0.99, tau=0.005, verbose=1, tensorboard_log=str(Path(config['paths']['tb_dir']) / 'ensemble'), device='cuda', seed=seed)
    checkpoint_dir = Path(config['paths']['models_dir']) / 'ensemble'
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_callback = CheckpointCallback(save_freq=80000, save_path=str(checkpoint_dir), name_prefix=f'sac_seed_{seed}')
    print(f'\nTraining for {total_timesteps} timesteps...')
    print(f'GPU acceleration: ENABLED')
    print(f'-' * 70)
    model.learn(total_timesteps=total_timesteps, callback=checkpoint_callback, progress_bar=True)
    model_path = checkpoint_dir / f'sac_seed_{seed}.zip'
    model.save(str(model_path))
    print(f"\n{'=' * 70}")
    print(f'[OK] Model {model_idx + 1}/5 complete!')
    print(f'[OK] Saved to {model_path}')
    print(f"{'=' * 70}\n")
    env.close()
    return model_path

def main():
    print('=' * 70)
    print('ENSEMBLE TRAINING - 5 SAC MODELS')
    print('=' * 70)
    seeds = [42, 123, 456, 789, 1024]
    model_paths = []
    for i, seed in enumerate(seeds):
        model_path = Path('models/ensemble') / f'sac_seed_{seed}.zip'
        if model_path.exists():
            print(f"\n{'=' * 70}")
            print(f'SKIP: Model {i + 1}/5 (Seed: {seed}) already exists!')
            print(f'File: {model_path}')
            print(f"{'=' * 70}\n")
            model_paths.append(model_path)
            continue
        model_path = train_model(i, seed)
        model_paths.append(model_path)
        print('\n' + '=' * 70)
        print(f'MODEL {i + 1}/5 COMPLETED (Seed: {seed}, 400k timesteps)')
        print('=' * 70)
        print(f'Saved to: {model_path}')
        if i < len(seeds) - 1:
            print('\nWaiting for your confirmation to continue...')
            input("Type 'start' and press Enter to begin the next model training: ")
    print('\n' + '=' * 70)
    print('ALL 5 MODELS COMPLETE!')
    print('=' * 70)
    print('\nTrained models:')
    for i, path in enumerate(model_paths, 1):
        print(f'  {i}. {path}')
    print('\nNext steps:')
    print('  1. Create ensemble policy: policies/ensemble_policy.py')
    print('  2. Evaluate ensemble: evaluation/eval_ensemble.py')
    print('  3. Analyze uncertainty: analysis/analyze_uncertainty.py')
if __name__ == '__main__':
    main()