import sys
from pathlib import Path
import yaml
from stable_baselines3 import TD3
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback
import gymnasium as gym
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
from envs.ev_depot_env import EVDepotEnv

def make_env(config: dict):
    stoch_cfg = config.get('stochastic_arrivals', {})
    env = EVDepotEnv(sessions_path=config['paths']['data_dir'] + '/sessions.parquet', prices_path=config['paths']['data_dir'] + '/prices.parquet', site_limit_kw=config['environment']['site_limit_kw'], step_min=config['environment']['step_min'], k_slots=config['environment']['k_slots'], stochastic_arrivals=stoch_cfg.get('enabled', False), arrival_rates_path=config['paths']['data_dir'] + '/arrival_rates.parquet')
    env = Monitor(env, filename=str(Path(config['paths']['tb_dir']) / 'train_td3'))
    return env

def load_config(config_path: str='config.yaml') -> dict:
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def main():
    print('=' * 70)
    print('TD3 TRAINING - EV DEPOT ENVIRONMENT')
    print('=' * 70)
    print('\nLoading configuration...')
    config = load_config()
    print('\nCreating environment...')
    env = make_env(config)
    print('\nInitializing TD3 agent...')
    print('Hyperparameters:')
    print(f'  - Learning rate: 1e-3')
    print(f'  - Buffer size: 1,000,000')
    print(f'  - Batch size: 256')
    print(f'  - Gamma: 0.99')
    print(f'  - Tau: 0.005')
    print(f'  - Policy delay: 2')
    model = TD3('MlpPolicy', env, learning_rate=0.001, buffer_size=1000000, batch_size=256, gamma=0.99, tau=0.005, policy_delay=2, target_policy_noise=0.2, target_noise_clip=0.5, train_freq=(2048, 'step'), verbose=1, tensorboard_log=config['paths']['tb_dir'], device='cuda')
    checkpoint_dir = Path(config['paths']['models_dir']) / 'checkpoints'
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_callback = CheckpointCallback(save_freq=config['training']['checkpoint_freq'], save_path=str(checkpoint_dir), name_prefix='td3_ev_depot')
    total_timesteps = config['training']['total_timesteps']
    print(f"\n{'=' * 70}")
    print(f'Training TD3 for {total_timesteps} timesteps...')
    print(f"Checkpoints every {config['training']['checkpoint_freq']} steps")
    print(f'GPU acceleration: ENABLED')
    print(f"{'=' * 70}\n")
    model.learn(total_timesteps=total_timesteps, callback=checkpoint_callback, progress_bar=True)
    model_path = Path(config['paths']['models_dir']) / 'td3_ev_depot.zip'
    model.save(str(model_path))
    print(f"\n{'=' * 70}")
    print(f'[OK] Training complete!')
    print(f'[OK] Saved final model to {model_path}')
    print(f"{'=' * 70}")
    env.close()
if __name__ == '__main__':
    main()