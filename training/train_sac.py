import sys
from pathlib import Path
import yaml
from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
import gymnasium as gym
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
from envs.ev_depot_env import EVDepotEnv

def make_env(config: dict):
    stoch_cfg = config.get('stochastic_arrivals', {})
    env = EVDepotEnv(sessions_path=config['paths']['data_dir'] + '/sessions.parquet', prices_path=config['paths']['data_dir'] + '/prices.parquet', site_limit_kw=config['environment']['site_limit_kw'], step_min=config['environment']['step_min'], k_slots=config['environment']['k_slots'], stochastic_arrivals=stoch_cfg.get('enabled', False), arrival_rates_path=config['paths']['data_dir'] + '/arrival_rates.parquet')
    env = Monitor(env, filename=str(Path(config['paths']['tb_dir']) / 'train'))
    return env

def load_config(config_path: str='config.yaml') -> dict:
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def main():
    print('Loading configuration...')
    config = load_config()
    print('Creating environment...')
    env = make_env(config)
    print('Initializing SAC agent...')
    model = SAC('MlpPolicy', env, verbose=1, learning_rate=config['training']['learning_rate'], batch_size=config['training']['batch_size'], tensorboard_log=config['paths']['tb_dir'])
    checkpoint_dir = Path(config['paths']['models_dir']) / 'checkpoints'
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_callback = CheckpointCallback(save_freq=config['training']['checkpoint_freq'], save_path=str(checkpoint_dir), name_prefix='sac_ev_depot')
    print(f"Training for {config['training']['total_timesteps']} timesteps...")
    model.learn(total_timesteps=config['training']['total_timesteps'], callback=checkpoint_callback, progress_bar=True)
    model_path = Path(config['paths']['models_dir']) / 'sac_ev_depot.zip'
    model.save(str(model_path))
    print(f'Saved final model to {model_path}')
    env.close()
if __name__ == '__main__':
    main()