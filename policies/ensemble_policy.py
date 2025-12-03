import numpy as np
from typing import List, Tuple, Dict
from pathlib import Path
from stable_baselines3 import SAC

class EnsemblePolicy:

    def __init__(self, model_paths: List[str], device: str='cuda'):
        self.models = []
        self.num_models = len(model_paths)
        print(f'Loading {self.num_models} models for ensemble...')
        for i, path in enumerate(model_paths, 1):
            print(f'  {i}/{self.num_models}: {Path(path).name}')
            model = SAC.load(path, device=device)
            self.models.append(model)
        print(f'[OK] Ensemble loaded with {self.num_models} models\n')

    def predict(self, obs: np.ndarray, deterministic: bool=True) -> Tuple[np.ndarray, np.ndarray]:
        actions = []
        states = []
        for model in self.models:
            action, state = model.predict(obs, deterministic=deterministic)
            actions.append(action)
            states.append(state)
        mean_action = np.mean(actions, axis=0)
        if isinstance(states[0], (np.ndarray, list)):
            first_state = states[0] if isinstance(states[0], tuple) else states[0]
        else:
            first_state = None
        return (mean_action, first_state)

    def predict_with_uncertainty(self, obs: np.ndarray, confidence_level: float=0.9) -> Dict:
        actions = []
        states = []
        for model in self.models:
            action, state = model.predict(obs, deterministic=False)
            actions.append(action)
            states.append(state)
        actions_array = np.array(actions)
        mean_action = np.mean(actions_array, axis=0)
        std_dev = np.std(actions_array, axis=0)
        z_score = 1.645 if confidence_level == 0.9 else 1.96
        lower_ci = mean_action - z_score * std_dev
        upper_ci = mean_action + z_score * std_dev
        return {'mean_action': mean_action, 'std_dev': std_dev, 'lower_ci': lower_ci, 'upper_ci': upper_ci, 'raw_actions': actions_array, 'num_models': self.num_models}

    def predict_quantiles(self, obs: np.ndarray) -> Dict:
        actions = []
        for model in self.models:
            action, _ = model.predict(obs, deterministic=False)
            actions.append(action)
        actions_array = np.array(actions)
        return {'q10': np.percentile(actions_array, 10, axis=0), 'median': np.percentile(actions_array, 50, axis=0), 'q90': np.percentile(actions_array, 90, axis=0), 'mean': np.mean(actions_array, axis=0), 'std': np.std(actions_array, axis=0)}

    def get_action_distribution(self, obs: np.ndarray) -> np.ndarray:
        actions = []
        for model in self.models:
            action, _ = model.predict(obs, deterministic=False)
            actions.append(action)
        return np.array(actions)

    def __call__(self, obs: np.ndarray, deterministic: bool=True):
        return self.predict(obs, deterministic=deterministic)

def load_ensemble(model_dir: str='models/ensemble', device: str='cuda') -> EnsemblePolicy:
    model_dir = Path(model_dir)
    model_files = sorted(model_dir.glob('sac_seed_*.zip'))
    if not model_files:
        raise FileNotFoundError(f'No ensemble models found in {model_dir}. Train models first with: python training/train_ensemble.py')
    model_paths = [str(p) for p in model_files]
    return EnsemblePolicy(model_paths, device=device)
if __name__ == '__main__':
    try:
        ensemble = load_ensemble()
        print(f'Successfully loaded ensemble with {ensemble.num_models} models')
        dummy_obs = np.zeros((1, 10))
        result = ensemble.predict_with_uncertainty(dummy_obs)
        print(f"Mean action shape: {result['mean_action'].shape}")
        print(f"Std dev: {result['std_dev']}")
        print(f"90% CI: [{result['lower_ci']} - {result['upper_ci']}]")
    except FileNotFoundError as e:
        print(f'Error: {e}')