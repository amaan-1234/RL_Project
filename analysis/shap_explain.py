from __future__ import annotations
import argparse
from pathlib import Path
from typing import Callable, Tuple
import numpy as np
import pandas as pd
import shap
from envs.ev_depot_env import EVDepotEnv
from evaluation.feature_metadata import get_feature_metadata
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3 import SAC, TD3, PPO

def load_model(model_path: str, env: EVDepotEnv) -> BaseAlgorithm:
    model_path = str(model_path)
    if model_path.endswith('.zip'):
        for algo in (SAC, TD3, PPO):
            try:
                return algo.load(model_path, env=env)
            except Exception:
                continue
    raise ValueError(f'Unsupported or unreadable model path: {model_path}')

def collect_observations(env: EVDepotEnv, num_steps: int=512) -> np.ndarray:
    obs_list = []
    obs, _ = env.reset()
    for _ in range(num_steps):
        action = np.zeros(env.k_slots, dtype=np.float32)
        obs, _, done, _, _ = env.step(action)
        obs_list.append(obs)
        if done:
            obs, _ = env.reset()
    return np.stack(obs_list, axis=0)

def make_policy_predict_fn(model: BaseAlgorithm, slot_index: int) -> Callable[[np.ndarray], np.ndarray]:

    def f(X: np.ndarray) -> np.ndarray:
        outputs = []
        for x in X:
            a, _ = model.predict(x, deterministic=True)
            a = np.asarray(a).reshape(-1)
            outputs.append(a[slot_index])
        return np.array(outputs)
    return f

def compute_shap(model: BaseAlgorithm, background: np.ndarray, samples: np.ndarray, slot_index: int) -> Tuple[np.ndarray, np.ndarray]:
    predict_fn = make_policy_predict_fn(model, slot_index)
    explainer = shap.KernelExplainer(predict_fn, background)
    shap_vals = explainer.shap_values(samples, nsamples=min(200, samples.shape[0]))
    return (shap_vals, predict_fn(samples))

def main():
    parser = argparse.ArgumentParser(description='Compute SHAP attributions for EVDepot policy.')
    parser.add_argument('--model', type=str, required=True, help='Path to trained model .zip')
    parser.add_argument('--n_background', type=int, default=64, help='Background sample size')
    parser.add_argument('--n_samples', type=int, default=256, help='Number of evaluation samples')
    parser.add_argument('--slot', type=int, default=0, help='Action index (vehicle slot)')
    parser.add_argument('--stochastic', type=str, default='false', help='Use stochastic arrivals: true|false')
    parser.add_argument('--output_dir', type=str, default='analysis', help='Directory to save outputs')
    args = parser.parse_args()
    stochastic = str(args.stochastic).lower() in {'1', 'true', 'yes', 'y'}
    env = EVDepotEnv(stochastic_arrivals=stochastic, arrival_rates_path='data/processed/arrival_rates.parquet')
    model = load_model(args.model, env)
    all_obs = collect_observations(env, num_steps=max(args.n_background + args.n_samples, 512))
    rng = np.random.default_rng(123)
    idx = rng.permutation(len(all_obs))
    background = all_obs[idx[:args.n_background]]
    samples = all_obs[idx[args.n_background:args.n_background + args.n_samples]]
    shap_vals, outputs = compute_shap(model, background, samples, slot_index=args.slot)
    meta = get_feature_metadata(env)
    feature_names = meta.base_feature_names + [f'slot{i}_' + n for i in range(len(meta.slot_slices)) for n in meta.per_slot_feature_names]
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / 'shap_values.npz', shap_values=shap_vals, outputs=outputs, feature_names=np.array(feature_names, dtype=object))
    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    df_summary = pd.DataFrame({'feature': feature_names, 'mean_abs_shap': mean_abs})
    df_summary.sort_values('mean_abs_shap', ascending=False, inplace=True)
    df_summary.to_csv(out_dir / 'shap_summary.csv', index=False)
    print(f'[OK] Saved SHAP outputs to {out_dir}')
if __name__ == '__main__':
    main()