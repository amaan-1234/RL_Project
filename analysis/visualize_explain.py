from __future__ import annotations
import argparse
from pathlib import Path
from typing import List
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from envs.ev_depot_env import EVDepotEnv
from evaluation.feature_metadata import get_feature_metadata

def compute_slot_attention(abs_shap: np.ndarray, env: EVDepotEnv) -> np.ndarray:
    meta = get_feature_metadata(env)
    slot_weights = []
    for s in meta.slot_slices:
        slot_weights.append(abs_shap[s].sum())
    return np.array(slot_weights)

def plot_feature_bars(mean_abs_shap: pd.DataFrame, top_k: int=25, out_path: Path | None=None):
    df_top = mean_abs_shap.head(top_k)
    plt.figure(figsize=(10, max(4, top_k * 0.3)))
    plt.barh(df_top['feature'][::-1], df_top['mean_abs_shap'][::-1])
    plt.xlabel('Mean |SHAP|')
    plt.title('Top Feature Contributions')
    plt.tight_layout()
    if out_path is not None:
        plt.savefig(out_path, dpi=150)
    else:
        plt.show()
    plt.close()

def plot_slot_attention(slot_weights: np.ndarray, out_path: Path | None=None):
    plt.figure(figsize=(8, 4))
    plt.bar(np.arange(len(slot_weights)), slot_weights)
    plt.xlabel('Vehicle slot index')
    plt.ylabel('Sum |SHAP| over slot features')
    plt.title('Proxy Attention over Vehicle Slots')
    plt.tight_layout()
    if out_path is not None:
        plt.savefig(out_path, dpi=150)
    else:
        plt.show()
    plt.close()

def main():
    parser = argparse.ArgumentParser(description='Visualize SHAP outputs and slot attention.')
    parser.add_argument('--input', type=str, default='analysis/shap_values.npz', help='Path to SHAP npz')
    parser.add_argument('--summary', type=str, default='analysis/shap_summary.csv', help='Summary CSV path')
    parser.add_argument('--output_dir', type=str, default='analysis/figures', help='Output directory for plots')
    args = parser.parse_args()
    data = np.load(args.input, allow_pickle=True)
    shap_values = data['shap_values']
    feature_names = data['feature_names'].astype(object).tolist()
    df_summary = pd.read_csv(args.summary)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_feature_bars(df_summary, top_k=25, out_path=out_dir / 'top_features.png')
    env = EVDepotEnv()
    abs_mean = np.mean(np.abs(shap_values), axis=0)
    slot_weights = compute_slot_attention(abs_mean, env)
    plot_slot_attention(slot_weights, out_path=out_dir / 'slot_attention.png')
    print(f'[OK] Wrote figures to {out_dir}')
if __name__ == '__main__':
    main()