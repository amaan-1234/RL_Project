from envs.ev_depot_env import EVDepotEnv
from stable_baselines3 import SAC
import numpy as np
import pandas as pd

def run_scenario(scenario_name='default'):
    print('=' * 60)
    print(f'Running Scenario: {scenario_name}')
    print('=' * 60)
    print('Loading trained SAC model...')
    env = EVDepotEnv()
    model = SAC.load('models/sac_ev_depot.zip')
    obs, _ = env.reset()
    print('\nEnvironment reset to a new day')
    print(f'Observation shape: {obs.shape}')
    total_cost = 0.0
    peak_load = 0.0
    total_delivered = 0.0
    step = 0
    timeline = []
    print('\nRunning episode (this may take a few seconds)...')
    print('-' * 60)
    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, _, info = env.step(action)
        total_cost += info['price'] * info['delivered_kwh']
        peak_load = max(peak_load, info['site_kw'])
        total_delivered += info['delivered_kwh']
        if step % 4 == 0:
            hour = step // 4
            timeline.append({'hour': hour, 'site_load_kw': info['site_kw'], 'price_usd_per_kwh': info['price'], 'delivered_kwh': info['delivered_kwh'], 'num_vehicles': info['num_vehicles'], 'cumulative_cost': total_cost, 'reward': reward})
            print(f"Hour {hour:2d} | Load: {info['site_kw']:6.2f} kW | Vehicles: {info['num_vehicles']:2d} | Price: ${info['price']:.4f}/kWh | Delivered: {info['delivered_kwh']:.2f} kWh")
        step += 1
        if done:
            break
    print('-' * 60)
    print('\nEpisode Summary:')
    print(f'  Total steps: {step}')
    print(f'  Peak load: {peak_load:.2f} kW (Limit: {env.site_limit_kw} kW)')
    print(f'  Total energy delivered: {total_delivered:.2f} kWh')
    print(f'  Total cost: ${total_cost:.2f}')
    print(f'  Average price: ${(total_cost / total_delivered if total_delivered > 0 else 0):.4f}/kWh')
    print(f'  Final reward: {reward:.2f}')
    return pd.DataFrame(timeline)
if __name__ == '__main__':
    timeline = run_scenario('SAC Trained Agent')
    timeline.to_csv('scenario_output.csv', index=False)
    print(f'\n[OK] Timeline saved to scenario_output.csv')
    print('\n' + '=' * 60)
    print('Scenario complete!')
    print('=' * 60)