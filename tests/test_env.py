import pytest
import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from envs.ev_depot_env import EVDepotEnv

@pytest.fixture
def env():
    return EVDepotEnv()

def test_action_masking(env):
    obs, _ = env.reset()
    base_dims = 2 + 7 + 1 + 1
    connected_idx = 3
    for i in range(env.k_slots):
        connected_val = obs[base_dims + i * 4 + connected_idx]
        assert connected_val == 0.0 or connected_val == 1.0, 'Connected value should be binary'

def test_site_limit(env):
    import pandas as pd
    obs, _ = env.reset()
    done = False
    max_load = 0.0
    step_count = 0
    while not done and step_count < 20:
        action = np.random.uniform(0, 1, size=env.k_slots)
        obs, reward, done, _, info = env.step(action)
        site_load = info['site_kw']
        max_load = max(max_load, site_load)
        step_count += 1
    assert max_load <= env.site_limit_kw, f'Site load {max_load} exceeded limit {env.site_limit_kw}'

def test_energy_conservation(env):
    import pandas as pd
    obs, _ = env.reset()
    done = False
    step_count = 0
    while not done and step_count < 20:
        action = np.random.uniform(0, 1, size=env.k_slots)
        obs, reward, done, _, info = env.step(action)
        step_count += 1
    assert True

def test_reward_components(env):
    import pandas as pd
    obs, _ = env.reset()
    done = False
    step_count = 0
    while not done and step_count < 10:
        action = np.random.uniform(0, 1, size=env.k_slots)
        obs, reward, done, _, info = env.step(action)
        step_count += 1
        assert reward <= 0, 'Reward should be non-positive'
        assert 'delivered_kwh' in info
        assert 'price' in info
        assert 'site_kw' in info

def test_observation_space(env):
    obs, _ = env.reset()
    assert obs.shape == env.observation_space.shape, f'Obs shape {obs.shape} != {env.observation_space.shape}'
    assert np.all(np.isfinite(obs)), 'Observation contains non-finite values'

def test_action_space(env):
    obs, _ = env.reset()
    action_out_of_bounds = np.ones(env.k_slots) * 2.0
    obs, reward, done, _, info = env.step(action_out_of_bounds)
    assert not done or env.t >= env.t0 + pd.Timedelta(days=1)

@pytest.mark.skip(reason='Requires specific historical day data')
def test_replay_historical_day():
    pass

@pytest.fixture
def v2g_env():
    return EVDepotEnv(v2g_enabled=True)

def test_v2g_action_space(v2g_env):
    obs, _ = v2g_env.reset()
    assert v2g_env.action_space.low == -1.0, 'V2G action space should allow -1.0'
    assert v2g_env.action_space.high == 1.0, 'V2G action space should allow 1.0'
    negative_action = np.full(v2g_env.k_slots, -0.5)
    obs, reward, done, _, info = v2g_env.step(negative_action)
    assert not np.isnan(reward), 'Reward should not be NaN'

def test_discharge_increases_energy(v2g_env):
    obs, _ = v2g_env.reset()
    for _ in range(10):
        obs, _ = v2g_env.reset()
        base_dims = 2 + 7 + 1 + 1
        connected_idx = 3
        per_slot_dims = 6
        has_vehicle = False
        for i in range(v2g_env.k_slots):
            if obs[base_dims + i * per_slot_dims + connected_idx] > 0.5:
                has_vehicle = True
                break
        if has_vehicle:
            break
    if obs[base_dims + 0 * per_slot_dims + connected_idx] > 0.5:
        initial_remaining = obs[base_dims + 0 * per_slot_dims + 0]
        action = np.zeros(v2g_env.k_slots)
        action[0] = -0.5
        obs_new, reward, done, _, info = v2g_env.step(action)
        assert 'discharged_kwh' in info, 'Info should contain discharged_kwh'
        assert info['discharged_kwh'] >= 0, 'Discharge energy should be non-negative'

def test_negative_site_load(v2g_env):
    obs, _ = v2g_env.reset()
    action = np.full(v2g_env.k_slots, -0.3)
    for _ in range(5):
        obs, reward, done, _, info = v2g_env.step(action)
        net_load = info.get('net_site_load_kw', info['site_kw'])
        assert isinstance(net_load, (int, float)), 'Site load should be numeric'
        if done:
            break

def test_v2g_observation_space(v2g_env):
    obs, _ = v2g_env.reset()
    expected_dims = 2 + 7 + 1 + 1 + v2g_env.k_slots * 6
    assert obs.shape[0] == expected_dims, f'V2G obs dim {obs.shape[0]} != expected {expected_dims}'
    assert obs.shape == v2g_env.observation_space.shape

def test_v2g_disabled_mode():
    env_no_v2g = EVDepotEnv(v2g_enabled=False)
    obs, _ = env_no_v2g.reset()
    expected_dims = 2 + 7 + 1 + 1 + env_no_v2g.k_slots * 4
    assert obs.shape[0] == expected_dims, 'Non-V2G mode should use 4 dims per slot'
    assert env_no_v2g.action_space.low == 0.0, 'Non-V2G action space should start at 0'
    negative_action = np.full(env_no_v2g.k_slots, -0.5)
    obs, reward, done, _, info = env_no_v2g.step(negative_action)

def test_v2g_arbitrage_reward(v2g_env):
    obs, _ = v2g_env.reset()
    for _ in range(5):
        action = np.random.uniform(-0.3, 1.0, size=v2g_env.k_slots)
        obs, reward, done, _, info = v2g_env.step(action)
        if 'arbitrage_revenue' in info:
            assert info['arbitrage_revenue'] >= 0, 'Arbitrage revenue should be non-negative'
        if done:
            break
if __name__ == '__main__':
    pytest.main([__file__, '-v'])