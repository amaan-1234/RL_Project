import numpy as np
import pandas as pd
import pytest
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from envs.ev_depot_env import EVDepotEnv

@pytest.fixture
def env_stochastic(tmp_path):
    return EVDepotEnv(stochastic_arrivals=True)

def test_poisson_sampling_runs(env_stochastic):
    obs, _ = env_stochastic.reset()
    for _ in range(8):
        action = np.zeros(env_stochastic.k_slots, dtype=np.float32)
        obs, reward, done, _, info = env_stochastic.step(action)
        assert isinstance(info.get('num_vehicles', 0), int)
        if done:
            break

def test_rate_matrix_shape(env_stochastic):
    assert env_stochastic._hourly_rate_matrix is not None
    assert env_stochastic._hourly_rate_matrix.shape == (7, 24)

def test_sampling_characteristics(env_stochastic):
    obs, _ = env_stochastic.reset()
    for _ in range(4):
        action = np.zeros(env_stochastic.k_slots, dtype=np.float32)
        obs, reward, done, _, info = env_stochastic.step(action)
        if len(env_stochastic.queue) > 0:
            v = env_stochastic.queue[0]
            assert v.remaining_kwh > 0
            assert v.max_kw > 0
            assert v.deadline_ts >= env_stochastic.t
            break