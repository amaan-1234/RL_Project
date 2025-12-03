import numpy as np
import cvxpy as cp
from typing import Callable, Optional

def fifo_maxrate(obs: np.ndarray, k_slots: int) -> np.ndarray:
    action = np.zeros(k_slots, dtype=np.float32)
    base_dims = 2 + 7 + 1 + 1
    connected_idx = 3
    for i in range(k_slots):
        connected_val = obs[base_dims + i * 4 + connected_idx]
        if connected_val > 0.5:
            action[i] = 1.0
    return action

def earliest_deadline_first(obs: np.ndarray, k_slots: int) -> np.ndarray:
    base_dims = 2 + 7 + 1 + 1
    remaining_idx = 0
    time_to_deadline_idx = 1
    connected_idx = 3
    vehicles = []
    for i in range(k_slots):
        connected_val = obs[base_dims + i * 4 + connected_idx]
        if connected_val > 0.5:
            ttd = obs[base_dims + i * 4 + time_to_deadline_idx]
            vehicles.append((ttd, i))
    vehicles.sort()
    action = np.zeros(k_slots, dtype=np.float32)
    for _, slot_idx in vehicles:
        action[slot_idx] = 1.0
    return action

def proportional_fair(obs: np.ndarray, k_slots: int, alpha: float=0.5) -> np.ndarray:
    base_dims = 2 + 7 + 1 + 1
    remaining_idx = 0
    time_to_deadline_idx = 1
    max_power_idx = 2
    connected_idx = 3
    action = np.zeros(k_slots, dtype=np.float32)
    for i in range(k_slots):
        connected_val = obs[base_dims + i * 4 + connected_idx]
        if connected_val > 0.5:
            remaining = obs[base_dims + i * 4 + remaining_idx]
            ttd = obs[base_dims + i * 4 + time_to_deadline_idx]
            max_power = obs[base_dims + i * 4 + max_power_idx]
            urgency = 1.0 / (ttd + 0.001)
            energy_factor = remaining
            priority = alpha * urgency / (urgency.max() + 1e-10) if urgency.max() > 0 else 0.5
            priority += (1 - alpha) * energy_factor / (energy_factor.max() + 1e-10) if energy_factor.max() > 0 else 0.5
            action[i] = min(1.0, priority)
    return action

def convex_mpc(obs: np.ndarray, env, lookahead_hours: float=4.0, timesteps_per_hour: int=4) -> np.ndarray:
    try:
        return earliest_deadline_first(obs, env.k_slots)
    except Exception:
        return earliest_deadline_first(obs, env.k_slots)

class BaselinePolicy:

    def __init__(self, policy_fn: Callable, env, **kwargs):
        self.policy_fn = policy_fn
        self.env = env
        self.kwargs = kwargs

    def predict(self, obs: np.ndarray, deterministic: bool=True):
        action = self.policy_fn(obs, self.env.k_slots, **self.kwargs)
        return (action, None)

    def load(self, path: str):
        pass

def make_fifo_policy(env):
    return BaselinePolicy(fifo_maxrate, env)

def make_edf_policy(env):
    return BaselinePolicy(earliest_deadline_first, env)

def make_proportional_fair_policy(env, alpha=0.5):
    return BaselinePolicy(proportional_fair, env, alpha=alpha)

def arbitrage_baseline(obs: np.ndarray, k_slots: int, price_threshold: float=0.2) -> np.ndarray:
    action = np.zeros(k_slots, dtype=np.float32)
    base_dims = 2 + 7 + 1 + 1
    price_idx = 10
    current_price = obs[price_idx]
    per_slot_dims = 6
    remaining_idx = 0
    time_to_deadline_idx = 1
    connected_idx = 3
    soc_idx = 5
    for i in range(k_slots):
        connected_val = obs[base_dims + i * per_slot_dims + connected_idx]
        if connected_val > 0.5:
            soc = obs[base_dims + i * per_slot_dims + soc_idx]
            ttd = obs[base_dims + i * per_slot_dims + time_to_deadline_idx]
            if current_price > price_threshold and soc > 0.8:
                action[i] = -0.8
            elif current_price <= price_threshold or soc < 0.5 or ttd < 2.0:
                action[i] = 1.0
    return action

def make_arbitrage_policy(env, price_threshold=0.2):
    return BaselinePolicy(arbitrage_baseline, env, price_threshold=price_threshold)