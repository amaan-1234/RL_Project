import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple
from .sim_config import SITE_LIMIT_KW, STEP_MIN, K_SLOTS, LAMBDA_PEAK, LAMBDA_DEADLINE, V2G_ENABLED, V2G_EFFICIENCY, V2G_MIN_SOC_BUFFER, STOCHASTIC_ARRIVALS_ENABLED, ARRIVAL_RATE_SMOOTHING, MIN_ARRIVAL_RATE_PER_HOUR

@dataclass
class Vehicle:
    session_id: str
    remaining_kwh: float
    deadline_ts: pd.Timestamp
    max_kw: float
    arrival_ts: pd.Timestamp
    initial_kwh: float = 0.0
    battery_capacity_kwh: float = 0.0

class EVDepotEnv(gym.Env):
    metadata = {'render_modes': []}

    def __init__(self, sessions_path: str='data/processed/sessions.parquet', prices_path: str='data/processed/prices.parquet', site_limit_kw: float=SITE_LIMIT_KW, step_min: int=STEP_MIN, k_slots: int=K_SLOTS, v2g_enabled: bool=V2G_ENABLED, v2g_efficiency: float=V2G_EFFICIENCY, v2g_min_soc_buffer: float=V2G_MIN_SOC_BUFFER, stochastic_arrivals: bool=STOCHASTIC_ARRIVALS_ENABLED, arrival_rates_path: str='data/processed/arrival_rates.parquet'):
        super().__init__()
        self.sessions = pd.read_parquet(sessions_path)
        self.prices = pd.read_parquet(prices_path).set_index('ts')
        self.site_limit_kw = site_limit_kw
        self.step_min = step_min
        self.dt_hr = step_min / 60.0
        self.k_slots = k_slots
        self.v2g_enabled = v2g_enabled
        self.v2g_efficiency = v2g_efficiency
        self.v2g_min_soc_buffer = v2g_min_soc_buffer
        self.v2g_charge_efficiency = np.sqrt(v2g_efficiency)
        self.v2g_discharge_efficiency = np.sqrt(v2g_efficiency)
        self.stochastic_arrivals = stochastic_arrivals
        self.arrival_rates_path = arrival_rates_path
        self.arrival_rates_df = None
        self._hourly_rate_matrix = None
        if self.stochastic_arrivals:
            try:
                rates = pd.read_parquet(self.arrival_rates_path)
                pivot = rates.pivot(index='day_of_week', columns='hour', values='arrival_rate_per_hour').reindex(index=range(7), columns=range(24)).fillna(MIN_ARRIVAL_RATE_PER_HOUR)
                self._hourly_rate_matrix = pivot.to_numpy()
                self.arrival_rates_df = rates
            except Exception:
                self._hourly_rate_matrix = np.full((7, 24), MIN_ARRIVAL_RATE_PER_HOUR, dtype=float)
        base_dims = 2 + 7 + 1 + 1
        per_slot_dims = 6 if v2g_enabled else 4
        self.obs_dim = base_dims + self.k_slots * per_slot_dims
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float32)
        action_low = -1.0 if self.v2g_enabled else 0.0
        self.action_space = spaces.Box(low=action_low, high=1.0, shape=(self.k_slots,), dtype=np.float32)

    def reset(self, seed: Optional[int]=None, options: Optional[dict]=None) -> Tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        available_days = self.sessions['arrival_ts'].dt.date.unique()
        day = self.np_random.choice(available_days)
        if self.stochastic_arrivals:
            self.day_sessions = pd.DataFrame(columns=self.sessions.columns)
        else:
            self.day_sessions = self.sessions[self.sessions['arrival_ts'].dt.date == day].sort_values('arrival_ts').copy()
        self.t0 = pd.Timestamp(day)
        self.t = self.t0
        self.done = False
        self.queue: list[Vehicle] = []
        self.site_load_kw = 0.0
        self.peak_kw = 0.0
        self.episode_stats = {'total_delivered_kwh': 0.0, 'total_cost': 0.0, 'unmet_kwh': 0.0, 'total_discharged_kwh': 0.0, 'net_energy_cost': 0.0, 'arbitrage_revenue': 0.0}
        return (self._get_obs(), {})

    def _get_obs(self) -> np.ndarray:
        tod_norm = (self.t - self.t.normalize()).total_seconds() / 86400.0
        tod_rad = tod_norm * 2 * np.pi
        time_sin = np.sin(tod_rad)
        time_cos = np.cos(tod_rad)
        dow = np.zeros(7)
        dow[self.t.weekday()] = 1.0
        try:
            price_val = float(self.prices.reindex([self.t], method='ffill')['rate_usd_per_kwh'].iloc[0])
        except (IndexError, KeyError):
            price_val = 0.15
        base = np.array([time_sin, time_cos, *dow, price_val, self.site_load_kw], dtype=np.float32)
        slots = []
        for i in range(self.k_slots):
            if i < len(self.queue):
                v = self.queue[i]
                ttd_hr = max(0.0, (v.deadline_ts - self.t).total_seconds() / 3600.0)
                if self.v2g_enabled:
                    capacity_norm = v.battery_capacity_kwh / 100.0
                    soc = v.remaining_kwh / max(v.battery_capacity_kwh, 1e-06)
                    slots.extend([float(v.remaining_kwh), ttd_hr, float(v.max_kw), 1.0, capacity_norm, soc])
                else:
                    slots.extend([float(v.remaining_kwh), ttd_hr, float(v.max_kw), 1.0])
            elif self.v2g_enabled:
                slots.extend([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            else:
                slots.extend([0.0, 0.0, 0.0, 0.0])
        return np.concatenate([base, np.array(slots, dtype=np.float32)])

    def _arrivals_at_t(self):
        if self.stochastic_arrivals:
            self._arrivals_at_t_stochastic()
            return
        mask = (self.day_sessions['arrival_ts'] >= self.t) & (self.day_sessions['arrival_ts'] < self.t + pd.Timedelta(minutes=self.step_min))
        new_sessions = self.day_sessions[mask]
        for _, row in new_sessions.iterrows():
            initial_kwh = float(row['energy_kwh'])
            battery_capacity_kwh = max(initial_kwh * 1.2, 50.0)
            vehicle = Vehicle(session_id=str(row.get('session_id', '')), remaining_kwh=initial_kwh, deadline_ts=pd.to_datetime(row['depart_deadline_ts']), max_kw=float(row.get('max_power_kw', 7.2)), arrival_ts=pd.to_datetime(row['arrival_ts']), initial_kwh=initial_kwh, battery_capacity_kwh=battery_capacity_kwh)
            self.queue.append(vehicle)

    def _arrivals_at_t_stochastic(self):
        dow = self.t.weekday()
        hour = self.t.hour
        if self._hourly_rate_matrix is None:
            lam_hour = MIN_ARRIVAL_RATE_PER_HOUR
        else:
            lam_hour = float(self._hourly_rate_matrix[dow, hour])
        lam_step = lam_hour * (self.step_min / 60.0)
        n_arrivals = self.np_random.poisson(lam_step)
        if not hasattr(self, '_energy_samples'):
            self._precompute_sampling_distributions()
        for _ in range(int(n_arrivals)):
            vehicle = self._sample_vehicle_characteristics()
            vehicle.arrival_ts = self.t
            self.queue.append(vehicle)

    def _precompute_sampling_distributions(self):
        df = self.sessions.copy()
        df['arrival_ts'] = pd.to_datetime(df['arrival_ts'])
        df['duration_hr'] = (pd.to_datetime(df['depart_deadline_ts']) - pd.to_datetime(df['arrival_ts'])).dt.total_seconds() / 3600.0
        df = df[(df['energy_kwh'] > 0) & (df['duration_hr'] > 0)]
        self._energy_samples = df['energy_kwh'].to_numpy()
        if 'max_power_kw' in df.columns:
            self._max_power_samples = df['max_power_kw'].fillna(7.2).to_numpy()
        else:
            self._max_power_samples = np.full(len(df), 7.2)
        self._duration_samples_hr = df['duration_hr'].to_numpy()

    def _sample_vehicle_characteristics(self) -> Vehicle:
        idx_e = self.np_random.integers(0, len(self._energy_samples))
        idx_p = self.np_random.integers(0, len(self._max_power_samples))
        idx_d = self.np_random.integers(0, len(self._duration_samples_hr))
        energy_kwh = float(self._energy_samples[idx_e])
        max_kw = float(self._max_power_samples[idx_p])
        duration_hr = float(self._duration_samples_hr[idx_d])
        deadline_ts = self.t + pd.Timedelta(hours=duration_hr)
        battery_capacity_kwh = max(energy_kwh * 1.2, 50.0)
        vehicle = Vehicle(session_id=str(self.np_random.integers(10 ** 9)), remaining_kwh=energy_kwh, deadline_ts=deadline_ts, max_kw=max_kw, arrival_ts=self.t, initial_kwh=energy_kwh, battery_capacity_kwh=battery_capacity_kwh)
        return vehicle

    def _remove_finished(self):
        self.queue = [v for v in self.queue if v.remaining_kwh > 0.001 and self.t < v.deadline_ts]

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, dict]:
        if self.v2g_enabled:
            action = np.clip(action, -1.0, 1.0)
        else:
            action = np.clip(action, 0.0, 1.0)
        self._arrivals_at_t()
        try:
            price = float(self.prices.reindex([self.t], method='ffill')['rate_usd_per_kwh'].iloc[0])
        except (IndexError, KeyError):
            price = 0.15
        p = np.zeros(self.k_slots, dtype=np.float32)
        for i in range(min(self.k_slots, len(self.queue))):
            v = self.queue[i]
            if self.v2g_enabled and action[i] < 0:
                ttd_hr = max(0.0, (v.deadline_ts - self.t).total_seconds() / 3600.0)
                required_energy = max(0.0, v.initial_kwh - ttd_hr * v.max_kw)
                min_energy = required_energy + v.battery_capacity_kwh * self.v2g_min_soc_buffer
                excess_energy = v.remaining_kwh - min_energy
                if excess_energy > 0.001:
                    discharge_power = abs(action[i]) * v.max_kw * self.v2g_discharge_efficiency
                    max_discharge_kwh = excess_energy / self.dt_hr
                    p[i] = -min(discharge_power, max_discharge_kwh)
                else:
                    p[i] = 0.0
            else:
                p[i] = action[i] * v.max_kw * self.v2g_charge_efficiency if self.v2g_enabled else action[i] * v.max_kw
        net_power = p.sum()
        if abs(net_power) > self.site_limit_kw:
            if net_power > 0:
                scale = self.site_limit_kw / (net_power + 1e-08)
                p = np.where(p > 0, p * scale, p)
            else:
                scale = abs(self.site_limit_kw / (net_power + 1e-08))
                p = np.where(p < 0, p * scale, p)
        charging_kwh = 0.0
        discharging_kwh = 0.0
        for i in range(min(self.k_slots, len(self.queue))):
            v = self.queue[i]
            if p[i] > 0:
                energy_delivered = min(v.remaining_kwh, p[i] * self.dt_hr)
                v.remaining_kwh -= energy_delivered
                charging_kwh += energy_delivered
            elif p[i] < 0 and self.v2g_enabled:
                energy_withdrawn = abs(p[i]) * self.dt_hr
                max_withdrawable = v.remaining_kwh
                energy_withdrawn = min(energy_withdrawn, max_withdrawable)
                v.remaining_kwh -= energy_withdrawn
                discharging_kwh += energy_withdrawn
        net_site_load = p.sum()
        self.site_load_kw = net_site_load
        self.peak_kw = max(self.peak_kw, abs(self.site_load_kw))
        self.t += pd.Timedelta(minutes=self.step_min)
        self._remove_finished()
        if self.v2g_enabled:
            charging_cost = price * charging_kwh
            discharge_revenue = price * discharging_kwh * self.v2g_efficiency
            energy_cost = charging_cost - discharge_revenue
            arbitrage_revenue = discharge_revenue
        else:
            energy_cost = price * charging_kwh
            arbitrage_revenue = 0.0
        peak_penalty = LAMBDA_PEAK * max(0.0, abs(self.site_load_kw) - self.site_limit_kw) ** 2
        unmet_penalty = 0.0
        for v in self.queue:
            if self.t >= v.deadline_ts and v.remaining_kwh > 0.001:
                unmet_penalty += v.remaining_kwh
        deadline_penalty = LAMBDA_DEADLINE * unmet_penalty
        reward = -(energy_cost + peak_penalty + deadline_penalty)
        self.episode_stats['total_delivered_kwh'] += charging_kwh
        self.episode_stats['total_discharged_kwh'] += discharging_kwh
        self.episode_stats['total_cost'] += charging_cost if self.v2g_enabled else energy_cost
        self.episode_stats['net_energy_cost'] += energy_cost
        self.episode_stats['arbitrage_revenue'] += arbitrage_revenue
        self.episode_stats['unmet_kwh'] = unmet_penalty / LAMBDA_DEADLINE
        day_end = self.t0 + pd.Timedelta(days=1)
        if self.t >= day_end:
            self.done = True
        obs = self._get_obs()
        info = {'delivered_kwh': charging_kwh, 'discharged_kwh': discharging_kwh, 'price': price, 'site_kw': self.site_load_kw, 'net_site_load_kw': net_site_load, 'peak_kw': self.peak_kw, 'unmet_kwh': unmet_penalty / LAMBDA_DEADLINE, 'arbitrage_revenue': arbitrage_revenue, 'num_vehicles': len(self.queue), 'step': int((self.t - self.t0).total_seconds() / (60 * self.step_min))}
        return (obs, reward, self.done, False, info)