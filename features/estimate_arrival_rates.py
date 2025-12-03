from pathlib import Path
import pandas as pd
import numpy as np
OUTPUT_PATH = Path('data/processed/arrival_rates.parquet')
SESSIONS_PATH = Path('data/processed/sessions.parquet')

def estimate_hourly_arrival_rates(sessions_df: pd.DataFrame, smooth: bool=True, min_rate_per_hour: float=0.1) -> pd.DataFrame:
    df = sessions_df.copy()
    df['arrival_ts'] = pd.to_datetime(df['arrival_ts'])
    df['day_of_week'] = df['arrival_ts'].dt.weekday
    df['hour'] = df['arrival_ts'].dt.hour
    counts = df.groupby(['day_of_week', 'hour'])['arrival_ts'].count().rename('arrivals').reset_index()
    df_days = df[['arrival_ts']].assign(date=df['arrival_ts'].dt.date, day_of_week=df['arrival_ts'].dt.weekday)
    days_per_dow = df_days.drop_duplicates(['date', 'day_of_week']).groupby('day_of_week')['date'].count().rename('num_days').reset_index()
    rates = counts.merge(days_per_dow, on='day_of_week', how='left')
    rates['arrival_rate_per_hour'] = rates['arrivals'] / rates['num_days'].clip(lower=1)
    full_index = pd.MultiIndex.from_product([range(7), range(24)], names=['day_of_week', 'hour'])
    rates = rates.set_index(['day_of_week', 'hour']).reindex(full_index).reset_index()
    rates['arrival_rate_per_hour'] = rates['arrival_rate_per_hour'].fillna(0.0)
    if smooth:
        smoothed = []
        for dow in range(7):
            sub = rates[rates['day_of_week'] == dow].sort_values('hour').copy()
            values = sub['arrival_rate_per_hour'].to_numpy()
            padded = np.r_[values[-1], values, values[0]]
            smoothed_vals = (padded[:-2] + padded[1:-1] + padded[2:]) / 3.0
            sub['arrival_rate_per_hour'] = smoothed_vals
            smoothed.append(sub)
        rates = pd.concat(smoothed, ignore_index=True)
    rates['arrival_rate_per_hour'] = rates['arrival_rate_per_hour'].clip(lower=min_rate_per_hour)
    return rates[['day_of_week', 'hour', 'arrival_rate_per_hour']]

def main():
    if not SESSIONS_PATH.exists():
        raise FileNotFoundError(f'Sessions not found at {SESSIONS_PATH}')
    sessions = pd.read_parquet(SESSIONS_PATH)
    rates = estimate_hourly_arrival_rates(sessions, smooth=True, min_rate_per_hour=0.1)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    rates.to_parquet(OUTPUT_PATH, index=False)
    print(f'[OK] Wrote arrival rates to {OUTPUT_PATH}')
if __name__ == '__main__':
    main()