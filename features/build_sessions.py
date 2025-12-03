import pandas as pd
import numpy as np
from pathlib import Path
RAW1 = Path('data/ev_patterns')
RAW2 = Path('data/nrel_workplace')
OUT = Path('data/processed')
OUT.mkdir(parents=True, exist_ok=True)

def load_generic():
    df = pd.read_csv(RAW1 / 'ev_charging_patterns.csv')
    mapping = {'Charging Start Time': 'start_ts', 'Charging End Time': 'end_ts', 'Energy Consumed (kWh)': 'energy_kwh', 'Charging Rate (kW)': 'max_power_kw', 'Charger Type': 'connector', 'Charging Station ID': 'site_id'}
    df = df.rename(columns={k: v for k, v in mapping.items() if k in df.columns})
    df['session_id'] = df.index
    df['vehicle_id'] = df['User ID']
    df['plug_id'] = df['site_id']
    df['start_ts'] = pd.to_datetime(df['start_ts'])
    df['end_ts'] = pd.to_datetime(df['end_ts'])
    df['arrival_ts'] = df['start_ts']
    df['depart_deadline_ts'] = df['end_ts']
    return df

def load_nrel():
    df = pd.read_csv(RAW2 / 'NRELs Charging Data - Raw.csv', low_memory=False)
    df = df[df['start_date_time'].notna()]
    df = df[df['end_date_time'].notna()]
    mapping = {'start_date_time': 'start_ts', 'end_date_time': 'end_ts', 'energy_charged': 'energy_kwh', 'max_charge_power': 'max_power_kw', 'vehicle_model': 'connector', 'station': 'site_id'}
    df = df.rename(columns={k: v for k, v in mapping.items() if k in df.columns})
    df['session_id'] = df.index
    df['vehicle_id'] = df['driverId']
    df['plug_id'] = df['site_id']
    df['start_ts'] = pd.to_datetime(df['start_ts'])
    df['end_ts'] = pd.to_datetime(df['end_ts'])
    df['arrival_ts'] = df['request_entry_time']
    df['depart_deadline_ts'] = df['expected_departure']
    if 'max_power_kw' not in df.columns or df['max_power_kw'].isna().any():
        df['max_power_kw'] = df.get('max_power_kw', 7.2).fillna(7.2)
    return df

def standardize(df):
    for col in ['start_ts', 'end_ts', 'arrival_ts', 'depart_deadline_ts']:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col])
    if 'arrival_ts' not in df.columns:
        df['arrival_ts'] = df['start_ts']
    if 'depart_deadline_ts' not in df.columns or df['depart_deadline_ts'].isna().any():
        df['depart_deadline_ts'] = df['end_ts']
    if 'session_id' not in df.columns:
        df['session_id'] = range(len(df))
    df['vehicle_id'] = df.get('vehicle_id', 'veh_unknown')
    df['site_id'] = df.get('site_id', 'site_1')
    df['plug_id'] = df.get('plug_id', df['site_id'])
    if 'max_power_kw' not in df.columns or df['max_power_kw'].isna().any():
        df['max_power_kw'] = 7.2
    df = df[(df['energy_kwh'] > 0) & (df['end_ts'] > df['start_ts'])]
    keep = ['session_id', 'vehicle_id', 'site_id', 'plug_id', 'start_ts', 'end_ts', 'energy_kwh', 'max_power_kw', 'connector', 'arrival_ts', 'depart_deadline_ts']
    available = [c for c in keep if c in df.columns]
    result = df[available].copy()
    if 'connector' not in result.columns:
        result['connector'] = 'L2'
    return result

def main():
    print('Loading generic EV charging patterns...')
    g = standardize(load_generic())
    print(f'Loaded {len(g)} sessions from generic dataset')
    print('\nLoading NREL workplace charging data...')
    n = standardize(load_nrel())
    print(f'Loaded {len(n)} sessions from NREL dataset')
    df = pd.concat([g, n], ignore_index=True, sort=False)
    df['vehicle_id'] = df['vehicle_id'].astype(str)
    df = df.sort_values('arrival_ts').reset_index(drop=True)
    output_file = OUT / 'sessions.parquet'
    df.to_parquet(output_file, index=False)
    print(f'\nWrote {output_file} with {len(df)} total sessions')
    print(f"Date range: {df['arrival_ts'].min()} to {df['arrival_ts'].max()}")
    print(f"Energy range: {df['energy_kwh'].min():.2f} to {df['energy_kwh'].max():.2f} kWh")
if __name__ == '__main__':
    main()