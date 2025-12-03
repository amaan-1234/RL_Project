import pandas as pd
from pathlib import Path
RAW = Path('data/market')
OUT = Path('data/processed')
OUT.mkdir(exist_ok=True, parents=True)

def load_all_years():
    all_dfs = []
    for year in range(2016, 2023):
        file_path = RAW / f'{year} CAISO Day-Ahead Price.csv'
        if file_path.exists():
            print(f'Loading {file_path.name}...')
            df = pd.read_csv(file_path)
            df['ts'] = pd.to_datetime(df['Date'])
            if 'Price (cents/kWh)' in df.columns:
                df['rate_usd_per_kwh'] = df['Price (cents/kWh)'] / 100.0
            else:
                price_cols = [c for c in df.columns if 'Price' in c or 'price' in c or 'LMP' in c]
                if price_cols:
                    df['rate_usd_per_kwh'] = df[price_cols].mean(axis=1) / 100.0
                else:
                    print(f'Warning: No price column found in {file_path.name}')
                    continue
            all_dfs.append(df[['ts', 'rate_usd_per_kwh']])
        else:
            print(f'Skipping {file_path.name} (not found)')
    if not all_dfs:
        raise FileNotFoundError('No CAISO price files found')
    combined = pd.concat(all_dfs, ignore_index=True)
    combined = combined.sort_values('ts').drop_duplicates(subset=['ts'])
    return combined

def main():
    print('Loading CAISO electricity price data...')
    df = load_all_years()
    print(f'Loaded {len(df)} hourly price points')
    print(f"Date range: {df['ts'].min()} to {df['ts'].max()}")
    print(f"Price range: ${df['rate_usd_per_kwh'].min():.4f} to ${df['rate_usd_per_kwh'].max():.4f} per kWh")
    df = df.set_index('ts').asfreq('H', method='ffill').reset_index()
    output_file = OUT / 'prices.parquet'
    df.to_parquet(output_file, index=False)
    print(f'\nWrote {output_file} with {len(df)} price points')
if __name__ == '__main__':
    main()