import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import sys
import yaml
sys.path.insert(0, str(Path(__file__).parent))
from envs.ev_depot_env import EVDepotEnv
from training.train_sac import load_config
from evaluation.eval_policy import compare_policies, load_trained_model
from policies.baselines import make_fifo_policy, make_edf_policy
from stable_baselines3 import SAC
st.set_page_config(page_title='EV Fleet RL System', page_icon='🚗', layout='wide')

@st.cache_data
def load_sessions():
    return pd.read_parquet('data/processed/sessions.parquet')

@st.cache_data
def load_prices():
    return pd.read_parquet('data/processed/prices.parquet')

def main():
    st.sidebar.title('EV Fleet RL Dashboard')
    page = st.sidebar.selectbox('Select Page', ['Data Explorer', 'Training', 'Evaluation', 'Explainability', 'Economics'])
    if page == 'Data Explorer':
        render_data_explorer()
    elif page == 'Training':
        render_training()
    elif page == 'Evaluation':
        render_evaluation()
    elif page == 'Explainability':
        render_explainability()
    elif page == 'Economics':
        render_economics()

def render_data_explorer():
    st.title('📊 Data Explorer')
    try:
        sessions_df = load_sessions()
        prices_df = load_prices()
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric('Total Sessions', len(sessions_df))
        with col2:
            st.metric('Avg Energy (kWh)', f"{sessions_df['energy_kwh'].mean():.2f}")
        with col3:
            st.metric('Date Range', f"{sessions_df['arrival_ts'].min().date()} to {sessions_df['arrival_ts'].max().date()}")
        with col4:
            st.metric('Avg Price ($/kWh)', f"${prices_df['rate_usd_per_kwh'].mean():.4f}")
        sessions_df['duration_hr'] = (sessions_df['end_ts'] - sessions_df['start_ts']).dt.total_seconds() / 3600
        st.subheader('Session Duration Distribution')
        fig = px.histogram(sessions_df, x='duration_hr', nbins=50, labels={'duration_hr': 'Duration (hours)'}, title='Charging Session Duration')
        st.plotly_chart(fig, use_container_width=True)
        st.subheader('Energy Demand Distribution')
        fig = px.histogram(sessions_df, x='energy_kwh', nbins=50, labels={'energy_kwh': 'Energy (kWh)'}, title='Energy Demand per Session')
        st.plotly_chart(fig, use_container_width=True)
        st.subheader('Hourly Arrival Patterns')
        sessions_df['arrival_hour'] = sessions_df['arrival_ts'].dt.hour
        arrival_counts = sessions_df.groupby('arrival_hour').size().reset_index(name='count')
        fig = px.bar(arrival_counts, x='arrival_hour', y='count', labels={'arrival_hour': 'Hour of Day', 'count': 'Number of Sessions'}, title='EV Arrival Times')
        st.plotly_chart(fig, use_container_width=True)
        st.subheader('Electricity Price Signal')
        date_range = st.slider('Select Date Range', value=(prices_df.index.min(), prices_df.index.max()), format='YYYY-MM-DD')
        filtered_prices = prices_df[(prices_df.index >= date_range[0]) & (prices_df.index <= date_range[1])]
        fig = px.line(filtered_prices.reset_index(), x='ts', y='rate_usd_per_kwh', labels={'rate_usd_per_kwh': 'Price ($/kWh)', 'ts': 'Date'}, title='CAISO Day-Ahead Prices')
        st.plotly_chart(fig, use_container_width=True)
    except FileNotFoundError as e:
        st.error(f'Data files not found: {e}')
        st.info('Run data processing scripts first.')

def render_training():
    st.title('🚀 Training')
    config = load_config()
    st.subheader('Configuration')
    with st.expander('View Configuration'):
        st.json(config)
    col1, col2 = st.columns(2)
    with col1:
        total_timesteps = st.number_input('Total Timesteps', value=config['training']['total_timesteps'], step=50000)
    with col2:
        learning_rate = st.number_input('Learning Rate', value=config['training']['learning_rate'], step=0.0001, format='%.4f')
    if st.button('Start Training', type='primary'):
        st.info('Training in progress... This may take a while.')
        st.code('python training/train_sac.py')
    st.subheader('Training Metrics')
    st.info('To view live training metrics, run: tensorboard --logdir tb')
    st.text('Then open: http://localhost:6006')

def render_evaluation():
    st.title('📈 Evaluation Dashboard')
    selected_policies = st.multiselect('Select Policies', ['PPO', 'SAC', 'TD3', 'FIFO', 'EDF'], default=['PPO', 'SAC', 'TD3'])
    n_episodes = st.slider('Number of Test Episodes', min_value=10, max_value=100, value=20, step=10)
    if st.button('Run Evaluation', type='primary'):
        with st.spinner('Running evaluation...'):
            env = EVDepotEnv()
            policies = {}
            if 'FIFO' in selected_policies:
                policies['FIFO'] = make_fifo_policy(env)
            if 'EDF' in selected_policies:
                policies['EDF'] = make_edf_policy(env)
            if 'SAC' in selected_policies:
                model_path = Path('models/sac_ev_depot.zip')
                if model_path.exists():
                    policies['SAC'] = load_trained_model(str(model_path), env)
                else:
                    st.warning('SAC model not found. Train the model first.')
            if 'PPO' in selected_policies:
                from stable_baselines3 import PPO
                ppo_path = Path('models/ppo_ev_depot.zip')
                if ppo_path.exists():
                    policies['PPO'] = PPO.load(str(ppo_path), env=env)
                else:
                    st.warning('PPO model not found. Train the model first.')
            if 'TD3' in selected_policies:
                from stable_baselines3 import TD3
                td3_path = Path('models/td3_ev_depot.zip')
                if td3_path.exists():
                    policies['TD3'] = TD3.load(str(td3_path), env=env)
                else:
                    st.warning('TD3 model not found. Train the model first.')
            if policies:
                results_df = compare_policies(policies, env, n_episodes=n_episodes)
                st.subheader('Results Summary')
                display_cols = ['policy']
                for col in results_df.columns:
                    if col.endswith('_str'):
                        display_cols.append(col)
                display_df = results_df[display_cols].copy()
                display_df.columns = [col.replace('_str', '').replace('_', ' ').title() for col in display_df.columns]
                st.dataframe(display_df, use_container_width=True)
                from evaluation.visualize import plot_kpi_comparison
                fig = plot_kpi_comparison(results_df)
                st.plotly_chart(fig, use_container_width=True)
                csv = results_df.to_csv(index=False)
                st.download_button(label='Download Results (CSV)', data=csv, file_name='evaluation_results.csv', mime='text/csv')
            else:
                st.warning('Please select at least one policy to evaluate.')

def render_explainability():
    st.title('🧠 Explainability (SHAP)')
    models_dir = Path('models')
    model_choices = [p.name for p in models_dir.glob('*.zip')]
    if not model_choices:
        st.info('No models found in models/. Train a model first.')
    model_name = st.selectbox('Model', options=model_choices, index=0 if model_choices else None)
    slot = st.number_input('Action index (vehicle slot)', min_value=0, value=0, step=1)
    n_background = st.number_input('Background samples', min_value=16, value=64, step=16)
    n_samples = st.number_input('Evaluation samples', min_value=64, value=256, step=64)
    stochastic = st.checkbox('Use stochastic arrivals', value=False)
    out_dir = Path('analysis')
    shap_npz = out_dir / 'shap_values.npz'
    shap_csv = out_dir / 'shap_summary.csv'
    colA, colB = st.columns(2)
    with colA:
        compute_btn = st.button('Compute SHAP', type='primary')
    with colB:
        load_btn = st.button('Load Latest Results')
    if compute_btn:
        if not model_name:
            st.warning('Select a model to compute SHAP.')
            return
        with st.spinner('Computing SHAP (may take a few minutes)...'):
            import numpy as np
            import pandas as pd
            from envs.ev_depot_env import EVDepotEnv
            from analysis.shap_explain import load_model, collect_observations, compute_shap
            from evaluation.feature_metadata import get_feature_metadata
            env = EVDepotEnv(stochastic_arrivals=stochastic, arrival_rates_path='data/processed/arrival_rates.parquet')
            model = load_model(str(models_dir / model_name), env)
            obs_all = collect_observations(env, num_steps=max(int(n_background + n_samples), 512))
            rng = np.random.default_rng(123)
            idx = rng.permutation(len(obs_all))
            background = obs_all[idx[:int(n_background)]]
            samples = obs_all[idx[int(n_background):int(n_background + n_samples)]]
            shap_vals, outputs = compute_shap(model, background, samples, slot_index=int(slot))
            meta = get_feature_metadata(env)
            feature_names = meta.base_feature_names + [f'slot{i}_' + n for i in range(len(meta.slot_slices)) for n in meta.per_slot_feature_names]
            out_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(shap_npz, shap_values=shap_vals, outputs=outputs, feature_names=np.array(feature_names, dtype=object))
            df_summary = pd.DataFrame({'feature': feature_names, 'mean_abs_shap': np.mean(np.abs(shap_vals), axis=0)})
            df_summary.sort_values('mean_abs_shap', ascending=False, inplace=True)
            df_summary.to_csv(shap_csv, index=False)
            st.success(f'Saved {shap_npz.name} and {shap_csv.name}')
    if (load_btn or shap_npz.exists()) and shap_npz.exists() and shap_csv.exists():
        import numpy as np
        import pandas as pd
        import matplotlib.pyplot as plt
        from envs.ev_depot_env import EVDepotEnv
        from analysis.visualize_explain import compute_slot_attention
        data = np.load(shap_npz, allow_pickle=True)
        shap_values = data['shap_values']
        feature_names = data['feature_names'].astype(object).tolist()
        df_summary = pd.read_csv(shap_csv)
        st.subheader('Top Feature Contributions')
        top_k = st.slider('Top K features', min_value=10, max_value=50, value=25, step=5)
        df_top = df_summary.head(top_k)
        fig, ax = plt.subplots(figsize=(10, max(4, top_k * 0.3)))
        ax.barh(df_top['feature'][::-1], df_top['mean_abs_shap'][::-1])
        ax.set_xlabel('Mean |SHAP|')
        ax.set_title('Top Feature Contributions')
        st.pyplot(fig, clear_figure=True)
        st.subheader('Proxy Attention across Vehicle Slots')
        env_tmp = EVDepotEnv()
        abs_mean = np.mean(np.abs(shap_values), axis=0)
        slot_weights = compute_slot_attention(abs_mean, env_tmp)
        fig2, ax2 = plt.subplots(figsize=(8, 4))
        ax2.bar(np.arange(len(slot_weights)), slot_weights)
        ax2.set_xlabel('Vehicle slot index')
        ax2.set_ylabel('Sum |SHAP| over slot features')
        ax2.set_title('Proxy Attention over Vehicle Slots')
        st.pyplot(fig2, clear_figure=True)
        st.caption('Tip: Recompute SHAP with different slots/samples to compare patterns.')
    elif load_btn:
        st.info('No SHAP outputs found. Click Compute SHAP first.')

def render_economics():
    st.title('💰 Economic Analysis (1-year ROI)')
    baseline_choice = st.selectbox('Baseline', options=['FIFO', 'EDF', 'Custom model path'], index=0)
    target_choice = st.selectbox('Target', options=['SAC', 'PPO', 'TD3', 'Custom model path'], index=0)
    custom_baseline = st.text_input('Baseline model path (.zip)', value='', help="Used if Baseline is 'Custom model path'")
    custom_target = st.text_input('Target model path (.zip)', value='', help="Used if Target is 'Custom model path'")
    episodes = st.number_input('Evaluation episodes (days)', min_value=10, max_value=200, value=20, step=10)
    capex = st.number_input('CapEx (USD)', min_value=0.0, value=25000.0, step=1000.0, format='%.2f')
    annual_maint = st.number_input('Annual maintenance (USD)', min_value=0.0, value=1000.0, step=500.0, format='%.2f')
    stochastic = st.checkbox('Use stochastic arrivals', value=False)

    def resolve_name(choice: str, custom: str) -> str:
        if choice.lower().startswith('custom'):
            return custom.strip()
        return choice
    baseline_id = resolve_name(baseline_choice, custom_baseline)
    target_id = resolve_name(target_choice, custom_target)
    if st.button('Compute ROI', type='primary'):
        with st.spinner('Evaluating policies and computing ROI...'):
            from analysis.economic_roi import _make_policy, _rollouts_cost, compute_roi
            from envs.ev_depot_env import EVDepotEnv
            if not baseline_id:
                st.warning('Baseline not specified.')
                return
            if not target_id:
                st.warning('Target not specified.')
                return
            env = EVDepotEnv(stochastic_arrivals=stochastic, arrival_rates_path='data/processed/arrival_rates.parquet')
            try:
                baseline_policy = _make_policy(baseline_id, env)
                base_stats = _rollouts_cost(baseline_policy, env, n_episodes=int(episodes))
            except Exception as e:
                st.error(f'Failed to evaluate baseline: {e}')
                return
            try:
                target_policy = _make_policy(target_id, env)
                tgt_stats = _rollouts_cost(target_policy, env, n_episodes=int(episodes))
            except Exception as e:
                st.error(f'Failed to evaluate target: {e}')
                return
            res = compute_roi(baseline_cost_per_day=base_stats.mean_daily_cost_usd, target_cost_per_day=tgt_stats.mean_daily_cost_usd, capex_usd=float(capex), annual_maintenance_usd=float(annual_maint))
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric('Baseline daily cost', f'${base_stats.mean_daily_cost_usd:.2f}')
                st.metric('Target daily cost', f'${tgt_stats.mean_daily_cost_usd:.2f}')
            with col2:
                st.metric('Annual baseline cost', f"${res['annual_baseline_cost_usd']:.0f}")
                st.metric('Annual target cost', f"${res['annual_target_cost_usd']:.0f}")
            with col3:
                st.metric('Annual savings', f"${res['annual_savings_usd']:.0f}")
                st.metric('ROI', f"{res['roi'] * 100:.1f}%")
            st.subheader('Payback Period')
            st.write(f"Estimated payback: **{res['payback_years']:.2f} years**")
if __name__ == '__main__':
    main()