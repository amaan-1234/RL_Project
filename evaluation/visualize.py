import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from typing import Optional

def plot_kpi_comparison(results_df: pd.DataFrame, save_path: Optional[str]=None) -> go.Figure:
    policies = results_df['policy'].values
    kpis = {'Peak Power (kW)': ('peak_kw_mean', 'peak_kw_std'), 'Total Cost ($)': ('total_cost_usd_mean', 'total_cost_usd_std'), 'Unmet Energy (kWh)': ('unmet_kwh_mean', 'unmet_kwh_std')}
    fig = go.Figure()
    x_pos = np.arange(len(policies))
    width = 0.25
    colors = px.colors.qualitative.Set3[:len(kpis)]
    for idx, (kpi_name, (mean_col, std_col)) in enumerate(kpis.items()):
        means = results_df[mean_col].values
        stds = results_df[std_col].values if std_col in results_df.columns else np.zeros(len(means))
        fig.add_trace(go.Bar(name=kpi_name, x=x_pos + idx * width, y=means, error_y=dict(type='data', array=stds), marker_color=colors[idx]))
    fig.update_layout(title='Policy Comparison: Key Performance Indicators', xaxis=dict(tickmode='array', tickvals=x_pos + width * (len(kpis) - 1) / 2, ticktext=policies), yaxis_title='Value', barmode='group', height=500, template='plotly_white')
    if save_path:
        fig.write_html(save_path)
    return fig

def plot_cost_breakdown(results_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure(data=[go.Bar(x=results_df['policy'], y=results_df['total_cost_usd_mean'], error_y=dict(type='data', array=results_df.get('total_cost_usd_std', 0)), marker_color='steelblue')])
    fig.update_layout(title='Total Energy Cost by Policy', xaxis_title='Policy', yaxis_title='Cost ($)', template='plotly_white', height=400)
    return fig

def plot_training_curves(log_dir: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[], y=[], mode='lines', name='Episode Reward'))
    fig.update_layout(title='Training Progress', xaxis_title='Episode', yaxis_title='Reward', template='plotly_white')
    return fig

def create_results_table(results_df: pd.DataFrame) -> pd.DataFrame:
    display_cols = ['policy']
    for col in results_df.columns:
        if col.endswith('_str') and (not col.startswith('policy')):
            display_cols.append(col)
    display_df = results_df[display_cols].copy()
    rename_map = {col: col.replace('_str', '').replace('_', ' ').title() for col in display_df.columns if col != 'policy'}
    display_df = display_df.rename(columns=rename_map)
    return display_df