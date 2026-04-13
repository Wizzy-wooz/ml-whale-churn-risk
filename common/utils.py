import yaml
import logging
import pickle
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import os
from pathlib import Path
from typing import Union, Optional, Any
from catboost import CatBoostRegressor, CatBoostClassifier, CatBoost
from sklearn.base import BaseEstimator
import plotly.graph_objects as go

def _resolve_default_config_path() -> Path:
    """
    Resolve the configuration file path for both local and container runs.
    Priority order:
    1) CONFIG_PATH env var
    2) Docker bind mount path: /config/config.yaml
    3) Bundled image path: /app/config/config.yaml
    4) Current working directory: ./config/config.yaml
    5) Repository-relative path from common/: ../config/config.yaml
    """
    candidates = []

    env_path = os.environ.get("CONFIG_PATH")
    if env_path:
        candidates.append(Path(env_path))

    candidates.extend([
        Path("/config/config.yaml"),
        Path("/app/config/config.yaml"),
        Path.cwd() / "config" / "config.yaml",
        Path(__file__).resolve().parents[1] / "config" / "config.yaml",
    ])

    checked = []
    seen = set()
    for candidate in candidates:
        candidate = Path(candidate)
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        checked.append(candidate)
        try:
            if candidate.exists():
                # Explicitly probe readability to bypass unreadable mounts.
                with candidate.open("r"):
                    pass
                return candidate
        except PermissionError:
            continue

    searched = ", ".join(str(path) for path in checked)
    raise FileNotFoundError(f"Could not find a readable config file. Checked: {searched}")


def read_config(path: Optional[Union[str, Path]] = None) -> dict:
    """
    Reads a YAML configuration file and returns it as a dictionary.

    Parameters:
    ----------
    path : str, Path, or None
        Path to the YAML file. If None, a default path is resolved.

    Returns:
    -------
    dict
        Parsed YAML content as a dictionary.
    """
    path = _resolve_default_config_path() if path is None else Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r") as f:
        return yaml.safe_load(f)


def setup_logger(name: str = __name__, log_file: Optional[str] = None, level: int = logging.INFO) -> logging.Logger:
    """
    Set up a logger with optional file output and standard formatting.

    Args:
        name (str): Logger name, typically __name__.
        log_file (Optional[str]): If provided, logs will also be written to this file.
        level (int): Logging level (e.g., logging.INFO, logging.DEBUG).

    Returns:
        logging.Logger: Configured logger instance.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

    # Console handler
    if not logger.handlers:
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

        if log_file:
            file_handler = logging.FileHandler(log_file)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

    return logger


def _resolve_actual_col(actual_df: pd.DataFrame, preferred_col: Optional[str] = None) -> str:
    if preferred_col and preferred_col in actual_df.columns:
        return preferred_col
    for candidate in ["churn_risk_7d", "target"]:
        if candidate in actual_df.columns:
            return candidate
    raise ValueError("Could not find an actual target column in dataframe.")


def _aggregate_series_by_datetime(df: pd.DataFrame, value_columns: list[str]) -> pd.DataFrame:
    if df is None or df.empty or "datetime" not in df.columns:
        return pd.DataFrame(columns=["datetime", *value_columns])

    existing_cols = [col for col in value_columns if col in df.columns]
    if not existing_cols:
        return pd.DataFrame(columns=["datetime", *value_columns])

    frame = df[["datetime", *existing_cols]].copy()
    frame["datetime"] = pd.to_datetime(frame["datetime"])
    grouped = (
        frame
        .groupby("datetime", as_index=False)[existing_cols]
        .mean(numeric_only=True)
        .sort_values("datetime")
        .reset_index(drop=True)
    )
    return grouped


def plot_predictions_vs_actual(predictions_df: pd.DataFrame, actual_df: pd.DataFrame,
                              save_path: str = "inference_results.png",
                              actual_col: Optional[str] = None) -> None:
    """
    Plot comparison of predicted vs actual target values.
    Merges on datetime and shows RMSE in the title. X-axis is formatted for readability.
    """
    # Merge datasets on datetime
    actual_col = _resolve_actual_col(actual_df, actual_col)
    predictions_df = _aggregate_series_by_datetime(predictions_df, ["prediction"])
    actual_df = _aggregate_series_by_datetime(actual_df, [actual_col])
    merged = pd.merge(
        predictions_df[['datetime', 'prediction']],
        actual_df[['datetime', actual_col]],
        on='datetime',
        how='inner'
    )
    if merged.empty:
        print("No matching timestamps found between predictions and actual data")
        return

    metrics = calculate_prediction_metrics(predictions_df, actual_df, actual_col=actual_col)
    rmse_text = f" (RMSE: {metrics['rmse']:.2f})" if metrics['rmse'] is not None else ""

    plt.figure(figsize=(14, 6))
    plt.plot(merged['datetime'], merged[actual_col], label='Actual', color='blue', marker='o', markersize=4)
    plt.plot(merged['datetime'], merged['prediction'], label='Predicted', color='red', marker='s', markersize=4)
    plt.title(f'Predicted vs Actual{rmse_text}', fontsize=16, fontweight='bold')
    plt.xlabel('Time', fontsize=13)
    plt.ylabel('Value', fontsize=13)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)

    # Format x-axis for readability
    ax = plt.gca()
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=10))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H:%M'))
    plt.xticks(rotation=30, ha='right')
    plt.subplots_adjust(bottom=0.22)  # More space for labels

    plt.tight_layout()
    plt.show()


def calculate_prediction_metrics(
    predictions_df: pd.DataFrame,
    actual_df: pd.DataFrame,
    actual_col: Optional[str] = None
) -> dict:
    """
    Calculate prediction metrics (RMSE, MAE) for comparing predictions vs actual values.
    
    Args:
        predictions_df (pd.DataFrame): DataFrame with 'datetime' and 'prediction' columns
        actual_df (pd.DataFrame): DataFrame with 'datetime' and an actual target column
        
    Returns:
        dict: Dictionary containing metrics
    """
    # Merge for comparison
    actual_col = _resolve_actual_col(actual_df, actual_col)
    predictions_df = _aggregate_series_by_datetime(predictions_df, ["prediction"])
    actual_df = _aggregate_series_by_datetime(actual_df, [actual_col])
    merged = pd.merge(
        predictions_df[['datetime', 'prediction']],
        actual_df[['datetime', actual_col]],
        on='datetime',
        how='inner'
    )
    
    if merged.empty:
        return {
            'rmse': None,
            'mae': None,
            'num_predictions': 0,
            'num_actual': 0
        }
    
    mse = ((merged['prediction'] - merged[actual_col]) ** 2).mean()
    rmse = mse ** 0.5  # Calculate RMSE from MSE
    mae = abs(merged['prediction'] - merged[actual_col]).mean()
    
    return {
        'rmse': rmse,
        'mae': mae,
        'num_predictions': len(predictions_df),
        'num_actual': len(actual_df),
        'num_matched': len(merged)
    }


def save_model(model: Any, base_path: str) -> None:
    """
    Save model as .cbm if CatBoost, .pkl if sklearn.

    Args:
        model: Trained model.
        base_path: File path without extension.
    """
    path = Path(base_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(model, (CatBoostRegressor, CatBoostClassifier, CatBoost)):
        model.save_model(path.with_suffix(".cbm"))
        print(f"Saved CatBoost model to {path.with_suffix('.cbm')}")
    elif isinstance(model, BaseEstimator):
        with open(path.with_suffix(".pkl"), "wb") as f:
            pickle.dump(model, f)
        print(f"Saved sklearn model to {path.with_suffix('.pkl')}")
    else:
        raise ValueError(f"Unsupported model type: {type(model)}")


def load_model(base_path: str, task_type: str = "regression") -> Any:
    """
    Load model by checking both .cbm and .pkl variants.

    Args:
        base_path: File path without extension.

    Returns:
        Loaded model.
    """
    path = Path(base_path)

    cbm_path = path.with_suffix(".cbm")
    pkl_path = path.with_suffix(".pkl")

    # Load CatBoost model if the model in cbm format
    if cbm_path.exists():
        task_type = task_type.lower()
        if task_type == "classification":
            model = CatBoostClassifier()
        elif task_type == "regression":
            model = CatBoostRegressor()
        else:
            model = CatBoost()
        model.load_model(str(cbm_path))
        return model

    # Load the model if it's in pickle format
    elif pkl_path.exists():
        with open(pkl_path, "rb") as f:
            model = pickle.load(f)
        return model

    else:
        raise FileNotFoundError(f"Neither {cbm_path} nor {pkl_path} found.")


def make_prediction_figures(
    df_prod: pd.DataFrame,
    df_pred: pd.DataFrame,
    parameters,
    config,
    lookback_hours,
    shared_xrange
):
    parameters = parameters or []
    target_col = config.get('training', {}).get('target_params', {}).get('target_column', 'churn_risk_7d')
    target_col = _resolve_actual_col(df_prod, target_col)
    valid_parameters = [param for param in parameters if param in df_prod.columns]
    prod_plot_columns = [target_col, *valid_parameters]
    df_prod_plot = _aggregate_series_by_datetime(df_prod, prod_plot_columns)
    df_pred_plot = _aggregate_series_by_datetime(df_pred, ["prediction"]) if df_pred is not None else None
    actual_series_label = config.get('ui', {}).get('actual_series_label', 'Actual')
    predicted_series_label = config.get('ui', {}).get('predicted_series_label', 'Predicted')
    step_delta = pd.Timedelta(config.get('pipeline_runner', {}).get('time_increment', '1h'))

    # Handle missing or empty predictions
    if df_pred_plot is None or df_pred_plot.empty:
        max_time = df_prod_plot['datetime'].max()
        min_time = max_time - pd.Timedelta(hours=lookback_hours)
        df_prod_plot = df_prod_plot[
            (df_prod_plot['datetime'] >= min_time) & (df_prod_plot['datetime'] <= max_time)
        ]
        fig1 = go.Figure()
        fig2 = go.Figure()
        fig1.add_trace(go.Scattergl(
            x=df_prod_plot['datetime'],
            y=df_prod_plot[target_col],
            name=actual_series_label,
            mode='lines+markers',
            line=dict(color='#F08080', width=2),
            marker=dict(symbol='x', size=6)
        ))
        for param in valid_parameters:
            fig2.add_trace(go.Scattergl(
                x=df_prod_plot['datetime'],
                y=df_prod_plot[param],
                name=param,
                mode='lines'
            ))
        for fig in [fig1, fig2]:
            fig.update_layout(
                template='plotly_white',
                margin=dict(l=40, r=40, t=40, b=20),
                height=330,
                showlegend=True,
                xaxis_title="Time",
                yaxis_title="Value",
                legend=dict(
                    orientation='h',
                    yanchor='bottom',
                    y=1.02,
                    xanchor='center',
                    x=0.5
                ),
                xaxis=dict(
                    title_font=dict(color=config['ui']['axis_font_color']),
                    tickfont=dict(color=config['ui']['axis_font_color'])
                ),
                yaxis=dict(
                    title_font=dict(color=config['ui']['axis_font_color']),
                    tickfont=dict(color=config['ui']['axis_font_color'])
                ),
                plot_bgcolor='#fff',
                paper_bgcolor='#fff'
            )
        prod_max_time = df_prod_plot['datetime'].max()
        for fig in [fig1, fig2]:
            fig.add_vline(
                x=prod_max_time,
                line_width=3,
                line_dash="dash",
                line_color="lightgrey"
            )
        pred_max_time = prod_max_time + (step_delta * 2)
        if shared_xrange and len(shared_xrange) == 2:
            fig1.update_xaxes(range=shared_xrange)
            fig2.update_xaxes(range=shared_xrange)
        else:
            fig1.update_xaxes(range=[min_time, pred_max_time])
            fig2.update_xaxes(range=[min_time, pred_max_time])
        return fig1, fig2

    # If predictions exist, plot both
    max_time = max(df_pred_plot['datetime'].max(), df_prod_plot['datetime'].max())
    min_time = max_time - pd.Timedelta(hours=lookback_hours)
    df_pred_plot = df_pred_plot[
        (df_pred_plot['datetime'] >= min_time) & (df_pred_plot['datetime'] <= max_time)
    ]
    df_prod_plot = df_prod_plot[
        (df_prod_plot['datetime'] >= min_time) & (df_prod_plot['datetime'] <= max_time)
    ]
    merged = pd.merge(
        df_pred_plot[['datetime', 'prediction']],
        df_prod_plot[['datetime', target_col]],
        on='datetime',
        how='outer'
    )
    fig1 = go.Figure()
    fig2 = go.Figure()
    fig1.add_trace(go.Scattergl(
        x=merged['datetime'],
        y=merged[target_col],
        name=actual_series_label,
        mode='lines+markers',
        line=dict(color='#F08080', width=2),
        marker=dict(symbol='x', size=6)
    ))
    fig1.add_trace(go.Scattergl(
        x=merged['datetime'],
        y=merged['prediction'],
        name=predicted_series_label,
        mode='lines+markers',
        line=dict(color='#1E8449', width=2),
        marker=dict(symbol='circle', size=8)
    ))
    for param in valid_parameters:
        fig2.add_trace(go.Scattergl(
            x=df_prod_plot['datetime'],
            y=df_prod_plot[param],
            name=param,
            mode='lines'
        ))
    for fig in [fig1, fig2]:
        fig.update_layout(
            template='plotly_white',
            margin=dict(l=40, r=40, t=40, b=20),
            height=330,
            showlegend=True,
            xaxis_title="Time",
            yaxis_title="Value",
            legend=dict(
                orientation='h',
                yanchor='bottom',
                y=1.02,
                xanchor='center',
                x=0.5
            ),
            xaxis=dict(
                title_font=dict(color=config['ui']['axis_font_color']),
                tickfont=dict(color=config['ui']['axis_font_color'])
            ),
            yaxis=dict(
                title_font=dict(color=config['ui']['axis_font_color']),
                tickfont=dict(color=config['ui']['axis_font_color'])
            ),
            plot_bgcolor='#fff',
            paper_bgcolor='#fff'
        )
    prod_max_time = df_prod_plot['datetime'].max()
    for fig in [fig1, fig2]:
        fig.add_vline(
            x=prod_max_time,
            line_width=3,
            line_dash="dash",
            line_color="lightgrey"
        )
    pred_max_time = df_pred_plot['datetime'].max() + (step_delta * 2)
    if shared_xrange and len(shared_xrange) == 2:
        fig1.update_xaxes(range=shared_xrange)
        fig2.update_xaxes(range=shared_xrange)
    else:
        fig1.update_xaxes(range=[min_time, pred_max_time])
        fig2.update_xaxes(range=[min_time, pred_max_time])
    return fig1, fig2
