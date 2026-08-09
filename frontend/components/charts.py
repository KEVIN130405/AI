"""
Visualization components for Streamlit dashboard
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from typing import Optional, List, Dict
import logging
from utils.helpers import logger

logger = logging.getLogger(__name__)


def plot_forecast_chart(historical_df: pd.DataFrame,
                        forecast_df: pd.DataFrame,
                        date_column: str = "date",
                        case_column: str = "cases") -> go.Figure:
    """
    Plot forecast chart with historical and predicted data
    
    Args:
        historical_df: Historical case data
        forecast_df: Forecasted case data
        date_column: Name of date column
        case_column: Name of case count column
    
    Returns:
        Plotly figure
    """
    fig = go.Figure()
    
    # Historical data
    if date_column in historical_df.columns and case_column in historical_df.columns:
        historical_df = historical_df.sort_values(date_column)
        fig.add_trace(go.Scatter(
            x=historical_df[date_column],
            y=historical_df[case_column],
            mode="lines+markers",
            name="Historical",
            line=dict(color="blue", width=2)
        ))
    
    # Forecast data
    if "date" in forecast_df.columns and "forecasted_cases" in forecast_df.columns:
        forecast_df = forecast_df.sort_values("date")
        fig.add_trace(go.Scatter(
            x=forecast_df["date"],
            y=forecast_df["forecasted_cases"],
            mode="lines+markers",
            name="Forecast",
            line=dict(color="red", width=2, dash="dash")
        ))
    
    fig.update_layout(
        title="Epidemic Case Forecast",
        xaxis_title="Date",
        yaxis_title="Cases",
        hovermode="x unified",
        template="plotly_white"
    )
    
    return fig


def plot_risk_trends(trends_df: pd.DataFrame,
                    date_column: str = "date",
                    risk_column: str = "avg_risk") -> go.Figure:
    """
    Plot risk score trends over time
    
    Args:
        trends_df: DataFrame with risk trends
        date_column: Name of date column
        risk_column: Name of risk score column
    
    Returns:
        Plotly figure
    """
    if date_column not in trends_df.columns or risk_column not in trends_df.columns:
        fig = go.Figure()
        fig.add_annotation(text="No data available", showarrow=False)
        return fig
    
    trends_df = trends_df.sort_values(date_column)
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=trends_df[date_column],
        y=trends_df[risk_column],
        mode="lines+markers",
        name="Risk Score",
        line=dict(color="orange", width=2),
        fill="tozeroy",
        fillcolor="rgba(255, 165, 0, 0.2)"
    ))
    
    # Add risk threshold lines
    fig.add_hline(y=0.3, line_dash="dash", line_color="green", 
                  annotation_text="Low Risk Threshold")
    fig.add_hline(y=0.7, line_dash="dash", line_color="red",
                  annotation_text="High Risk Threshold")
    
    fig.update_layout(
        title="Risk Score Trends",
        xaxis_title="Date",
        yaxis_title="Risk Score",
        hovermode="x unified",
        template="plotly_white",
        yaxis=dict(range=[0, 1])
    )
    
    return fig


def plot_risk_distribution(df: pd.DataFrame,
                          risk_column: str = "risk_score") -> go.Figure:
    """
    Plot distribution of risk scores
    
    Args:
        df: Input DataFrame
        risk_column: Name of risk score column
    
    Returns:
        Plotly figure
    """
    if risk_column not in df.columns:
        fig = go.Figure()
        fig.add_annotation(text="No risk data available", showarrow=False)
        return fig
    
    fig = go.Figure()
    
    fig.add_trace(go.Histogram(
        x=df[risk_column],
        nbinsx=30,
        name="Risk Score Distribution",
        marker_color="steelblue"
    ))
    
    fig.update_layout(
        title="Risk Score Distribution",
        xaxis_title="Risk Score",
        yaxis_title="Frequency",
        template="plotly_white"
    )
    
    return fig


def plot_hotspot_analysis(hotspot_df: pd.DataFrame) -> go.Figure:
    """
    Plot hotspot cluster analysis
    
    Args:
        hotspot_df: DataFrame with hotspot cluster data
    
    Returns:
        Plotly figure
    """
    if "cluster_label" not in hotspot_df.columns:
        fig = go.Figure()
        fig.add_annotation(text="No hotspot data available", showarrow=False)
        return fig
    
    # Filter hotspots (exclude noise)
    hotspots = hotspot_df[hotspot_df["cluster_label"] != -1].copy()
    
    if len(hotspots) == 0:
        fig = go.Figure()
        fig.add_annotation(text="No hotspots detected", showarrow=False)
        return fig
    
    # Aggregate by cluster
    cluster_stats = hotspots.groupby("cluster_label").agg({
        "cases": "sum" if "cases" in hotspots.columns else "count",
        "severity_score": "mean" if "severity_score" in hotspots.columns else lambda x: 0.5
    }).reset_index()
    
    cluster_stats.columns = ["cluster", "total_cases", "severity"]
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        x=cluster_stats["cluster"],
        y=cluster_stats["total_cases"],
        marker=dict(
            color=cluster_stats["severity"],
            colorscale="Reds",
            showscale=True,
            colorbar=dict(title="Severity")
        ),
        name="Total Cases"
    ))
    
    fig.update_layout(
        title="Hotspot Cluster Analysis",
        xaxis_title="Cluster ID",
        yaxis_title="Total Cases",
        template="plotly_white"
    )
    
    return fig


def plot_geographic_risk_map(df: pd.DataFrame,
                            lat_col: str = "latitude",
                            lon_col: str = "longitude",
                            risk_col: str = "risk_score") -> go.Figure:
    """
    Plot geographic risk map using scatter plot
    
    Args:
        df: DataFrame with coordinates and risk scores
        lat_col: Latitude column name
        lon_col: Longitude column name
        risk_col: Risk score column name
    
    Returns:
        Plotly figure
    """
    if not all(col in df.columns for col in [lat_col, lon_col, risk_col]):
        fig = go.Figure()
        fig.add_annotation(text="Missing required columns", showarrow=False)
        return fig
    
    # Sample if too many points
    if len(df) > 5000:
        df = df.sample(n=5000, random_state=42)
    
    fig = go.Figure()
    
    fig.add_trace(go.Scattergeo(
        lat=df[lat_col],
        lon=df[lon_col],
        mode="markers",
        marker=dict(
            size=8,
            color=df[risk_col],
            colorscale="Reds",
            showscale=True,
            colorbar=dict(title="Risk Score"),
            line=dict(width=0.5, color="white")
        ),
        text=df[risk_col].round(3),
        name="Risk Zones"
    ))
    
    fig.update_layout(
        title="Geographic Risk Distribution",
        geo=dict(
            projection_type="natural earth",
            showland=True,
            landcolor="rgb(243, 243, 243)",
            coastlinecolor="rgb(204, 204, 204)"
        ),
        template="plotly_white"
    )
    
    return fig


def plot_model_performance_metrics(metrics: Dict[str, float],
                                  model_type: str = "forecasting") -> go.Figure:
    """
    Plot model performance metrics
    
    Args:
        metrics: Dictionary of metric names and values
        model_type: Type of model (forecasting, classification, clustering)
    
    Returns:
        Plotly figure
    """
    if not metrics:
        fig = go.Figure()
        fig.add_annotation(text="No metrics available", showarrow=False)
        return fig
    
    metric_names = list(metrics.keys())
    metric_values = list(metrics.values())
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        x=metric_names,
        y=metric_values,
        marker_color="steelblue",
        text=[f"{v:.3f}" for v in metric_values],
        textposition="outside"
    ))
    
    fig.update_layout(
        title=f"{model_type.title()} Model Performance",
        xaxis_title="Metric",
        yaxis_title="Value",
        template="plotly_white"
    )
    
    return fig


def plot_confusion_matrix(cm: np.ndarray, class_names: List[str]) -> go.Figure:
    """
    Plot confusion matrix
    
    Args:
        cm: Confusion matrix array
        class_names: List of class names
    
    Returns:
        Plotly figure
    """
    fig = go.Figure(data=go.Heatmap(
        z=cm,
        x=class_names,
        y=class_names,
        colorscale="Blues",
        text=cm,
        texttemplate="%{text}",
        textfont={"size": 12},
        colorbar=dict(title="Count")
    ))
    
    fig.update_layout(
        title="Confusion Matrix",
        xaxis_title="Predicted",
        yaxis_title="Actual",
        template="plotly_white"
    )
    
    return fig

