"""
Streamlit dashboard main components
"""

import streamlit as st
import pandas as pd
import numpy as np
from typing import Optional, Dict
import logging
from utils.config import DISEASES, STREAMLIT_CONFIG
from utils.helpers import logger

logger = logging.getLogger(__name__)


@st.cache_data
def load_data(disease: str):
    """Cached data loading function"""
    from backend.data_loader import DataLoader
    from backend.preprocessor import DataPreprocessor
    from backend.feature_engineer import FeatureEngineer
    from backend.risk_scorer import RiskScorer
    from backend.hotspot_detector import HotspotDetector
    
    # Load data
    loader = DataLoader(disease)
    epidemic_df = loader.load_epidemic_data()
    weather_df = loader.load_weather_data()
    population_df = loader.load_population_data()
    
    # Preprocess
    preprocessor = DataPreprocessor()
    epidemic_df = preprocessor.clean_epidemic_data(epidemic_df)
    epidemic_df = preprocessor.merge_datasets(epidemic_df, weather_df, population_df)
    
    # Feature engineering
    engineer = FeatureEngineer()
    epidemic_df = engineer.engineer_all_features(epidemic_df)
    
    # Risk scoring
    scorer = RiskScorer()
    epidemic_df = scorer.calculate_risk_score(epidemic_df)
    
    # Hotspot detection
    detector = HotspotDetector(disease)
    epidemic_df = detector.detect_hotspots(epidemic_df)
    epidemic_df = detector.calculate_cluster_severity(epidemic_df)
    
    return epidemic_df


def render_header():
    """Render dashboard header"""
    st.title("🦠 Epidemic Prediction System")
    st.markdown("AI-Driven Early Warning & Geospatial Outbreak Prediction")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        disease = st.selectbox(
            "Select Disease",
            options=list(DISEASES.keys()),
            format_func=lambda x: DISEASES[x]["name"]
        )
    
    with col2:
        date_range = st.date_input(
            "Date Range",
            value=None,
            key="date_range"
        )
    
    with col3:
        if st.button("🔄 Refresh Data"):
            st.cache_data.clear()
            st.rerun()
    
    return disease, date_range


def render_key_metrics(df: pd.DataFrame):
    """Render key metrics cards"""
    st.subheader("📊 Key Metrics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    # Total cases
    total_cases = df["cases"].sum() if "cases" in df.columns else 0
    with col1:
        st.metric("Total Cases", f"{total_cases:,.0f}")
    
    # Active cases (latest date)
    if "date" in df.columns:
        latest_date = df["date"].max()
        active_cases = df[df["date"] == latest_date]["cases"].sum() if "cases" in df.columns else 0
    else:
        active_cases = 0
    with col2:
        st.metric("Active Cases", f"{active_cases:,.0f}")
    
    # Risk zones
    if "risk_class" in df.columns:
        high_risk = (df["risk_class"] == 2).sum()
        medium_risk = (df["risk_class"] == 1).sum()
        low_risk = (df["risk_class"] == 0).sum()
    else:
        high_risk = medium_risk = low_risk = 0
    with col3:
        st.metric("High Risk Zones", f"{high_risk}")
    
    # Active alerts
    from backend.alert_system import AlertSystem
    alert_system = AlertSystem()
    alert_summary = alert_system.get_alert_summary()
    with col4:
        st.metric("Active Alerts", f"{alert_summary['total']}")


def render_forecast_chart(df: pd.DataFrame, forecast_model):
    """Render forecast chart"""
    st.subheader("📈 Case Forecast")
    
    try:
        # Get latest sequence for forecasting
        if "date" in df.columns and "cases" in df.columns:
            df_sorted = df.sort_values("date")
            latest_cases = df_sorted["cases"].tail(14).values
            
            if len(latest_cases) >= 14 and forecast_model.is_trained:
                forecast_df = forecast_model.forecast_future(
                    latest_cases,
                    days_ahead=7
                )
                
                from frontend.components.charts import plot_forecast_chart
                fig = plot_forecast_chart(df_sorted, forecast_df)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Model not trained. Please train the model first.")
        else:
            st.warning("Missing date or cases column for forecasting")
    except Exception as e:
        st.error(f"Error generating forecast: {e}")


def render_risk_map(df: pd.DataFrame):
    """Render risk map"""
    st.subheader("🗺️ Risk Map")
    
    try:
        from frontend.components.map_viewer import MapViewer
        
        map_viewer = MapViewer()
        map_viewer.create_interactive_map(df)
        
        # Display map
        if map_viewer.map:
            # Render Folium map as HTML
            map_html = map_viewer.map._repr_html_()
            st.components.v1.html(map_html, height=600, scrolling=True)
        else:
            st.warning("Map could not be generated")
    except Exception as e:
        st.error(f"Error generating map: {e}")


def render_hotspot_analysis(df: pd.DataFrame):
    """Render hotspot analysis"""
    st.subheader("🔥 Hotspot Analysis")
    
    try:
        from frontend.components.charts import plot_hotspot_analysis
        fig = plot_hotspot_analysis(df)
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.error(f"Error generating hotspot analysis: {e}")


def render_alert_panel(df: pd.DataFrame):
    """Render alert panel"""
    st.subheader("🚨 Early Warning Alerts")
    
    from backend.alert_system import AlertSystem
    alert_system = AlertSystem()
    
    # Generate new alerts
    alerts = alert_system.generate_alerts(df, save=True)
    
    # Get active alerts
    active_alerts = alert_system.get_active_alerts()
    
    if active_alerts:
        for alert in active_alerts[:10]:  # Show top 10
            severity_color = {
                "critical": "🔴",
                "warning": "🟠",
                "info": "🔵"
            }
            
            with st.container():
                st.markdown(f"""
                {severity_color.get(alert.severity, "⚪")} **{alert.severity.upper()}**: {alert.message}
                - Location: {alert.location}
                - Risk Score: {alert.risk_score:.3f}
                - Time: {alert.timestamp.strftime('%Y-%m-%d %H:%M')}
                """)
                st.divider()
    else:
        st.success("No active alerts")


def render_risk_trends(df: pd.DataFrame):
    """Render risk trends"""
    st.subheader("📉 Risk Trends")
    
    try:
        from backend.risk_scorer import RiskScorer
        scorer = RiskScorer()
        trends = scorer.get_risk_trends(df)
        
        if not trends.empty:
            from frontend.components.charts import plot_risk_trends
            fig = plot_risk_trends(trends)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No trend data available")
    except Exception as e:
        st.error(f"Error generating risk trends: {e}")


def render_model_performance():
    """Render model performance metrics"""
    st.subheader("🎯 Model Performance")
    
    # Placeholder for model evaluation metrics
    st.info("Model performance metrics will be displayed here after training")
    
    # Add tabs for different model types
    tab1, tab2, tab3 = st.tabs(["Forecasting", "Classification", "Clustering"])
    
    with tab1:
        st.write("LSTM Forecasting Metrics")
        st.write("RMSE, MAE, MAPE will be shown here")
    
    with tab2:
        st.write("XGBoost Classification Metrics")
        st.write("Accuracy, Precision, Recall, F1 will be shown here")
    
    with tab3:
        st.write("DBSCAN Clustering Metrics")
        st.write("Silhouette Score, Cluster Count will be shown here")

