"""
Main Streamlit application entry point
"""

import streamlit as st
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.config import STREAMLIT_CONFIG
from frontend.dashboard import (
    render_header,
    render_key_metrics,
    render_forecast_chart,
    render_risk_map,
    render_hotspot_analysis,
    render_alert_panel,
    render_risk_trends,
    render_model_performance,
    load_data
)

# Configure Streamlit page
st.set_page_config(
    page_title=STREAMLIT_CONFIG["page_title"],
    page_icon=STREAMLIT_CONFIG["page_icon"],
    layout=STREAMLIT_CONFIG["layout"],
    initial_sidebar_state=STREAMLIT_CONFIG["initial_sidebar_state"]
)

def main():
    """Main application function"""
    # Render header and get selections
    disease, date_range = render_header()
    
    # Load data
    try:
        with st.spinner("Loading data..."):
            df = load_data(disease)
        
        if df.empty:
            st.error("No data available. Please check data files.")
            return
        
        # Render key metrics
        render_key_metrics(df)
        
        st.divider()
        
        # Main content in tabs
        tab1, tab2, tab3, tab4 = st.tabs([
            "📊 Overview",
            "🗺️ Maps & Hotspots",
            "🚨 Alerts",
            "📈 Trends"
        ])
        
        with tab1:
            # Forecast chart
            try:
                from backend.forecast_model import ForecastModel
                forecast_model = ForecastModel(disease)
                # Try to load model if exists
                try:
                    forecast_model.load()
                except:
                    pass
                
                render_forecast_chart(df, forecast_model)
            except Exception as e:
                st.warning(f"Forecast not available: {e}")
            
            st.divider()
            
            # Risk distribution
            try:
                from frontend.components.charts import plot_risk_distribution
                if "risk_score" in df.columns:
                    fig = plot_risk_distribution(df)
                    st.plotly_chart(fig, use_container_width=True)
            except Exception as e:
                st.warning(f"Risk distribution not available: {e}")
        
        with tab2:
            # Risk map
            render_risk_map(df)
            
            st.divider()
            
            # Hotspot analysis
            render_hotspot_analysis(df)
        
        with tab3:
            # Alert panel
            render_alert_panel(df)
        
        with tab4:
            # Risk trends
            render_risk_trends(df)
            
            st.divider()
            
            # Model performance
            render_model_performance()
        
        # Sidebar with additional info
        with st.sidebar:
            st.header("ℹ️ System Information")
            st.write(f"**Disease**: {disease}")
            st.write(f"**Data Points**: {len(df):,}")
            st.write(f"**Date Range**: {df['date'].min().date()} to {df['date'].max().date()}" if 'date' in df.columns else "N/A")
            
            st.divider()
            
            st.header("⚙️ Settings")
            auto_refresh = st.checkbox("Auto-refresh", value=False)
            if auto_refresh:
                st.info("Auto-refresh enabled (every 60 seconds)")
                import time
                time.sleep(60)
                st.rerun()
    
    except Exception as e:
        st.error(f"Error loading application: {e}")
        import traceback
        st.code(traceback.format_exc())

if __name__ == "__main__":
    main()

