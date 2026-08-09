"""
Configuration settings for the Epidemic Prediction System
"""

import os
from typing import Dict, Any

# Base directories
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")
EXTERNAL_DATA_DIR = os.path.join(DATA_DIR, "external")

# Disease configurations
DISEASES = {
    "covid19": {
        "name": "COVID-19",
        "case_column": "cases",
        "death_column": "deaths",
        "recovered_column": "recovered",
        "api_url": "https://raw.githubusercontent.com/CSSEGISandData/COVID-19/master/csse_covid_19_data/csse_covid_19_time_series/",
    },
    "dengue": {
        "name": "Dengue",
        "case_column": "cases",
        "death_column": "deaths",
        "api_url": None,  # Use local data
    },
    "malaria": {
        "name": "Malaria",
        "case_column": "cases",
        "death_column": "deaths",
        "api_url": None,  # Use local data
    }
}

# Model hyperparameters
LSTM_CONFIG = {
    "sequence_length": 14,  # Days of history to use
    "forecast_horizon": 7,  # Days ahead to predict
    "lstm_units": [64, 32],
    "dense_units": [16],
    "dropout_rate": 0.2,
    "batch_size": 32,
    "epochs": 50,
    "validation_split": 0.2,
    "learning_rate": 0.001,
}

DBSCAN_CONFIG = {
    "eps": 0.5,  # Distance threshold (in degrees, ~50km)
    "min_samples": 3,  # Minimum points to form cluster
    "metric": "haversine",  # Distance metric for lat/lon
}

XGBOOST_CONFIG = {
    "n_estimators": 100,
    "max_depth": 6,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
}

# Risk score weights
RISK_WEIGHTS = {
    "growth_rate": 0.3,
    "population_density": 0.2,
    "climate_factor": 0.2,
    "mobility_impact": 0.15,
    "transmission_rate": 0.15,
}

# Alert thresholds
ALERT_THRESHOLDS = {
    "critical": {
        "risk_score": 0.8,
        "new_cases": 1000,  # Per day
        "growth_rate": 0.2,  # 20% daily growth
    },
    "warning": {
        "risk_score": 0.5,
        "new_cases": 500,
        "growth_rate": 0.1,  # 10% daily growth
    },
    "info": {
        "risk_score": 0.3,
        "new_cases": 100,
        "growth_rate": 0.05,  # 5% daily growth
    }
}

# Risk classification thresholds
RISK_CLASSES = {
    "low": 0.3,
    "medium": 0.7,
    "high": 1.0,
}

# Data source URLs
DATA_SOURCES = {
    "covid19_jhu": "https://raw.githubusercontent.com/CSSEGISandData/COVID-19/master/csse_covid_19_data/csse_covid_19_time_series/",
    "who": "https://covid19.who.int/",
    "weather": None,  # Use local data or API key required
    "population": None,  # Use local data
}

# Feature engineering parameters
FEATURE_CONFIG = {
    "growth_rate_window": 7,  # Days for growth rate calculation
    "transmission_window": 14,  # Days for R0 estimation
    "lag_features": [1, 3, 7, 14],  # Days to lag
    "rolling_windows": [7, 14, 30],  # Rolling average windows
}

# Geospatial settings
MAP_CONFIG = {
    "default_center": [20.0, 0.0],  # Default map center [lat, lon]
    "default_zoom": 2,
    "tile_layer": "OpenStreetMap",
    "heatmap_radius": 15,
    "heatmap_blur": 10,
}

# Streamlit settings
STREAMLIT_CONFIG = {
    "page_title": "Epidemic Prediction System",
    "page_icon": "🦠",
    "layout": "wide",
    "initial_sidebar_state": "expanded",
}

# Logging configuration
LOG_CONFIG = {
    "level": "INFO",
    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    "file": "logs/epidemic_system.log",
}

# Model persistence paths
MODEL_PATHS = {
    "forecasting": os.path.join(MODELS_DIR, "forecasting"),
    "clustering": os.path.join(MODELS_DIR, "clustering"),
    "classification": os.path.join(MODELS_DIR, "classification"),
}

def get_disease_config(disease: str) -> Dict[str, Any]:
    """Get configuration for a specific disease"""
    return DISEASES.get(disease.lower(), DISEASES["covid19"])

def get_model_path(model_type: str, disease: str) -> str:
    """Get path for saving/loading a model"""
    base_path = MODEL_PATHS.get(model_type, MODELS_DIR)
    return os.path.join(base_path, f"{disease}_{model_type}.pkl")

