# Epidemic Prediction System - Documentation

## Overview

The AI-Driven Epidemic Early Warning & Geospatial Outbreak Prediction System is a comprehensive solution for predicting epidemic outbreaks, detecting geographical hotspots, and providing real-time risk alerts.

## System Architecture

### Components

1. **Data Layer**: Data loading and preprocessing
2. **Feature Engineering**: Feature extraction and transformation
3. **ML Models**: LSTM, DBSCAN, XGBoost
4. **Risk Scoring**: Composite risk calculation
5. **Alert System**: Early warning notifications
6. **Visualization**: Interactive maps and charts
7. **Dashboard**: Streamlit web interface

## Usage

### Running the Dashboard

```bash
streamlit run app.py
```

### Training Models

Use the Jupyter notebooks in the `notebooks/` directory:
- `01_data_exploration.ipynb`: Explore datasets
- `02_feature_engineering.ipynb`: Feature engineering
- `03_model_training.ipynb`: Train all models

### Configuration

Edit `utils/config.py` to customize:
- Disease configurations
- Model hyperparameters
- Risk score weights
- Alert thresholds

## Model Details

### LSTM Forecasting
- Architecture: Multi-layer LSTM with dropout
- Input: 14-day sequences
- Output: 7-day ahead forecasts
- Metrics: RMSE, MAE, MAPE

### DBSCAN Clustering
- Purpose: Hotspot detection
- Parameters: eps=0.5, min_samples=3
- Metric: Haversine distance

### XGBoost Classifier
- Purpose: Risk level classification
- Classes: Low (0), Medium (1), High (2)
- Features: Growth rate, transmission rate, climate, population, mobility

## Risk Scoring Formula

```
Risk Score = α × Growth_Rate + β × Population_Density + 
             γ × Climate_Factor + δ × Mobility_Impact + 
             ε × Transmission_Rate
```

Default weights: α=0.3, β=0.2, γ=0.2, δ=0.15, ε=0.15

## Alert Thresholds

- **Critical**: Risk score > 0.8 OR new cases > 1000 OR growth rate > 20%
- **Warning**: Risk score > 0.5 OR new cases > 500 OR growth rate > 10%
- **Info**: Risk score > 0.3

## Data Requirements

### Required Columns
- `date`: Date of observation
- `latitude`: Latitude coordinate
- `longitude`: Longitude coordinate
- `cases`: Number of cases

### Optional Columns
- Weather data: `temperature`, `humidity`, `precipitation`
- Population data: `population_density`, `total_population`
- Mobility data: Various mobility metrics

## File Structure

```
epidemic_prediction_system/
├── data/              # Data files
├── models/            # Trained models
├── notebooks/         # Jupyter notebooks
├── backend/           # Core modules
├── frontend/          # Dashboard components
├── utils/             # Utilities
└── app.py             # Main application
```

## Dependencies

See `requirements.txt` for full list. Key dependencies:
- TensorFlow/Keras
- XGBoost
- Scikit-learn
- GeoPandas/Folium
- Streamlit
- Plotly

## License

MIT License

