# 🦠 AI-Driven Epidemic Early Warning & Geospatial Outbreak Prediction System

A comprehensive AI-powered system for predicting epidemic outbreaks, detecting geographical hotspots, and providing real-time risk alerts with interactive map visualization.

## Features

- **Multi-Disease Support**: Modular architecture supporting COVID-19, Dengue, Malaria, and more
- **Time-Series Forecasting**: LSTM models for predicting future infection cases
- **Hotspot Detection**: DBSCAN clustering for identifying outbreak zones
- **Risk Classification**: XGBoost models for Low/Medium/High risk zone classification
- **Geospatial Mapping**: Interactive Folium maps with heatmaps and risk zones
- **Early Warning System**: Automated alerts based on risk thresholds
- **Real-Time Dashboard**: Streamlit-based web interface

## Project Structure

```
epidemic_prediction_system/
├── data/              # Raw and processed datasets
├── models/            # Trained ML models
├── notebooks/         # Jupyter notebooks for exploration
├── backend/           # Core processing modules
├── frontend/          # Dashboard and UI components
├── utils/             # Configuration and utilities
└── app.py             # Main Streamlit application
```

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd epidemic_prediction_system
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Running the Dashboard

```bash
streamlit run app.py
```

The dashboard will open in your browser at `http://localhost:8501`

### Data Preparation

Place your epidemic datasets in the `data/raw/` directory. The system supports:
- CSV files with date, location (latitude/longitude), and case counts
- Weather data (temperature, humidity, precipitation)
- Population density data

### Model Training

Use the Jupyter notebooks in `notebooks/` to:
1. Explore and clean data
2. Engineer features
3. Train and evaluate models

## Configuration

Edit `utils/config.py` to customize:
- Disease configurations
- Model hyperparameters
- Risk score weights
- Alert thresholds
- Data source URLs

## Technologies

- **Python 3.8+**
- **TensorFlow/Keras**: LSTM forecasting
- **XGBoost**: Risk classification
- **Scikit-learn**: DBSCAN clustering
- **GeoPandas/Folium**: Geospatial mapping
- **Streamlit**: Web dashboard

## License

MIT License

## Contributing

Contributions are welcome! Please open an issue or submit a pull request.

