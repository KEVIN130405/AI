"""
Train all ML models for the Epidemic Prediction System.
Run from project root: python train_models.py
"""

import sys
import os
import argparse

# Ensure project root is in path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
from backend.data_loader import DataLoader
from backend.preprocessor import DataPreprocessor
from backend.feature_engineer import FeatureEngineer
from backend.risk_scorer import RiskScorer
from backend.hotspot_detector import HotspotDetector
from backend.forecast_model import ForecastModel
from backend.risk_classifier import RiskClassifier
from backend.model_evaluator import ModelEvaluator
from utils.config import LSTM_CONFIG, DISEASES


def load_and_prepare_data(disease: str = "covid19"):
    """Load, preprocess, and engineer features."""
    print(f"\n{'='*50}")
    print(f"Loading and preparing data for {disease}...")
    print(f"{'='*50}")
    
    loader = DataLoader(disease)
    preprocessor = DataPreprocessor()
    engineer = FeatureEngineer()
    scorer = RiskScorer()
    detector = HotspotDetector(disease)
    
    # Load raw data
    epidemic_df = loader.load_epidemic_data()
    weather_df = loader.load_weather_data()
    population_df = loader.load_population_data()
    
    # Preprocess
    epidemic_df = preprocessor.clean_epidemic_data(epidemic_df)
    epidemic_df = preprocessor.merge_datasets(epidemic_df, weather_df, population_df)
    
    # Feature engineering
    epidemic_df = engineer.engineer_all_features(epidemic_df)
    
    # Risk scoring
    epidemic_df = scorer.calculate_risk_score(epidemic_df)
    
    # Hotspot detection
    epidemic_df = detector.detect_hotspots(epidemic_df)
    epidemic_df = detector.calculate_cluster_severity(epidemic_df)
    
    print(f"Data prepared: {len(epidemic_df)} rows, {len(epidemic_df.columns)} columns")
    return epidemic_df


def train_forecast_model(disease: str, df: pd.DataFrame):
    """Train LSTM forecast model."""
    print(f"\n{'='*50}")
    print("Training LSTM Forecast Model...")
    print(f"{'='*50}")
    
    # Aggregate cases by date for time-series (global daily cases)
    daily_cases = df.groupby("date")["cases"].sum().reset_index()
    daily_cases = daily_cases.sort_values("date").reset_index(drop=True)
    
    sequence_length = LSTM_CONFIG["sequence_length"]
    
    if len(daily_cases) < sequence_length + 1:
        print(f"  Skipping: Not enough data ({len(daily_cases)} rows, need {sequence_length + 1}+)")
        return None
    
    preprocessor = DataPreprocessor()
    X, y = preprocessor.prepare_time_series(
        daily_cases,
        target_column="cases",
        date_column="date",
        location_columns=None,
        sequence_length=sequence_length
    )
    
    if len(X) < 10:
        print(f"  Skipping: Too few sequences ({len(X)})")
        return None
    
    # Train model
    model = ForecastModel(disease)
    history = model.train(X, y, verbose=1)
    
    # Evaluate
    metrics = model.evaluate(X, y)
    print(f"  Training metrics: RMSE={metrics['rmse']:.2f}, MAE={metrics['mae']:.2f}")
    
    model.save()
    print(f"  Model saved to models/forecasting/{disease}/")
    return model


def train_risk_classifier(disease: str, df: pd.DataFrame):
    """Train XGBoost risk classifier."""
    print(f"\n{'='*50}")
    print("Training XGBoost Risk Classifier...")
    print(f"{'='*50}")
    
    # Need sufficient samples per class for stratify
    if "risk_class" not in df.columns:
        print("  Skipping: No risk_class column")
        return None
    
    class_counts = df["risk_class"].value_counts()
    if len(class_counts) < 2:
        print(f"  Skipping: Only {len(class_counts)} class(es) in data")
        return None
    
    if (class_counts < 2).any():
        print(f"  Skipping: Some classes have < 2 samples: {class_counts.to_dict()}")
        return None
    
    classifier = RiskClassifier(disease)
    
    try:
        metrics = classifier.train(df, test_size=0.2, random_state=42)
        print(f"  Test Accuracy: {metrics['test_accuracy']:.3f}")
        print(f"  Test F1 Score: {metrics['test_f1']:.3f}")
        
        classifier.save()
        print(f"  Model saved to models/classification/")
        return classifier
    except ValueError as e:
        print(f"  Skipping: {e}")
        return None


def main():
    parser = argparse.ArgumentParser(description="Train epidemic prediction models")
    parser.add_argument("--disease", type=str, default="covid19",
                        choices=list(DISEASES.keys()),
                        help="Disease to train for")
    parser.add_argument("--epochs", type=int, default=15,
                        help="LSTM epochs (default: 15, use 50 for full training)")
    args = parser.parse_args()
    
    disease = args.disease
    
    print("\n" + "="*60)
    print("  EPIDEMIC PREDICTION SYSTEM - MODEL TRAINING")
    print("="*60)
    
    # Load and prepare data
    df = load_and_prepare_data(disease)
    
    if df.empty:
        print("\nError: No data available. Ensure data files exist or sample data was generated.")
        sys.exit(1)
    
    # Set LSTM epochs
    import utils.config as config
    config.LSTM_CONFIG["epochs"] = args.epochs
    print(f"  Using {args.epochs} LSTM epochs")
    
    # Train models
    train_forecast_model(disease, df)
    train_risk_classifier(disease, df)
    
    # DBSCAN is fit during inference (HotspotDetector) - no separate training
    print(f"\n{'='*50}")
    print("Note: DBSCAN hotspot detector is fit at inference time.")
    print(f"{'='*50}")
    
    print("\n" + "="*60)
    print("  TRAINING COMPLETE")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
