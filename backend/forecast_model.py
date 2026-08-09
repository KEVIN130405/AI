"""
LSTM time-series forecasting model for epidemic case prediction
"""

import numpy as np
import pandas as pd
import os
import logging
from typing import Tuple, Optional, Dict, Any
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.metrics import mean_squared_error, mean_absolute_error
from utils.config import LSTM_CONFIG, MODEL_PATHS
from utils.helpers import ensure_directory, logger

logger = logging.getLogger(__name__)


class ForecastModel:
    """LSTM model for epidemic forecasting"""
    
    def __init__(self, disease: str = "covid19", config: Optional[Dict] = None):
        """
        Initialize forecast model
        
        Args:
            disease: Disease identifier
            config: Model configuration (None = use default)
        """
        self.disease = disease
        self.config = config or LSTM_CONFIG
        self.model = None
        self.scaler = None
        self.is_trained = False
        self.history = None
    
    def build_model(self, input_shape: Tuple[int, int]) -> keras.Model:
        """
        Build LSTM model architecture
        
        Args:
            input_shape: Shape of input data (timesteps, features)
        
        Returns:
            Compiled Keras model
        """
        model = Sequential()
        
        # First LSTM layer
        model.add(LSTM(
            units=self.config["lstm_units"][0],
            return_sequences=len(self.config["lstm_units"]) > 1,
            input_shape=input_shape
        ))
        model.add(Dropout(self.config["dropout_rate"]))
        
        # Additional LSTM layers
        for units in self.config["lstm_units"][1:]:
            model.add(LSTM(units=units, return_sequences=False))
            model.add(Dropout(self.config["dropout_rate"]))
        
        # Dense layers
        for units in self.config["dense_units"]:
            model.add(Dense(units=units, activation="relu"))
            model.add(Dropout(self.config["dropout_rate"]))
        
        # Output layer
        model.add(Dense(units=1))
        
        # Compile model
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.config["learning_rate"]),
            loss="mean_absolute_error",
            metrics=["mean_squared_error", "mean_absolute_error"]
        )
        
        logger.info(f"Built LSTM model with input shape {input_shape}")
        return model
    
    def prepare_data(self, X: np.ndarray, y: np.ndarray,
                    validation_split: float = 0.2) -> Tuple:
        """
        Prepare data for training
        
        Args:
            X: Input sequences
            y: Target values
            validation_split: Fraction of data for validation
        
        Returns:
            Tuple of (X_train, X_val, y_train, y_val)
        """
        # Split data
        split_idx = int(len(X) * (1 - validation_split))
        X_train, X_val = X[:split_idx], X[split_idx:]
        y_train, y_val = y[:split_idx], y[split_idx:]
        
        logger.info(f"Prepared data: {len(X_train)} train, {len(X_val)} validation samples")
        return X_train, X_val, y_train, y_val
    
    def train(self, X: np.ndarray, y: np.ndarray,
             validation_split: Optional[float] = None,
             verbose: int = 1) -> Dict:
        """
        Train the LSTM model
        
        Args:
            X: Input sequences (samples, timesteps, features)
            y: Target values
            validation_split: Validation split (None = use config)
            verbose: Verbosity level
        
        Returns:
            Training history
        """
        validation_split = validation_split or self.config["validation_split"]
        
        # Prepare data
        X_train, X_val, y_train, y_val = self.prepare_data(X, y, validation_split)
        
        # Build model if not already built
        if self.model is None:
            input_shape = (X_train.shape[1], X_train.shape[2])
            self.model = self.build_model(input_shape)
        
        # Callbacks
        model_dir = os.path.join(MODEL_PATHS["forecasting"], self.disease)
        ensure_directory(model_dir)
        model_path = os.path.join(model_dir, "best_model.h5")
        
        callbacks = [
            EarlyStopping(
                monitor="val_loss",
                patience=10,
                restore_best_weights=True
            ),
            ModelCheckpoint(
                model_path,
                monitor="val_loss",
                save_best_only=True,
                verbose=0
            )
        ]
        
        # Train model
        logger.info("Starting model training...")
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            batch_size=self.config["batch_size"],
            epochs=self.config["epochs"],
            callbacks=callbacks,
            verbose=verbose
        )
        
        self.is_trained = True
        logger.info("Model training completed")
        
        return self.history.history
    
    def predict(self, X: np.ndarray, forecast_horizon: Optional[int] = None) -> np.ndarray:
        """
        Make predictions
        
        Args:
            X: Input sequences
            forecast_horizon: Number of steps ahead to forecast (None = single step)
        
        Returns:
            Predictions
        """
        if self.model is None:
            raise ValueError("Model not trained or loaded")
        
        if forecast_horizon is None:
            # Single step prediction
            predictions = self.model.predict(X, verbose=0)
            return predictions.flatten()
        else:
            # Multi-step ahead forecasting
            predictions = []
            current_input = X[-1:]  # Last sequence
            
            for _ in range(forecast_horizon):
                pred = self.model.predict(current_input, verbose=0)[0, 0]
                predictions.append(pred)
                
                # Update input sequence (shift and append prediction)
                current_input = np.roll(current_input, -1, axis=1)
                current_input[0, -1, 0] = pred
            
            return np.array(predictions)
    
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """
        Evaluate model performance
        
        Args:
            X: Input sequences
            y: True values
        
        Returns:
            Dictionary of metrics
        """
        if self.model is None:
            raise ValueError("Model not trained or loaded")
        
        predictions = self.model.predict(X, verbose=0).flatten()
        
        # Calculate metrics
        mse = mean_squared_error(y, predictions)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y, predictions)
        
        # MAPE (Mean Absolute Percentage Error)
        mape = np.mean(np.abs((y - predictions) / (y + 1))) * 100
        
        metrics = {
            "mse": mse,
            "rmse": rmse,
            "mae": mae,
            "mape": mape
        }
        
        logger.info(f"Model evaluation: RMSE={rmse:.2f}, MAE={mae:.2f}, MAPE={mape:.2f}%")
        return metrics
    
    def _get_model_path(self) -> str:
        """Get path for model file (consistent with train() save location)"""
        model_dir = os.path.join(MODEL_PATHS["forecasting"], self.disease)
        return os.path.join(model_dir, "best_model.h5")
    
    def save(self, filepath: Optional[str] = None) -> None:
        """
        Save model to file
        
        Args:
            filepath: Path to save model (None = use default)
        """
        if self.model is None:
            raise ValueError("No model to save")
        
        if filepath is None:
            filepath = self._get_model_path()
        
        ensure_directory(os.path.dirname(filepath))
        self.model.save(filepath)
        logger.info(f"Model saved to {filepath}")
    
    def load(self, filepath: Optional[str] = None) -> None:
        """
        Load model from file
        
        Args:
            filepath: Path to model file (None = use default)
        """
        if filepath is None:
            filepath = self._get_model_path()
        
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        self.model = load_model(filepath)
        self.is_trained = True
        logger.info(f"Model loaded from {filepath}")
    
    def forecast_future(self, last_sequence: np.ndarray,
                       days_ahead: int = 7) -> pd.DataFrame:
        """
        Forecast future cases
        
        Args:
            last_sequence: Last known sequence of cases
            days_ahead: Number of days to forecast
        
        Returns:
            DataFrame with forecasts
        """
        predictions = self.predict(last_sequence.reshape(1, -1, 1), forecast_horizon=days_ahead)
        
        # Create date range
        last_date = pd.Timestamp.now()
        dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=days_ahead, freq="D")
        
        df = pd.DataFrame({
            "date": dates,
            "forecasted_cases": predictions,
            "disease": self.disease
        })
        
        return df

