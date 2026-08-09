"""
Model evaluation metrics and performance visualization
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple
import logging
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error,
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
    silhouette_score
)
from utils.helpers import logger

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """Model evaluation utilities"""
    
    @staticmethod
    def evaluate_forecasting(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """
        Evaluate forecasting model performance
        
        Args:
            y_true: True values
            y_pred: Predicted values
        
        Returns:
            Dictionary of metrics
        """
        # Remove any NaN or inf values
        mask = np.isfinite(y_true) & np.isfinite(y_pred)
        y_true = y_true[mask]
        y_pred = y_pred[mask]
        
        if len(y_true) == 0:
            return {"error": "No valid data for evaluation"}
        
        # Calculate metrics
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_true, y_pred)
        
        # MAPE (Mean Absolute Percentage Error)
        mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1))) * 100
        
        # R-squared
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        r2 = 1 - (ss_res / (ss_tot + 1e-10))
        
        metrics = {
            "mse": float(mse),
            "rmse": float(rmse),
            "mae": float(mae),
            "mape": float(mape),
            "r2": float(r2)
        }
        
        logger.info(f"Forecasting metrics: RMSE={rmse:.2f}, MAE={mae:.2f}, MAPE={mape:.2f}%")
        return metrics
    
    @staticmethod
    def evaluate_classification(y_true: np.ndarray, y_pred: np.ndarray,
                               class_names: Optional[list] = None) -> Dict:
        """
        Evaluate classification model performance
        
        Args:
            y_true: True class labels
            y_pred: Predicted class labels
            class_names: List of class names (None = use default)
        
        Returns:
            Dictionary of metrics
        """
        if class_names is None:
            class_names = ["Low Risk", "Medium Risk", "High Risk"]
        
        # Calculate metrics
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, average="weighted", zero_division=0)
        recall = recall_score(y_true, y_pred, average="weighted", zero_division=0)
        f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
        
        # Per-class metrics
        precision_per_class = precision_score(y_true, y_pred, average=None, zero_division=0)
        recall_per_class = recall_score(y_true, y_pred, average=None, zero_division=0)
        f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0)
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        
        # Classification report
        report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
        
        metrics = {
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "precision_per_class": precision_per_class.tolist(),
            "recall_per_class": recall_per_class.tolist(),
            "f1_per_class": f1_per_class.tolist(),
            "confusion_matrix": cm.tolist(),
            "classification_report": report
        }
        
        logger.info(f"Classification metrics: Accuracy={accuracy:.3f}, F1={f1:.3f}")
        return metrics
    
    @staticmethod
    def evaluate_clustering(X: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
        """
        Evaluate clustering performance
        
        Args:
            X: Feature matrix
            labels: Cluster labels
        
        Returns:
            Dictionary of metrics
        """
        # Filter out noise points (label -1)
        mask = labels != -1
        X_filtered = X[mask]
        labels_filtered = labels[mask]
        
        if len(X_filtered) < 2:
            return {
                "silhouette_score": 0.0,
                "n_clusters": 0,
                "n_noise": int((labels == -1).sum()),
                "n_points": len(labels)
            }
        
        # Silhouette score
        try:
            silhouette = silhouette_score(X_filtered, labels_filtered, metric="haversine")
        except:
            # Fallback to euclidean if haversine fails
            try:
                silhouette = silhouette_score(X_filtered, labels_filtered)
            except:
                silhouette = 0.0
        
        n_clusters = len(set(labels_filtered))
        n_noise = int((labels == -1).sum())
        
        metrics = {
            "silhouette_score": float(silhouette),
            "n_clusters": int(n_clusters),
            "n_noise": int(n_noise),
            "n_points": int(len(labels)),
            "n_clustered": int(len(labels_filtered))
        }
        
        logger.info(f"Clustering metrics: Silhouette={silhouette:.3f}, Clusters={n_clusters}")
        return metrics
    
    @staticmethod
    def cross_validate_forecasting(model, X: np.ndarray, y: np.ndarray,
                                  n_splits: int = 5) -> Dict[str, float]:
        """
        Cross-validation for forecasting model
        
        Args:
            model: Forecasting model with train() and evaluate() methods
            X: Input sequences
            y: Target values
            n_splits: Number of CV folds
        
        Returns:
            Dictionary of average metrics
        """
        from sklearn.model_selection import TimeSeriesSplit
        
        tscv = TimeSeriesSplit(n_splits=n_splits)
        metrics_list = []
        
        for train_idx, val_idx in tscv.split(X):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            # Train model
            model.train(X_train, y_train, validation_split=0.0)
            
            # Evaluate
            metrics = model.evaluate(X_val, y_val)
            metrics_list.append(metrics)
        
        # Average metrics
        avg_metrics = {}
        for key in metrics_list[0].keys():
            avg_metrics[key] = np.mean([m[key] for m in metrics_list])
        
        logger.info(f"Cross-validation completed: {n_splits} folds")
        return avg_metrics
    
    @staticmethod
    def plot_residuals(y_true: np.ndarray, y_pred: np.ndarray):
        """
        Create residual plot data
        
        Args:
            y_true: True values
            y_pred: Predicted values
        
        Returns:
            DataFrame with residuals
        """
        residuals = y_true - y_pred
        
        df = pd.DataFrame({
            "predicted": y_pred,
            "residuals": residuals,
            "true": y_true
        })
        
        return df

