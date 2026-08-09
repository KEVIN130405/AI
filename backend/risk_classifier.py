"""
XGBoost classifier for risk level classification (Low/Medium/High)
"""

import numpy as np
import pandas as pd
import os
import logging
from typing import List, Optional, Dict, Any
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import pickle
from utils.config import XGBOOST_CONFIG, RISK_CLASSES, get_model_path
from utils.helpers import ensure_directory, logger

logger = logging.getLogger(__name__)


class RiskClassifier:
    """XGBoost classifier for epidemic risk levels"""
    
    def __init__(self, disease: str = "covid19", config: Optional[Dict] = None):
        """
        Initialize risk classifier
        
        Args:
            disease: Disease identifier
            config: XGBoost configuration (None = use default)
        """
        self.disease = disease
        self.config = config or XGBOOST_CONFIG
        self.model = None
        self.is_trained = False
        self.feature_names = None
        self.risk_classes = RISK_CLASSES
    
    def create_risk_labels(self, risk_scores: np.ndarray) -> np.ndarray:
        """
        Convert risk scores to class labels
        
        Args:
            risk_scores: Array of risk scores (0-1)
        
        Returns:
            Array of class labels (0=Low, 1=Medium, 2=High)
        """
        labels = np.zeros_like(risk_scores, dtype=int)
        labels[risk_scores >= self.risk_classes["low"]] = 1  # Medium
        labels[risk_scores >= self.risk_classes["medium"]] = 2  # High
        return labels
    
    def prepare_features(self, df: pd.DataFrame,
                        feature_columns: Optional[List[str]] = None) -> tuple:
        """
        Prepare features and labels for training
        
        Args:
            df: Input DataFrame
            feature_columns: List of feature column names (None = auto-detect)
        
        Returns:
            Tuple of (X, y) arrays
        """
        # Auto-detect feature columns if not provided
        if feature_columns is None:
            exclude = ["date", "latitude", "longitude", "risk_score", "risk_class", 
                      "cluster_label", "is_hotspot", "country", "province", "disease"]
            feature_columns = [col for col in df.columns 
                             if col not in exclude and df[col].dtype in [np.float64, np.int64]]
        
        self.feature_names = feature_columns
        
        # Extract features
        X = df[feature_columns].values
        
        # Handle missing values
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Extract labels if available
        if "risk_class" in df.columns:
            y = df["risk_class"].values
        elif "risk_score" in df.columns:
            y = self.create_risk_labels(df["risk_score"].values)
        else:
            raise ValueError("DataFrame must contain 'risk_score' or 'risk_class' column")
        
        logger.info(f"Prepared {len(X)} samples with {len(feature_columns)} features")
        return X, y
    
    def train(self, df: pd.DataFrame,
             feature_columns: Optional[List[str]] = None,
             test_size: float = 0.2,
             random_state: int = 42) -> Dict[str, float]:
        """
        Train the XGBoost classifier
        
        Args:
            df: Training DataFrame
            feature_columns: List of feature columns (None = auto-detect)
            test_size: Fraction of data for testing
            random_state: Random seed
        
        Returns:
            Dictionary of training metrics
        """
        # Prepare data
        X, y = self.prepare_features(df, feature_columns)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Create and train model
        self.model = xgb.XGBClassifier(
            n_estimators=self.config["n_estimators"],
            max_depth=self.config["max_depth"],
            learning_rate=self.config["learning_rate"],
            subsample=self.config["subsample"],
            colsample_bytree=self.config["colsample_bytree"],
            random_state=self.config["random_state"],
            objective="multi:softprob",
            num_class=3,
            eval_metric="mlogloss"
        )
        
        logger.info("Starting model training...")
        self.model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            verbose=False
        )
        
        self.is_trained = True
        
        # Evaluate
        train_pred = self.model.predict(X_train)
        test_pred = self.model.predict(X_test)
        
        metrics = {
            "train_accuracy": accuracy_score(y_train, train_pred),
            "test_accuracy": accuracy_score(y_test, test_pred),
            "test_precision": precision_score(y_test, test_pred, average="weighted"),
            "test_recall": recall_score(y_test, test_pred, average="weighted"),
            "test_f1": f1_score(y_test, test_pred, average="weighted")
        }
        
        logger.info(f"Training completed: Test Accuracy={metrics['test_accuracy']:.3f}, F1={metrics['test_f1']:.3f}")
        
        return metrics
    
    def predict(self, df: pd.DataFrame,
               feature_columns: Optional[List[str]] = None,
               return_proba: bool = False) -> np.ndarray:
        """
        Predict risk classes
        
        Args:
            df: Input DataFrame
            feature_columns: List of feature columns (None = use training features)
            return_proba: Whether to return class probabilities
        
        Returns:
            Array of predictions or probability matrix
        """
        if self.model is None:
            raise ValueError("Model not trained or loaded")
        
        # Use training features if not specified
        if feature_columns is None:
            feature_columns = self.feature_names
        
        if feature_columns is None:
            raise ValueError("Feature columns must be specified")
        
        # Extract features
        X = df[feature_columns].values
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        
        if return_proba:
            return self.model.predict_proba(X)
        else:
            return self.model.predict(X)
    
    def predict_proba(self, df: pd.DataFrame,
                     feature_columns: Optional[List[str]] = None) -> np.ndarray:
        """
        Predict class probabilities
        
        Args:
            df: Input DataFrame
            feature_columns: List of feature columns
        
        Returns:
            Probability matrix (n_samples, n_classes)
        """
        return self.predict(df, feature_columns, return_proba=True)
    
    def get_feature_importance(self, top_n: int = 20) -> pd.DataFrame:
        """
        Get feature importance scores
        
        Args:
            top_n: Number of top features to return
        
        Returns:
            DataFrame with feature importance
        """
        if self.model is None:
            raise ValueError("Model not trained or loaded")
        
        if self.feature_names is None:
            raise ValueError("Feature names not available")
        
        importance = self.model.feature_importances_
        
        df_importance = pd.DataFrame({
            "feature": self.feature_names,
            "importance": importance
        }).sort_values("importance", ascending=False).head(top_n)
        
        return df_importance
    
    def evaluate(self, df: pd.DataFrame,
                feature_columns: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Evaluate model performance
        
        Args:
            df: Test DataFrame
            feature_columns: List of feature columns
        
        Returns:
            Dictionary of evaluation metrics
        """
        if "risk_class" not in df.columns and "risk_score" not in df.columns:
            raise ValueError("DataFrame must contain 'risk_score' or 'risk_class' column")
        
        y_true = df["risk_class"].values if "risk_class" in df.columns else \
                 self.create_risk_labels(df["risk_score"].values)
        
        y_pred = self.predict(df, feature_columns)
        
        metrics = {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, average="weighted"),
            "recall": recall_score(y_true, y_pred, average="weighted"),
            "f1": f1_score(y_true, y_pred, average="weighted"),
            "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
            "classification_report": classification_report(y_true, y_pred, output_dict=True)
        }
        
        logger.info(f"Evaluation: Accuracy={metrics['accuracy']:.3f}, F1={metrics['f1']:.3f}")
        return metrics
    
    def save(self, filepath: Optional[str] = None) -> None:
        """
        Save model to file
        
        Args:
            filepath: Path to save model (None = use default)
        """
        if self.model is None:
            raise ValueError("No model to save")
        
        if filepath is None:
            filepath = get_model_path("classification", self.disease)
        
        ensure_directory(os.path.dirname(filepath))
        
        with open(filepath, "wb") as f:
            pickle.dump({
                "model": self.model,
                "config": self.config,
                "feature_names": self.feature_names,
                "is_trained": self.is_trained
            }, f)
        
        logger.info(f"Model saved to {filepath}")
    
    def load(self, filepath: Optional[str] = None) -> None:
        """
        Load model from file
        
        Args:
            filepath: Path to model file (None = use default)
        """
        if filepath is None:
            filepath = get_model_path("classification", self.disease)
        
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        with open(filepath, "rb") as f:
            data = pickle.load(f)
            self.model = data["model"]
            self.config = data.get("config", self.config)
            self.feature_names = data.get("feature_names")
            self.is_trained = data.get("is_trained", False)
        
        logger.info(f"Model loaded from {filepath}")

