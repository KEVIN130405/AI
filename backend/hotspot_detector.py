"""
DBSCAN clustering for geographical hotspot detection
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Optional, Tuple
import logging
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score
from utils.config import DBSCAN_CONFIG, get_model_path
from utils.helpers import logger, ensure_directory
import pickle
import os

logger = logging.getLogger(__name__)


class HotspotDetector:
    """DBSCAN-based hotspot detection for epidemic outbreaks"""
    
    def __init__(self, disease: str = "covid19", config: Optional[Dict] = None):
        """
        Initialize hotspot detector
        
        Args:
            disease: Disease identifier
            config: DBSCAN configuration (None = use default)
        """
        self.disease = disease
        self.config = config or DBSCAN_CONFIG
        self.model = None
        self.is_fitted = False
    
    def prepare_coordinates(self, df: pd.DataFrame) -> np.ndarray:
        """
        Prepare coordinate data for clustering
        
        Args:
            df: DataFrame with latitude and longitude
        
        Returns:
            Array of coordinates in radians (for haversine distance)
        """
        if "latitude" not in df.columns or "longitude" not in df.columns:
            raise ValueError("DataFrame must contain 'latitude' and 'longitude' columns")
        
        # Convert to radians for haversine distance
        coords = np.radians(df[["latitude", "longitude"]].values)
        return coords
    
    def detect_hotspots(self, df: pd.DataFrame,
                       case_column: str = "cases",
                       min_cases: int = 10) -> pd.DataFrame:
        """
        Detect outbreak hotspots using DBSCAN
        
        Args:
            df: Input DataFrame with coordinates and cases
            case_column: Column with case counts
            min_cases: Minimum cases to consider a hotspot
        
        Returns:
            DataFrame with cluster labels and hotspot information
        """
        df = df.copy()
        
        # Filter by minimum cases
        if case_column in df.columns:
            df_filtered = df[df[case_column] >= min_cases].copy()
        else:
            df_filtered = df.copy()
        
        if len(df_filtered) == 0:
            logger.warning("No data points meet minimum case threshold")
            df["cluster_label"] = -1
            df["is_hotspot"] = False
            return df
        
        # Prepare coordinates
        coords = self.prepare_coordinates(df_filtered)
        
        # Fit DBSCAN
        self.model = DBSCAN(
            eps=self.config["eps"],
            min_samples=self.config["min_samples"],
            metric=self.config["metric"]
        )
        
        cluster_labels = self.model.fit_predict(coords)
        self.is_fitted = True
        
        # Add cluster labels to filtered dataframe
        df_filtered["cluster_label"] = cluster_labels
        df_filtered["is_hotspot"] = cluster_labels != -1
        
        # Merge back to original dataframe
        df = df.merge(
            df_filtered[["latitude", "longitude", "cluster_label", "is_hotspot"]],
            on=["latitude", "longitude"],
            how="left",
            suffixes=("", "_new")
        )
        
        # Fill missing values (points not in filtered set)
        df["cluster_label"] = df["cluster_label"].fillna(-1).astype(int)
        df["is_hotspot"] = df["is_hotspot"].fillna(False)
        
        n_clusters = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
        n_hotspots = (cluster_labels != -1).sum()
        
        logger.info(f"Detected {n_clusters} clusters with {n_hotspots} hotspot points")
        
        return df
    
    def calculate_cluster_severity(self, df: pd.DataFrame,
                                   case_column: str = "cases") -> pd.DataFrame:
        """
        Calculate severity score for each cluster
        
        Args:
            df: DataFrame with cluster labels
            case_column: Column with case counts
        
        Returns:
            DataFrame with cluster severity scores
        """
        df = df.copy()
        
        # Calculate cluster statistics
        cluster_stats = df[df["cluster_label"] != -1].groupby("cluster_label").agg({
            case_column: ["sum", "mean", "count"],
            "latitude": "mean",
            "longitude": "mean"
        }).reset_index()
        
        cluster_stats.columns = [
            "cluster_label",
            "total_cases",
            "avg_cases",
            "point_count",
            "cluster_lat",
            "cluster_lon"
        ]
        
        # Calculate severity score (normalized)
        if len(cluster_stats) > 0:
            max_cases = cluster_stats["total_cases"].max()
            max_points = cluster_stats["point_count"].max()
            
            cluster_stats["severity_score"] = (
                0.6 * (cluster_stats["total_cases"] / max_cases if max_cases > 0 else 0) +
                0.4 * (cluster_stats["point_count"] / max_points if max_points > 0 else 0)
            )
        else:
            cluster_stats["severity_score"] = 0.0
        
        # Merge back to original dataframe
        df = df.merge(cluster_stats, on="cluster_label", how="left")
        df["severity_score"] = df["severity_score"].fillna(0.0)
        
        logger.info("Calculated cluster severity scores")
        return df
    
    def get_hotspot_boundaries(self, df: pd.DataFrame) -> Dict[int, Dict]:
        """
        Extract boundaries for each hotspot cluster
        
        Args:
            df: DataFrame with cluster labels
        
        Returns:
            Dictionary mapping cluster IDs to boundary information
        """
        boundaries = {}
        
        hotspots = df[df["cluster_label"] != -1].copy()
        
        for cluster_id in hotspots["cluster_label"].unique():
            cluster_data = hotspots[hotspots["cluster_label"] == cluster_id]
            
            boundaries[cluster_id] = {
                "min_lat": cluster_data["latitude"].min(),
                "max_lat": cluster_data["latitude"].max(),
                "min_lon": cluster_data["longitude"].min(),
                "max_lon": cluster_data["longitude"].max(),
                "center_lat": cluster_data["latitude"].mean(),
                "center_lon": cluster_data["longitude"].mean(),
                "point_count": len(cluster_data),
                "total_cases": cluster_data.get("cases", pd.Series([0])).sum()
            }
        
        logger.info(f"Extracted boundaries for {len(boundaries)} clusters")
        return boundaries
    
    def evaluate_clustering(self, df: pd.DataFrame) -> Dict[str, float]:
        """
        Evaluate clustering quality
        
        Args:
            df: DataFrame with cluster labels
        
        Returns:
            Dictionary of evaluation metrics
        """
        hotspots = df[df["cluster_label"] != -1].copy()
        
        if len(hotspots) < 2:
            return {"silhouette_score": 0.0, "n_clusters": 0, "n_noise": 0}
        
        coords = self.prepare_coordinates(hotspots)
        labels = hotspots["cluster_label"].values
        
        # Silhouette score (only if more than 1 cluster)
        n_clusters = len(set(labels))
        if n_clusters > 1:
            try:
                silhouette = silhouette_score(coords, labels, metric="haversine")
            except:
                silhouette = 0.0
        else:
            silhouette = 0.0
        
        n_noise = (df["cluster_label"] == -1).sum()
        
        metrics = {
            "silhouette_score": silhouette,
            "n_clusters": n_clusters,
            "n_noise": n_noise,
            "n_hotspots": len(hotspots)
        }
        
        logger.info(f"Clustering evaluation: {metrics}")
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
            filepath = get_model_path("clustering", self.disease)
        
        ensure_directory(os.path.dirname(filepath))
        
        with open(filepath, "wb") as f:
            pickle.dump({
                "model": self.model,
                "config": self.config,
                "is_fitted": self.is_fitted
            }, f)
        
        logger.info(f"Model saved to {filepath}")
    
    def load(self, filepath: Optional[str] = None) -> None:
        """
        Load model from file
        
        Args:
            filepath: Path to model file (None = use default)
        """
        if filepath is None:
            filepath = get_model_path("clustering", self.disease)
        
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        with open(filepath, "rb") as f:
            data = pickle.load(f)
            self.model = data["model"]
            self.config = data.get("config", self.config)
            self.is_fitted = data.get("is_fitted", False)
        
        logger.info(f"Model loaded from {filepath}")

