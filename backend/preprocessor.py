"""
Data preprocessing pipeline for epidemic datasets
Handles cleaning, normalization, and merging
"""

import pandas as pd
import numpy as np
from typing import Optional, List, Dict, Any
import logging
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.impute import SimpleImputer
from utils.helpers import logger

logger = logging.getLogger(__name__)


class DataPreprocessor:
    """Data preprocessing pipeline"""
    
    def __init__(self, normalize_method: str = "standard"):
        """
        Initialize preprocessor
        
        Args:
            normalize_method: Normalization method ('standard' or 'minmax')
        """
        self.normalize_method = normalize_method
        self.scaler = StandardScaler() if normalize_method == "standard" else MinMaxScaler()
        self.imputer = SimpleImputer(strategy="mean")
        self.is_fitted = False
    
    def clean_epidemic_data(self, df: pd.DataFrame, 
                           remove_duplicates: bool = True,
                           handle_missing: str = "forward_fill") -> pd.DataFrame:
        """
        Clean epidemic data
        
        Args:
            df: Input DataFrame
            remove_duplicates: Whether to remove duplicate rows
            handle_missing: Strategy for handling missing values ('forward_fill', 'interpolate', 'drop')
        
        Returns:
            Cleaned DataFrame
        """
        df = df.copy()
        
        # Remove duplicates
        if remove_duplicates:
            initial_len = len(df)
            df = df.drop_duplicates()
            removed = initial_len - len(df)
            if removed > 0:
                logger.info(f"Removed {removed} duplicate rows")
        
        # Sort by date for proper forward fill
        if "date" in df.columns:
            df = df.sort_values("date")
        
        # Handle missing values
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        if handle_missing == "forward_fill":
            df[numeric_cols] = df[numeric_cols].ffill().bfill()
        elif handle_missing == "interpolate":
            df[numeric_cols] = df[numeric_cols].interpolate(method="linear").bfill()
        elif handle_missing == "drop":
            df = df.dropna(subset=numeric_cols)
        else:
            # Use imputer
            df[numeric_cols] = self.imputer.fit_transform(df[numeric_cols])
        
        # Remove rows with invalid coordinates
        if "latitude" in df.columns and "longitude" in df.columns:
            invalid_coords = (
                (df["latitude"] < -90) | (df["latitude"] > 90) |
                (df["longitude"] < -180) | (df["longitude"] > 180)
            )
            if invalid_coords.any():
                logger.warning(f"Removing {invalid_coords.sum()} rows with invalid coordinates")
                df = df[~invalid_coords]
        
        logger.info(f"Cleaned data: {len(df)} rows remaining")
        return df
    
    def detect_outliers(self, df: pd.DataFrame, 
                       columns: Optional[List[str]] = None,
                       method: str = "iqr") -> pd.DataFrame:
        """
        Detect outliers in numeric columns
        
        Args:
            df: Input DataFrame
            columns: Columns to check (None = all numeric)
            method: Detection method ('iqr' or 'zscore')
        
        Returns:
            DataFrame with outlier flags
        """
        df = df.copy()
        
        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns.tolist()
        
        outlier_flags = pd.Series([False] * len(df), index=df.index)
        
        for col in columns:
            if col not in df.columns:
                continue
            
            if method == "iqr":
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                outliers = (df[col] < lower_bound) | (df[col] > upper_bound)
            else:  # zscore
                z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
                outliers = z_scores > 3
            
            outlier_flags |= outliers
            if outliers.any():
                logger.info(f"Found {outliers.sum()} outliers in {col}")
        
        df["is_outlier"] = outlier_flags
        return df
    
    def handle_outliers(self, df: pd.DataFrame, 
                       method: str = "cap",
                       columns: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Handle outliers by capping or removing
        
        Args:
            df: Input DataFrame
            method: Handling method ('cap', 'remove', 'winsorize')
            columns: Columns to process (None = all numeric)
        
        Returns:
            DataFrame with outliers handled
        """
        df = df.copy()
        
        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns.tolist()
        
        for col in columns:
            if col not in df.columns:
                continue
            
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            if method == "cap":
                df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)
            elif method == "remove":
                df = df[(df[col] >= lower_bound) & (df[col] <= upper_bound)]
            elif method == "winsorize":
                # Cap at 1st and 99th percentile
                p1 = df[col].quantile(0.01)
                p99 = df[col].quantile(0.99)
                df[col] = df[col].clip(lower=p1, upper=p99)
        
        logger.info(f"Handled outliers using {method} method")
        return df
    
    def normalize_features(self, df: pd.DataFrame, 
                          columns: Optional[List[str]] = None,
                          fit: bool = True) -> pd.DataFrame:
        """
        Normalize numeric features
        
        Args:
            df: Input DataFrame
            columns: Columns to normalize (None = all numeric)
            fit: Whether to fit the scaler (True for training, False for prediction)
        
        Returns:
            DataFrame with normalized features
        """
        df = df.copy()
        
        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Exclude date and coordinate columns
        exclude = ["date", "latitude", "longitude", "is_outlier"]
        columns = [col for col in columns if col not in exclude]
        
        if not columns:
            logger.warning("No columns to normalize")
            return df
        
        if fit or not self.is_fitted:
            df[columns] = self.scaler.fit_transform(df[columns])
            self.is_fitted = True
        else:
            df[columns] = self.scaler.transform(df[columns])
        
        logger.info(f"Normalized {len(columns)} columns using {self.normalize_method}")
        return df
    
    def merge_datasets(self, epidemic_df: pd.DataFrame,
                      weather_df: Optional[pd.DataFrame] = None,
                      population_df: Optional[pd.DataFrame] = None,
                      mobility_df: Optional[pd.DataFrame] = None,
                      merge_method: str = "spatial_temporal") -> pd.DataFrame:
        """
        Merge multiple datasets by location and date
        
        Args:
            epidemic_df: Main epidemic dataset
            weather_df: Weather data
            population_df: Population data
            mobility_df: Mobility data
            merge_method: Merge method ('spatial_temporal', 'spatial', 'temporal')
        
        Returns:
            Merged DataFrame
        """
        df = epidemic_df.copy()
        
        # Merge weather data
        if weather_df is not None and not weather_df.empty:
            df = self._merge_spatial_temporal(df, weather_df, prefix="weather_")
        
        # Merge population data (spatial only)
        if population_df is not None and not population_df.empty:
            df = self._merge_spatial(df, population_df, prefix="pop_")
        
        # Merge mobility data
        if mobility_df is not None and not mobility_df.empty:
            df = self._merge_spatial_temporal(df, mobility_df, prefix="mobility_")
        
        logger.info(f"Merged datasets: {len(df)} rows, {len(df.columns)} columns")
        return df
    
    def _merge_spatial_temporal(self, df1: pd.DataFrame, df2: pd.DataFrame, 
                               prefix: str = "", tolerance_days: int = 1,
                               tolerance_km: float = 50.0) -> pd.DataFrame:
        """
        Merge datasets by spatial and temporal proximity
        
        Args:
            df1: First DataFrame
            df2: Second DataFrame
            prefix: Prefix for merged columns
            tolerance_days: Maximum days difference for temporal merge
            tolerance_km: Maximum distance in km for spatial merge
        
        Returns:
            Merged DataFrame
        """
        from utils.helpers import calculate_haversine_distance
        
        # Ensure date columns are datetime
        if "date" in df1.columns:
            df1["date"] = pd.to_datetime(df1["date"])
        if "date" in df2.columns:
            df2["date"] = pd.to_datetime(df2["date"])
        
        # For efficiency, use approximate spatial merge
        # Round coordinates to reduce merge complexity
        df1["lat_round"] = df1["latitude"].round(1)
        df1["lon_round"] = df1["longitude"].round(1)
        
        if "date" in df2.columns:
            df2["lat_round"] = df2["latitude"].round(1)
            df2["lon_round"] = df2["longitude"].round(1)
            df2["date_round"] = df2["date"].dt.date
            
            df1["date_round"] = df1["date"].dt.date
            
            # Merge on rounded coordinates and date
            merged = df1.merge(
                df2,
                on=["lat_round", "lon_round", "date_round"],
                how="left",
                suffixes=("", f"_{prefix}")
            )
        else:
            # Spatial only merge
            merged = df1.merge(
                df2,
                on=["lat_round", "lon_round"],
                how="left",
                suffixes=("", f"_{prefix}")
            )
        
        # Clean up temporary columns
        merged = merged.drop(columns=["lat_round", "lon_round"], errors="ignore")
        if "date_round" in merged.columns:
            merged = merged.drop(columns=["date_round"])
        
        # Rename merged columns with prefix
        if prefix:
            rename_dict = {col: f"{prefix}{col}" for col in df2.columns 
                          if col not in ["latitude", "longitude", "date", "lat_round", "lon_round", "date_round"]}
            merged = merged.rename(columns=rename_dict)
        
        return merged
    
    def _merge_spatial(self, df1: pd.DataFrame, df2: pd.DataFrame, 
                      prefix: str = "") -> pd.DataFrame:
        """
        Merge datasets by spatial proximity only
        
        Args:
            df1: First DataFrame
            df2: Second DataFrame
            prefix: Prefix for merged columns
        
        Returns:
            Merged DataFrame
        """
        # Round coordinates for approximate merge
        df1["lat_round"] = df1["latitude"].round(1)
        df1["lon_round"] = df1["longitude"].round(1)
        df2["lat_round"] = df2["latitude"].round(1)
        df2["lon_round"] = df2["longitude"].round(1)
        
        merged = df1.merge(
            df2,
            on=["lat_round", "lon_round"],
            how="left",
            suffixes=("", f"_{prefix}")
        )
        
        # Clean up
        merged = merged.drop(columns=["lat_round", "lon_round"], errors="ignore")
        
        # Rename merged columns
        if prefix:
            rename_dict = {col: f"{prefix}{col}" for col in df2.columns 
                          if col not in ["latitude", "longitude", "lat_round", "lon_round"]}
            merged = merged.rename(columns=rename_dict)
        
        return merged
    
    def prepare_time_series(self, df: pd.DataFrame,
                           target_column: str,
                           date_column: str = "date",
                           location_columns: Optional[List[str]] = None,
                           sequence_length: int = 14) -> tuple:
        """
        Prepare data for time-series models (LSTM)
        
        Args:
            df: Input DataFrame
            target_column: Column to predict
            date_column: Date column name
            location_columns: Columns to group by (e.g., ['latitude', 'longitude'])
            sequence_length: Length of input sequences
        
        Returns:
            Tuple of (X, y) arrays for LSTM
        """
        df = df.copy()
        df = df.sort_values([date_column] + (location_columns or []))
        
        # Group by location if specified
        if location_columns:
            groups = df.groupby(location_columns)
        else:
            groups = [("all", df)]
        
        X_sequences = []
        y_values = []
        
        for group_name, group_df in groups:
            values = group_df[target_column].values
            
            # Create sequences
            for i in range(len(values) - sequence_length):
                X_sequences.append(values[i:i + sequence_length])
                y_values.append(values[i + sequence_length])
        
        X = np.array(X_sequences)
        y = np.array(y_values)
        
        # Reshape for LSTM: (samples, timesteps, features)
        X = X.reshape((X.shape[0], X.shape[1], 1))
        
        logger.info(f"Prepared time-series: {len(X)} sequences of length {sequence_length}")
        return X, y

