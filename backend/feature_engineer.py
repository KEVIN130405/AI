"""
Feature engineering for epidemic prediction
Computes growth rates, transmission rates, climate factors, etc.
"""

import pandas as pd
import numpy as np
from typing import Optional, List, Dict
import logging
from utils.config import FEATURE_CONFIG
from utils.helpers import safe_divide, logger

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Feature engineering for epidemic datasets"""
    
    def __init__(self):
        """Initialize feature engineer"""
        self.config = FEATURE_CONFIG
    
    def calculate_growth_rate(self, df: pd.DataFrame,
                             case_column: str = "cases",
                             window: Optional[int] = None) -> pd.DataFrame:
        """
        Calculate infection growth rate
        
        Args:
            df: Input DataFrame
            case_column: Column with case counts
            window: Window size in days (None = use config default)
        
        Returns:
            DataFrame with growth rate features
        """
        df = df.copy()
        window = window or self.config["growth_rate_window"]
        
        # Sort by date
        if "date" in df.columns:
            df = df.sort_values("date")
        
        # Daily growth rate
        df["daily_growth"] = df[case_column].pct_change()
        df["daily_growth"] = df["daily_growth"].fillna(0)
        
        # Rolling growth rate
        df[f"growth_rate_{window}d"] = df[case_column].pct_change(periods=window)
        df[f"growth_rate_{window}d"] = df[f"growth_rate_{window}d"].fillna(0)
        
        # Exponential growth rate (log difference)
        df["log_cases"] = np.log1p(df[case_column])
        df["log_growth"] = df["log_cases"].diff()
        df["log_growth"] = df["log_growth"].fillna(0)
        
        # Moving average growth
        df[f"ma_growth_{window}d"] = df["daily_growth"].rolling(window=window, min_periods=1).mean()
        
        logger.info(f"Calculated growth rate features with window={window}")
        return df
    
    def compute_transmission_rate(self, df: pd.DataFrame,
                                  case_column: str = "cases",
                                  window: Optional[int] = None) -> pd.DataFrame:
        """
        Estimate transmission rate (R0 approximation)
        
        Args:
            df: Input DataFrame
            case_column: Column with case counts
            window: Window size for R0 calculation
        
        Returns:
            DataFrame with transmission rate features
        """
        df = df.copy()
        window = window or self.config["transmission_window"]
        
        if "date" in df.columns:
            df = df.sort_values("date")
        
        # Calculate new cases
        df["new_cases"] = df[case_column].diff().fillna(0)
        df["new_cases"] = df["new_cases"].clip(lower=0)
        
        # Simple R0 approximation: ratio of new cases in current period vs previous period
        df["transmission_rate"] = safe_divide(
            df["new_cases"].rolling(window=window, min_periods=1).sum(),
            df["new_cases"].shift(window).rolling(window=window, min_periods=1).sum(),
            default=1.0
        )
        
        # Smoothed transmission rate
        df["transmission_rate_smooth"] = df["transmission_rate"].rolling(window=7, min_periods=1).mean()
        
        # Doubling time (days to double cases)
        growth = df["daily_growth"] if "daily_growth" in df.columns else df[case_column].pct_change()
        df["doubling_time"] = safe_divide(np.log(2), growth, default=np.inf)
        df["doubling_time"] = df["doubling_time"].replace([np.inf, -np.inf], np.nan)
        df["doubling_time"] = df["doubling_time"].clip(lower=0, upper=365)
        
        logger.info("Computed transmission rate features")
        return df
    
    def extract_climate_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract climate impact factors from weather data
        
        Args:
            df: Input DataFrame with weather columns
        
        Returns:
            DataFrame with climate features
        """
        df = df.copy()
        
        # Temperature features
        if "weather_temperature" in df.columns:
            temp = df["weather_temperature"]
            # Optimal temperature range for many diseases (15-25°C)
            df["temp_optimal"] = ((temp >= 15) & (temp <= 25)).astype(int)
            df["temp_extreme"] = ((temp < 0) | (temp > 35)).astype(int)
            df["temp_deviation"] = np.abs(temp - 20)  # Deviation from optimal
        
        # Humidity features
        if "weather_humidity" in df.columns:
            humidity = df["weather_humidity"]
            # Optimal humidity (40-70%)
            df["humidity_optimal"] = ((humidity >= 40) & (humidity <= 70)).astype(int)
            df["humidity_high"] = (humidity > 80).astype(int)
        
        # Precipitation features
        if "weather_precipitation" in df.columns:
            precip = df["weather_precipitation"]
            df["precip_high"] = (precip > precip.quantile(0.75)).astype(int)
            df["precip_rolling_7d"] = precip.rolling(window=7, min_periods=1).sum()
        
        # Composite climate impact factor
        climate_factors = []
        if "temp_optimal" in df.columns:
            climate_factors.append(df["temp_optimal"])
        if "humidity_optimal" in df.columns:
            climate_factors.append(df["humidity_optimal"])
        
        if climate_factors:
            df["climate_factor"] = np.mean(climate_factors, axis=0)
        else:
            df["climate_factor"] = 0.5  # Neutral if no climate data
        
        logger.info("Extracted climate features")
        return df
    
    def calculate_mobility_impact(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate mobility impact score
        
        Args:
            df: Input DataFrame with mobility columns
        
        Returns:
            DataFrame with mobility impact features
        """
        df = df.copy()
        
        # Look for common mobility column names
        mobility_cols = [col for col in df.columns if "mobility" in col.lower()]
        
        if mobility_cols:
            # Average mobility across different types
            df["mobility_impact"] = df[mobility_cols].mean(axis=1)
            
            # Mobility change (negative = reduced mobility = lower transmission)
            for col in mobility_cols:
                df[f"{col}_change"] = df[col].pct_change().fillna(0)
            
            # Overall mobility trend
            df["mobility_trend"] = df["mobility_impact"].rolling(window=7, min_periods=1).mean()
        else:
            # Default neutral impact
            df["mobility_impact"] = 0.0
            df["mobility_trend"] = 0.0
        
        logger.info("Calculated mobility impact features")
        return df
    
    def calculate_population_vulnerability(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate population vulnerability index
        
        Args:
            df: Input DataFrame with population columns
        
        Returns:
            DataFrame with vulnerability features
        """
        df = df.copy()
        
        # Population density impact
        if "pop_population_density" in df.columns:
            density = df["pop_population_density"]
            # Normalize density (0-1 scale)
            max_density = density.quantile(0.95)  # Use 95th percentile to avoid outliers
            df["density_normalized"] = np.clip(density / max_density, 0, 1)
            
            # High density flag
            df["high_density"] = (density > density.quantile(0.75)).astype(int)
        else:
            df["density_normalized"] = 0.5
            df["high_density"] = 0
        
        # Total population
        if "pop_total_population" in df.columns:
            pop = df["pop_total_population"]
            df["pop_large"] = (pop > pop.quantile(0.75)).astype(int)
        else:
            df["pop_large"] = 0
        
        # Cases per capita
        if "cases" in df.columns and "pop_total_population" in df.columns:
            df["cases_per_capita"] = safe_divide(
                df["cases"],
                df["pop_total_population"],
                default=0.0
            )
        else:
            df["cases_per_capita"] = 0.0
        
        # Vulnerability index (combination of factors)
        vulnerability_factors = [df["density_normalized"]]
        if "cases_per_capita" in df.columns:
            max_cases_pc = df["cases_per_capita"].quantile(0.95)
            if max_cases_pc > 0:
                vulnerability_factors.append(df["cases_per_capita"] / max_cases_pc)
        
        df["vulnerability_index"] = np.mean(vulnerability_factors, axis=0)
        
        logger.info("Calculated population vulnerability features")
        return df
    
    def create_temporal_features(self, df: pd.DataFrame,
                                date_column: str = "date") -> pd.DataFrame:
        """
        Create temporal features (day of week, month, seasonality)
        
        Args:
            df: Input DataFrame
            date_column: Name of date column
        
        Returns:
            DataFrame with temporal features
        """
        df = df.copy()
        
        if date_column not in df.columns:
            logger.warning(f"Date column '{date_column}' not found")
            return df
        
        df[date_column] = pd.to_datetime(df[date_column])
        
        # Day of week (0=Monday, 6=Sunday)
        df["day_of_week"] = df[date_column].dt.dayofweek
        df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
        
        # Month
        df["month"] = df[date_column].dt.month
        df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
        df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
        
        # Day of year (for seasonality)
        df["day_of_year"] = df[date_column].dt.dayofyear
        df["day_of_year_sin"] = np.sin(2 * np.pi * df["day_of_year"] / 365.25)
        df["day_of_year_cos"] = np.cos(2 * np.pi * df["day_of_year"] / 365.25)
        
        # Week of year
        df["week_of_year"] = df[date_column].dt.isocalendar().week
        
        # Quarter
        df["quarter"] = df[date_column].dt.quarter
        
        # Days since start
        if len(df) > 0:
            df["days_since_start"] = (df[date_column] - df[date_column].min()).dt.days
        
        logger.info("Created temporal features")
        return df
    
    def generate_lag_features(self, df: pd.DataFrame,
                             columns: List[str],
                             lags: Optional[List[int]] = None) -> pd.DataFrame:
        """
        Generate lag features for time-series models
        
        Args:
            df: Input DataFrame
            columns: Columns to create lags for
            lags: List of lag periods (None = use config default)
        
        Returns:
            DataFrame with lag features
        """
        df = df.copy()
        lags = lags or self.config["lag_features"]
        
        if "date" in df.columns:
            df = df.sort_values("date")
        
        for col in columns:
            if col not in df.columns:
                continue
            
            for lag in lags:
                df[f"{col}_lag_{lag}"] = df[col].shift(lag)
        
        logger.info(f"Generated lag features for {len(columns)} columns with lags {lags}")
        return df
    
    def create_rolling_features(self, df: pd.DataFrame,
                               columns: List[str],
                               windows: Optional[List[int]] = None) -> pd.DataFrame:
        """
        Create rolling window features
        
        Args:
            df: Input DataFrame
            columns: Columns to create rolling features for
            windows: List of window sizes (None = use config default)
        
        Returns:
            DataFrame with rolling features
        """
        df = df.copy()
        windows = windows or self.config["rolling_windows"]
        
        if "date" in df.columns:
            df = df.sort_values("date")
        
        for col in columns:
            if col not in df.columns:
                continue
            
            for window in windows:
                # Rolling mean
                df[f"{col}_rolling_mean_{window}"] = df[col].rolling(window=window, min_periods=1).mean()
                
                # Rolling std
                df[f"{col}_rolling_std_{window}"] = df[col].rolling(window=window, min_periods=1).std().fillna(0)
                
                # Rolling max
                df[f"{col}_rolling_max_{window}"] = df[col].rolling(window=window, min_periods=1).max()
        
        logger.info(f"Created rolling features for {len(columns)} columns")
        return df
    
    def engineer_all_features(self, df: pd.DataFrame,
                              case_column: str = "cases") -> pd.DataFrame:
        """
        Apply all feature engineering steps
        
        Args:
            df: Input DataFrame
            case_column: Column with case counts
        
        Returns:
            DataFrame with all engineered features
        """
        logger.info("Starting comprehensive feature engineering")
        
        # Growth rate
        df = self.calculate_growth_rate(df, case_column)
        
        # Transmission rate
        df = self.compute_transmission_rate(df, case_column)
        
        # Climate features
        df = self.extract_climate_features(df)
        
        # Mobility features
        df = self.calculate_mobility_impact(df)
        
        # Population features
        df = self.calculate_population_vulnerability(df)
        
        # Temporal features
        df = self.create_temporal_features(df)
        
        # Lag features for key columns
        key_cols = [case_column, "daily_growth", "transmission_rate"]
        key_cols = [col for col in key_cols if col in df.columns]
        if key_cols:
            df = self.generate_lag_features(df, key_cols)
        
        # Rolling features
        if case_column in df.columns:
            df = self.create_rolling_features(df, [case_column])
        
        logger.info(f"Feature engineering complete: {len(df.columns)} total columns")
        return df

