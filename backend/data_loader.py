"""
Data loading utilities for epidemic datasets
Supports multiple diseases and external data sources
"""

import os
import pandas as pd
import numpy as np
import requests
from typing import Optional, Dict, List, Any
import logging
from utils.config import RAW_DATA_DIR, EXTERNAL_DATA_DIR, get_disease_config
from utils.helpers import validate_dataframe, ensure_directory, logger

logger = logging.getLogger(__name__)


class DataLoader:
    """Modular data loader for epidemic datasets"""
    
    def __init__(self, disease: str = "covid19"):
        """
        Initialize data loader for a specific disease
        
        Args:
            disease: Disease identifier (covid19, dengue, malaria)
        """
        self.disease = disease.lower()
        self.config = get_disease_config(self.disease)
        ensure_directory(RAW_DATA_DIR)
        ensure_directory(EXTERNAL_DATA_DIR)
    
    def load_from_csv(self, filepath: str, **kwargs) -> pd.DataFrame:
        """
        Load data from CSV file
        
        Args:
            filepath: Path to CSV file
            **kwargs: Additional arguments for pd.read_csv
        
        Returns:
            Loaded DataFrame
        """
        try:
            df = pd.read_csv(filepath, **kwargs)
            logger.info(f"Loaded {len(df)} rows from {filepath}")
            return df
        except Exception as e:
            logger.error(f"Error loading CSV {filepath}: {e}")
            raise
    
    def load_epidemic_data(self, filepath: Optional[str] = None) -> pd.DataFrame:
        """
        Load epidemic case data
        
        Args:
            filepath: Optional path to data file. If None, tries default location
        
        Returns:
            DataFrame with epidemic data
        """
        if filepath is None:
            filepath = os.path.join(RAW_DATA_DIR, f"{self.disease}_cases.csv")
        
        if not os.path.exists(filepath):
            logger.warning(f"Data file not found: {filepath}. Creating sample data.")
            return self._create_sample_data()
        
        df = self.load_from_csv(filepath)
        
        # Validate required columns
        required_cols = ["date", "latitude", "longitude", self.config["case_column"]]
        if not validate_dataframe(df, required_cols):
            logger.warning("Missing required columns, attempting to infer structure")
            df = self._infer_structure(df)
        
        # Convert date column
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])
        
        return df
    
    def fetch_covid19_data(self, source: str = "jhu") -> pd.DataFrame:
        """
        Fetch COVID-19 data from external API
        
        Args:
            source: Data source (jhu, who)
        
        Returns:
            DataFrame with COVID-19 data
        """
        if source == "jhu":
            return self._fetch_jhu_data()
        elif source == "who":
            return self._fetch_who_data()
        else:
            logger.warning(f"Unknown source: {source}")
            return self._create_sample_data()
    
    def _fetch_jhu_data(self) -> pd.DataFrame:
        """Fetch data from JHU CSSE repository"""
        try:
            # Try to fetch confirmed cases
            url = "https://raw.githubusercontent.com/CSSEGISandData/COVID-19/master/csse_covid_19_data/csse_covid_19_time_series/time_series_covid19_confirmed_global.csv"
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            
            df = pd.read_csv(url)
            
            # Transform from wide to long format
            id_vars = ["Province/State", "Country/Region", "Lat", "Long"]
            df = df.melt(id_vars=id_vars, var_name="date", value_name="cases")
            
            # Rename columns
            df = df.rename(columns={
                "Province/State": "province",
                "Country/Region": "country",
                "Lat": "latitude",
                "Long": "longitude"
            })
            
            df["date"] = pd.to_datetime(df["date"])
            df["disease"] = "covid19"
            
            logger.info(f"Fetched {len(df)} rows from JHU")
            return df
            
        except Exception as e:
            logger.error(f"Error fetching JHU data: {e}")
            logger.info("Falling back to sample data")
            return self._create_sample_data()
    
    def _fetch_who_data(self) -> pd.DataFrame:
        """Fetch data from WHO (placeholder - requires API key)"""
        logger.warning("WHO API requires authentication. Using sample data.")
        return self._create_sample_data()
    
    def load_weather_data(self, filepath: Optional[str] = None) -> pd.DataFrame:
        """
        Load weather/climate data
        
        Args:
            filepath: Optional path to weather data file
        
        Returns:
            DataFrame with weather data
        """
        if filepath is None:
            filepath = os.path.join(EXTERNAL_DATA_DIR, "weather.csv")
        
        if not os.path.exists(filepath):
            logger.warning(f"Weather data not found: {filepath}")
            return self._create_sample_weather_data()
        
        df = self.load_from_csv(filepath)
        
        # Ensure date column exists
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])
        
        return df
    
    def load_population_data(self, filepath: Optional[str] = None) -> pd.DataFrame:
        """
        Load population density data
        
        Args:
            filepath: Optional path to population data file
        
        Returns:
            DataFrame with population data
        """
        if filepath is None:
            filepath = os.path.join(EXTERNAL_DATA_DIR, "population.csv")
        
        if not os.path.exists(filepath):
            logger.warning(f"Population data not found: {filepath}")
            return self._create_sample_population_data()
        
        df = self.load_from_csv(filepath)
        return df
    
    def load_mobility_data(self, filepath: Optional[str] = None) -> pd.DataFrame:
        """
        Load mobility data (if available)
        
        Args:
            filepath: Optional path to mobility data file
        
        Returns:
            DataFrame with mobility data
        """
        if filepath is None:
            filepath = os.path.join(EXTERNAL_DATA_DIR, "mobility.csv")
        
        if not os.path.exists(filepath):
            logger.info("Mobility data not available")
            return pd.DataFrame()
        
        df = self.load_from_csv(filepath)
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])
        
        return df
    
    def _create_sample_data(self, n_samples: int = 1000) -> pd.DataFrame:
        """
        Create sample epidemic data for testing/demo
        
        Args:
            n_samples: Number of samples to generate
        
        Returns:
            Sample DataFrame
        """
        np.random.seed(42)
        dates = pd.date_range(start="2020-01-01", end="2023-12-31", freq="D")
        
        # Generate sample locations (global distribution)
        lats = np.random.uniform(-60, 60, n_samples)
        lons = np.random.uniform(-180, 180, n_samples)
        
        # Generate sample cases with some temporal trend
        base_cases = np.random.poisson(10, n_samples)
        trend = np.linspace(0, 2, n_samples)
        cases = (base_cases * trend).astype(int)
        
        df = pd.DataFrame({
            "date": np.random.choice(dates, n_samples),
            "latitude": lats,
            "longitude": lons,
            self.config["case_column"]: cases,
            "country": np.random.choice(["USA", "India", "Brazil", "UK", "Germany"], n_samples),
            "disease": self.disease
        })
        
        logger.info(f"Created {len(df)} sample data points")
        return df
    
    def _create_sample_weather_data(self) -> pd.DataFrame:
        """Create sample weather data"""
        np.random.seed(42)
        dates = pd.date_range(start="2020-01-01", end="2023-12-31", freq="D")
        
        # Sample locations
        locations = [(lat, lon) for lat in range(-60, 61, 10) for lon in range(-180, 181, 20)]
        
        data = []
        for date in dates:
            for lat, lon in locations:
                data.append({
                    "date": date,
                    "latitude": lat,
                    "longitude": lon,
                    "temperature": np.random.normal(20, 10),
                    "humidity": np.random.uniform(30, 90),
                    "precipitation": np.random.exponential(2)
                })
        
        df = pd.DataFrame(data)
        logger.info(f"Created {len(df)} sample weather data points")
        return df
    
    def _create_sample_population_data(self) -> pd.DataFrame:
        """Create sample population data"""
        np.random.seed(42)
        
        # Sample locations
        locations = [(lat, lon) for lat in range(-60, 61, 10) for lon in range(-180, 181, 20)]
        
        data = []
        for lat, lon in locations:
            data.append({
                "latitude": lat,
                "longitude": lon,
                "population_density": np.random.uniform(10, 10000),
                "total_population": np.random.uniform(10000, 10000000)
            })
        
        df = pd.DataFrame(data)
        logger.info(f"Created {len(df)} sample population data points")
        return df
    
    def _infer_structure(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Attempt to infer and restructure DataFrame
        
        Args:
            df: Input DataFrame
        
        Returns:
            Restructured DataFrame
        """
        # Try to find date-like columns
        date_cols = [col for col in df.columns if 'date' in col.lower() or 'time' in col.lower()]
        if date_cols:
            df = df.rename(columns={date_cols[0]: "date"})
        
        # Try to find location columns
        lat_cols = [col for col in df.columns if 'lat' in col.lower()]
        lon_cols = [col for col in df.columns if 'lon' in col.lower() or 'lng' in col.lower()]
        
        if lat_cols:
            df = df.rename(columns={lat_cols[0]: "latitude"})
        if lon_cols:
            df = df.rename(columns={lon_cols[0]: "longitude"})
        
        # Try to find case columns
        case_cols = [col for col in df.columns if 'case' in col.lower() or 'count' in col.lower()]
        if case_cols and self.config["case_column"] not in df.columns:
            df = df.rename(columns={case_cols[0]: self.config["case_column"]})
        
        return df
    
    def validate_schema(self, df: pd.DataFrame, schema: Dict[str, Any]) -> bool:
        """
        Validate DataFrame against a schema
        
        Args:
            df: DataFrame to validate
            schema: Schema definition with column names and types
        
        Returns:
            True if valid
        """
        for col, dtype in schema.items():
            if col not in df.columns:
                logger.error(f"Missing column: {col}")
                return False
            # Type checking could be added here
        return True

