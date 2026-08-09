"""
Utility functions for the Epidemic Prediction System
"""

import logging
import os
from datetime import datetime, timedelta
from typing import Optional, Tuple
import pandas as pd
import numpy as np
from utils.config import LOG_CONFIG

# Setup logging
os.makedirs(os.path.dirname(LOG_CONFIG["file"]), exist_ok=True)
logging.basicConfig(
    level=getattr(logging, LOG_CONFIG["level"]),
    format=LOG_CONFIG["format"],
    handlers=[
        logging.FileHandler(LOG_CONFIG["file"]),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def format_date(date_str: str, format_in: str = "%Y-%m-%d", format_out: str = "%Y-%m-%d") -> str:
    """
    Format date string from one format to another
    
    Args:
        date_str: Input date string
        format_in: Input date format
        format_out: Output date format
    
    Returns:
        Formatted date string
    """
    try:
        date_obj = datetime.strptime(date_str, format_in)
        return date_obj.strftime(format_out)
    except ValueError as e:
        logger.warning(f"Date formatting error: {e}")
        return date_str


def parse_date(date_input) -> Optional[datetime]:
    """
    Parse various date input formats to datetime object
    
    Args:
        date_input: Date input (string, datetime, or pandas Timestamp)
    
    Returns:
        Datetime object or None
    """
    if isinstance(date_input, datetime):
        return date_input
    if isinstance(date_input, pd.Timestamp):
        return date_input.to_pydatetime()
    if isinstance(date_input, str):
        try:
            return pd.to_datetime(date_input).to_pydatetime()
        except:
            logger.warning(f"Could not parse date: {date_input}")
            return None
    return None


def convert_coordinates(lat: float, lon: float, 
                       from_crs: str = "EPSG:4326",
                       to_crs: str = "EPSG:3857") -> Tuple[float, float]:
    """
    Convert coordinates between coordinate reference systems
    
    Args:
        lat: Latitude
        lon: Longitude
        from_crs: Source CRS
        to_crs: Target CRS
    
    Returns:
        Tuple of (x, y) coordinates in target CRS
    """
    try:
        from pyproj import Transformer
        transformer = Transformer.from_crs(from_crs, to_crs, always_xy=True)
        x, y = transformer.transform(lon, lat)
        return (x, y)
    except ImportError:
        logger.warning("pyproj not available, returning original coordinates")
        return (lon, lat)
    except Exception as e:
        logger.error(f"Coordinate conversion error: {e}")
        return (lon, lat)


def validate_dataframe(df: pd.DataFrame, required_columns: list) -> bool:
    """
    Validate that DataFrame contains required columns
    
    Args:
        df: DataFrame to validate
        required_columns: List of required column names
    
    Returns:
        True if valid, False otherwise
    """
    missing = set(required_columns) - set(df.columns)
    if missing:
        logger.error(f"Missing required columns: {missing}")
        return False
    return True


def calculate_haversine_distance(lat1: float, lon1: float, 
                                 lat2: float, lon2: float) -> float:
    """
    Calculate distance between two points using Haversine formula
    
    Args:
        lat1, lon1: First point coordinates
        lat2, lon2: Second point coordinates
    
    Returns:
        Distance in kilometers
    """
    R = 6371  # Earth radius in km
    
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    
    a = (np.sin(dlat / 2) ** 2 + 
         np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * 
         np.sin(dlon / 2) ** 2)
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    
    return R * c


def safe_divide(numerator, denominator, default: float = 0.0):
    """
    Safe division that handles zero denominators.
    Works with scalars, numpy arrays, and pandas Series.
    
    Args:
        numerator: Numerator value(s)
        denominator: Denominator value(s)
        default: Default value if denominator is zero
    
    Returns:
        Division result or default
    """
    # Handle array-like (pandas Series, numpy arrays)
    if hasattr(denominator, "__len__") and not isinstance(denominator, str):
        denom_arr = np.asarray(denominator)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.asarray(numerator, dtype=float) / denom_arr
            mask = (denom_arr == 0) | np.isnan(denom_arr)
        result = np.where(mask, default, result)
        if hasattr(denominator, "index"):
            return pd.Series(result, index=denominator.index)
        return result
    # Handle scalars
    if denominator == 0 or (isinstance(denominator, float) and np.isnan(denominator)):
        return default
    return numerator / denominator


def create_date_range(start_date: str, end_date: str, freq: str = "D") -> pd.DatetimeIndex:
    """
    Create a date range between start and end dates
    
    Args:
        start_date: Start date string
        end_date: End date string
        freq: Frequency (D=daily, W=weekly, etc.)
    
    Returns:
        DatetimeIndex
    """
    start = pd.to_datetime(start_date)
    end = pd.to_datetime(end_date)
    return pd.date_range(start=start, end=end, freq=freq)


def ensure_directory(path: str) -> None:
    """
    Ensure a directory exists, create if it doesn't
    
    Args:
        path: Directory path
    """
    os.makedirs(path, exist_ok=True)


def log_function_call(func_name: str, **kwargs):
    """
    Log function call with parameters
    
    Args:
        func_name: Function name
        **kwargs: Function parameters
    """
    logger.debug(f"Calling {func_name} with parameters: {kwargs}")

