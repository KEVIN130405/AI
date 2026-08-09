"""
Risk scoring engine with weighted formula combining multiple factors
"""

import pandas as pd
import numpy as np
from typing import Optional, Dict, List
import logging
from utils.config import RISK_WEIGHTS
from utils.helpers import safe_divide, logger

logger = logging.getLogger(__name__)


class RiskScorer:
    """Risk scoring engine for epidemic prediction"""
    
    def __init__(self, weights: Optional[Dict[str, float]] = None):
        """
        Initialize risk scorer
        
        Args:
            weights: Dictionary of feature weights (None = use default)
        """
        self.weights = weights or RISK_WEIGHTS.copy()
        self._normalize_weights()
    
    def _normalize_weights(self) -> None:
        """Normalize weights to sum to 1.0"""
        total = sum(self.weights.values())
        if total > 0:
            self.weights = {k: v / total for k, v in self.weights.items()}
        logger.info(f"Risk weights normalized: {self.weights}")
    
    def calculate_risk_score(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate composite risk score for each region
        
        Args:
            df: Input DataFrame with feature columns
        
        Returns:
            DataFrame with risk_score column added
        """
        df = df.copy()
        
        # Normalize individual factors (0-1 scale)
        factors = {}
        
        # Growth rate factor
        if "growth_rate_7d" in df.columns:
            growth = df["growth_rate_7d"].abs()
            factors["growth_rate"] = np.clip(growth / (growth.quantile(0.95) + 1e-6), 0, 1)
        elif "daily_growth" in df.columns:
            growth = df["daily_growth"].abs()
            factors["growth_rate"] = np.clip(growth / (growth.quantile(0.95) + 1e-6), 0, 1)
        else:
            factors["growth_rate"] = 0.0
        
        # Population density factor
        if "pop_population_density" in df.columns:
            density = df["pop_population_density"]
            factors["population_density"] = np.clip(
                density / (density.quantile(0.95) + 1e-6), 0, 1
            )
        elif "density_normalized" in df.columns:
            factors["population_density"] = df["density_normalized"]
        else:
            factors["population_density"] = 0.0
        
        # Climate factor
        if "climate_factor" in df.columns:
            # Invert: lower climate_factor = higher risk
            factors["climate_factor"] = 1.0 - df["climate_factor"]
        else:
            factors["climate_factor"] = 0.0
        
        # Mobility impact factor
        if "mobility_impact" in df.columns:
            # Negative mobility (reduced movement) = lower transmission risk
            mobility = df["mobility_impact"]
            factors["mobility_impact"] = np.clip(
                (mobility - mobility.min()) / (mobility.max() - mobility.min() + 1e-6), 0, 1
            )
        else:
            factors["mobility_impact"] = 0.0
        
        # Transmission rate factor
        if "transmission_rate" in df.columns:
            trans_rate = df["transmission_rate"]
            factors["transmission_rate"] = np.clip(
                trans_rate / (trans_rate.quantile(0.95) + 1e-6), 0, 1
            )
        else:
            factors["transmission_rate"] = 0.0
        
        # Calculate weighted risk score
        risk_score = np.zeros(len(df))
        for factor_name, weight in self.weights.items():
            if factor_name in factors:
                risk_score += weight * factors[factor_name]
        
        # Clip to [0, 1]
        risk_score = np.clip(risk_score, 0, 1)
        
        df["risk_score"] = risk_score
        
        # Add risk class labels
        df["risk_class"] = self._classify_risk(risk_score)
        
        logger.info(f"Calculated risk scores: mean={risk_score.mean():.3f}, max={risk_score.max():.3f}")
        
        return df
    
    def _classify_risk(self, risk_scores: np.ndarray) -> np.ndarray:
        """
        Classify risk scores into Low/Medium/High
        
        Args:
            risk_scores: Array of risk scores
        
        Returns:
            Array of risk class labels (0=Low, 1=Medium, 2=High)
        """
        from utils.config import RISK_CLASSES
        
        labels = np.zeros_like(risk_scores, dtype=int)
        labels[risk_scores >= RISK_CLASSES["low"]] = 1  # Medium
        labels[risk_scores >= RISK_CLASSES["medium"]] = 2  # High
        
        return labels
    
    def get_regional_risks(self, df: pd.DataFrame,
                          group_by: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Calculate risk scores aggregated by region
        
        Args:
            df: Input DataFrame
            group_by: Columns to group by (None = use latitude/longitude rounding)
        
        Returns:
            DataFrame with regional risk scores
        """
        df = df.copy()
        
        if group_by is None:
            # Group by rounded coordinates
            df["lat_round"] = df["latitude"].round(1)
            df["lon_round"] = df["longitude"].round(1)
            group_by = ["lat_round", "lon_round"]
        
        # Aggregate by region
        regional = df.groupby(group_by).agg({
            "risk_score": ["mean", "max", "count"],
            "latitude": "mean",
            "longitude": "mean",
            "cases": "sum" if "cases" in df.columns else "count"
        }).reset_index()
        
        # Flatten column names
        regional.columns = [
            col[0] if col[1] == "" else f"{col[0]}_{col[1]}"
            for col in regional.columns
        ]
        
        # Rename for clarity
        regional = regional.rename(columns={
            "risk_score_mean": "avg_risk_score",
            "risk_score_max": "max_risk_score",
            "risk_score_count": "data_points"
        })
        
        # Classify regional risk
        regional["risk_class"] = self._classify_risk(regional["avg_risk_score"].values)
        
        logger.info(f"Calculated regional risks for {len(regional)} regions")
        return regional
    
    def update_risk_weights(self, new_weights: Dict[str, float]) -> None:
        """
        Update risk score weights
        
        Args:
            new_weights: Dictionary of new weights
        """
        self.weights.update(new_weights)
        self._normalize_weights()
        logger.info(f"Updated risk weights: {self.weights}")
    
    def get_risk_trends(self, df: pd.DataFrame,
                        date_column: str = "date",
                        group_by: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Calculate temporal risk trends
        
        Args:
            df: Input DataFrame
            date_column: Name of date column
            group_by: Columns to group by for regional trends
        
        Returns:
            DataFrame with risk trends over time
        """
        df = df.copy()
        
        if date_column not in df.columns:
            logger.warning(f"Date column '{date_column}' not found")
            return pd.DataFrame()
        
        df[date_column] = pd.to_datetime(df[date_column])
        
        # Ensure risk scores are calculated
        if "risk_score" not in df.columns:
            df = self.calculate_risk_score(df)
        
        # Group by date and optionally location
        group_cols = [date_column]
        if group_by:
            group_cols.extend(group_by)
        
        trends = df.groupby(group_cols).agg({
            "risk_score": ["mean", "std", "count"],
            "cases": "sum" if "cases" in df.columns else "count"
        }).reset_index()
        
        # Flatten column names
        trends.columns = [
            col[0] if col[1] == "" else f"{col[0]}_{col[1]}"
            for col in trends.columns
        ]
        
        trends = trends.rename(columns={
            "risk_score_mean": "avg_risk",
            "risk_score_std": "risk_std",
            "risk_score_count": "data_points"
        })
        
        # Calculate risk change
        trends["risk_change"] = trends["avg_risk"].pct_change().fillna(0)
        
        logger.info(f"Calculated risk trends for {len(trends)} time periods")
        return trends

