"""
Early warning alert system with threshold-based notifications
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import List, Dict, Optional
import logging
import json
import os
from utils.config import ALERT_THRESHOLDS
from utils.helpers import logger, ensure_directory

logger = logging.getLogger(__name__)


class Alert:
    """Alert object"""
    
    def __init__(self, severity: str, message: str, location: str,
                 risk_score: float, timestamp: Optional[datetime] = None):
        """
        Initialize alert
        
        Args:
            severity: Alert severity (info, warning, critical)
            message: Alert message
            location: Location identifier
            risk_score: Risk score that triggered alert
            timestamp: Alert timestamp (None = now)
        """
        self.severity = severity
        self.message = message
        self.location = location
        self.risk_score = risk_score
        self.timestamp = timestamp or datetime.now()
        self.id = f"{self.severity}_{self.location}_{self.timestamp.strftime('%Y%m%d%H%M%S')}"
    
    def to_dict(self) -> Dict:
        """Convert alert to dictionary"""
        return {
            "id": self.id,
            "severity": self.severity,
            "message": self.message,
            "location": self.location,
            "risk_score": self.risk_score,
            "timestamp": self.timestamp.isoformat()
        }
    
    def __repr__(self) -> str:
        return f"Alert({self.severity}, {self.location}, {self.risk_score:.3f})"


class AlertSystem:
    """Early warning alert system"""
    
    def __init__(self, alert_file: Optional[str] = None):
        """
        Initialize alert system
        
        Args:
            alert_file: Path to alert log file (None = use default)
        """
        self.alert_file = alert_file or "logs/alerts.json"
        ensure_directory(os.path.dirname(self.alert_file))
        self.alerts = []
        self.thresholds = ALERT_THRESHOLDS.copy()
    
    def check_risk_thresholds(self, df: pd.DataFrame,
                             case_column: str = "cases") -> List[Alert]:
        """
        Check risk thresholds and generate alerts
        
        Args:
            df: Input DataFrame with risk scores
            case_column: Column with case counts
        
        Returns:
            List of generated alerts
        """
        alerts = []
        
        # Ensure risk_score column exists
        if "risk_score" not in df.columns:
            logger.warning("Risk scores not found, skipping alert generation")
            return alerts
        
        # Get latest data (most recent date)
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])
            latest_date = df["date"].max()
            df_latest = df[df["date"] == latest_date].copy()
        else:
            df_latest = df.copy()
        
        # Check each location
        for idx, row in df_latest.iterrows():
            risk_score = row["risk_score"]
            location = self._get_location_string(row)
            
            # Calculate new cases (if available)
            if case_column in df.columns:
                new_cases = row.get("new_cases", 0)
                if pd.isna(new_cases):
                    new_cases = 0
            else:
                new_cases = 0
            
            # Calculate growth rate
            growth_rate = row.get("daily_growth", 0) or row.get("growth_rate_7d", 0)
            if pd.isna(growth_rate):
                growth_rate = 0
            
            # Check critical threshold
            if (risk_score >= self.thresholds["critical"]["risk_score"] or
                new_cases >= self.thresholds["critical"]["new_cases"] or
                growth_rate >= self.thresholds["critical"]["growth_rate"]):
                
                alert = Alert(
                    severity="critical",
                    message=f"Critical risk detected: Risk score {risk_score:.3f}, "
                           f"New cases: {new_cases:.0f}, Growth rate: {growth_rate:.2%}",
                    location=location,
                    risk_score=risk_score
                )
                alerts.append(alert)
            
            # Check warning threshold
            elif (risk_score >= self.thresholds["warning"]["risk_score"] or
                  new_cases >= self.thresholds["warning"]["new_cases"] or
                  growth_rate >= self.thresholds["warning"]["growth_rate"]):
                
                alert = Alert(
                    severity="warning",
                    message=f"Warning: Elevated risk detected. Risk score {risk_score:.3f}, "
                           f"New cases: {new_cases:.0f}",
                    location=location,
                    risk_score=risk_score
                )
                alerts.append(alert)
            
            # Check info threshold
            elif risk_score >= self.thresholds["info"]["risk_score"]:
                alert = Alert(
                    severity="info",
                    message=f"Moderate risk level: Risk score {risk_score:.3f}",
                    location=location,
                    risk_score=risk_score
                )
                alerts.append(alert)
        
        logger.info(f"Generated {len(alerts)} alerts")
        return alerts
    
    def generate_alerts(self, df: pd.DataFrame,
                       case_column: str = "cases",
                       save: bool = True) -> List[Alert]:
        """
        Generate and save alerts
        
        Args:
            df: Input DataFrame
            case_column: Column with case counts
            save: Whether to save alerts to file
        
        Returns:
            List of generated alerts
        """
        alerts = self.check_risk_thresholds(df, case_column)
        
        # Filter duplicates (same location, same severity within time window)
        alerts = self._filter_duplicates(alerts)
        
        # Add to alert history
        self.alerts.extend(alerts)
        
        # Save to file
        if save and alerts:
            self._save_alerts(alerts)
        
        return alerts
    
    def _get_location_string(self, row: pd.Series) -> str:
        """Get location string from row"""
        location_parts = []
        
        if "country" in row and pd.notna(row["country"]):
            location_parts.append(str(row["country"]))
        if "province" in row and pd.notna(row["province"]):
            location_parts.append(str(row["province"]))
        if "latitude" in row and "longitude" in row:
            location_parts.append(f"({row['latitude']:.2f}, {row['longitude']:.2f})")
        
        return ", ".join(location_parts) if location_parts else "Unknown"
    
    def _filter_duplicates(self, alerts: List[Alert],
                          time_window_hours: int = 24) -> List[Alert]:
        """
        Filter duplicate alerts within time window
        
        Args:
            alerts: List of alerts
            time_window_hours: Time window in hours
        
        Returns:
            Filtered list of alerts
        """
        if not alerts:
            return alerts
        
        # Load existing alerts
        existing_alerts = self.get_active_alerts()
        
        # Filter new alerts
        filtered = []
        for alert in alerts:
            is_duplicate = False
            
            # Check against existing alerts
            for existing in existing_alerts:
                if (existing.location == alert.location and
                    existing.severity == alert.severity and
                    (alert.timestamp - existing.timestamp).total_seconds() < time_window_hours * 3600):
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                filtered.append(alert)
        
        return filtered
    
    def get_active_alerts(self, severity: Optional[str] = None,
                         hours: int = 24) -> List[Alert]:
        """
        Get active alerts within time window
        
        Args:
            severity: Filter by severity (None = all)
            hours: Time window in hours
        
        Returns:
            List of active alerts
        """
        # Load from file
        alerts = self._load_alerts()
        
        # Filter by time window
        cutoff_time = datetime.now() - timedelta(hours=hours)
        active = [a for a in alerts if a.timestamp >= cutoff_time]
        
        # Filter by severity
        if severity:
            active = [a for a in active if a.severity == severity]
        
        # Sort by timestamp (newest first)
        active.sort(key=lambda x: x.timestamp, reverse=True)
        
        return active
    
    def _save_alerts(self, alerts: List[Alert]) -> None:
        """Save alerts to file"""
        try:
            # Load existing alerts
            existing = self._load_alerts()
            
            # Add new alerts
            all_alerts = existing + alerts
            
            # Convert to dicts
            alert_dicts = [a.to_dict() for a in all_alerts]
            
            # Save to JSON
            with open(self.alert_file, "w") as f:
                json.dump(alert_dicts, f, indent=2, default=str)
            
            logger.info(f"Saved {len(alerts)} alerts to {self.alert_file}")
        except Exception as e:
            logger.error(f"Error saving alerts: {e}")
    
    def _load_alerts(self) -> List[Alert]:
        """Load alerts from file"""
        if not os.path.exists(self.alert_file):
            return []
        
        try:
            with open(self.alert_file, "r") as f:
                alert_dicts = json.load(f)
            
            alerts = []
            for ad in alert_dicts:
                alert = Alert(
                    severity=ad["severity"],
                    message=ad["message"],
                    location=ad["location"],
                    risk_score=ad["risk_score"],
                    timestamp=datetime.fromisoformat(ad["timestamp"])
                )
                alert.id = ad["id"]
                alerts.append(alert)
            
            return alerts
        except Exception as e:
            logger.error(f"Error loading alerts: {e}")
            return []
    
    def get_alert_summary(self) -> Dict[str, int]:
        """
        Get summary of active alerts by severity
        
        Returns:
            Dictionary with alert counts
        """
        active = self.get_active_alerts()
        
        summary = {
            "critical": len([a for a in active if a.severity == "critical"]),
            "warning": len([a for a in active if a.severity == "warning"]),
            "info": len([a for a in active if a.severity == "info"]),
            "total": len(active)
        }
        
        return summary

