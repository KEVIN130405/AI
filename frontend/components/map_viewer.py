"""
Folium-based interactive maps with heatmaps, hotspots, and risk zones
"""

import folium
from folium import plugins
import pandas as pd
import numpy as np
from typing import Optional, List, Dict
import logging
from utils.config import MAP_CONFIG
from utils.helpers import logger

logger = logging.getLogger(__name__)


class MapViewer:
    """Interactive map visualization for epidemic data"""
    
    def __init__(self, center: Optional[List[float]] = None, zoom: Optional[int] = None):
        """
        Initialize map viewer
        
        Args:
            center: Map center [lat, lon] (None = use default)
            zoom: Initial zoom level (None = use default)
        """
        self.config = MAP_CONFIG
        self.center = center or self.config["default_center"]
        self.zoom = zoom or self.config["default_zoom"]
        self.map = None
    
    def create_base_map(self) -> folium.Map:
        """
        Create base Folium map
        
        Returns:
            Folium map object
        """
        self.map = folium.Map(
            location=self.center,
            zoom_start=self.zoom,
            tiles=self.config["tile_layer"]
        )
        return self.map
    
    def create_risk_heatmap(self, df: pd.DataFrame,
                           latitude_col: str = "latitude",
                           longitude_col: str = "longitude",
                           weight_col: str = "risk_score") -> folium.Map:
        """
        Create risk score heatmap
        
        Args:
            df: DataFrame with coordinates and risk scores
            latitude_col: Name of latitude column
            longitude_col: Name of longitude column
            weight_col: Name of weight column (risk_score)
        
        Returns:
            Folium map with heatmap layer
        """
        if self.map is None:
            self.create_base_map()
        
        # Filter valid data
        valid_data = df[
            (df[latitude_col].notna()) &
            (df[longitude_col].notna()) &
            (df[weight_col].notna())
        ].copy()
        
        if len(valid_data) == 0:
            logger.warning("No valid data for heatmap")
            return self.map
        
        # Prepare heatmap data
        heat_data = [
            [row[latitude_col], row[longitude_col], row[weight_col]]
            for _, row in valid_data.iterrows()
        ]
        
        # Add heatmap layer
        plugins.HeatMap(
            heat_data,
            min_opacity=0.2,
            max_zoom=18,
            radius=self.config["heatmap_radius"],
            blur=self.config["heatmap_blur"],
            gradient={
                0.2: 'blue',
                0.4: 'cyan',
                0.6: 'lime',
                0.8: 'yellow',
                1.0: 'red'
            }
        ).add_to(self.map)
        
        logger.info(f"Added heatmap with {len(heat_data)} data points")
        return self.map
    
    def plot_hotspots(self, df: pd.DataFrame,
                      cluster_col: str = "cluster_label",
                      case_col: str = "cases",
                      severity_col: Optional[str] = None) -> folium.Map:
        """
        Plot DBSCAN hotspot clusters
        
        Args:
            df: DataFrame with cluster labels
            cluster_col: Name of cluster label column
            case_col: Name of case count column
            severity_col: Name of severity score column (optional)
        
        Returns:
            Folium map with hotspot markers
        """
        if self.map is None:
            self.create_base_map()
        
        # Filter hotspots (exclude noise points with label -1)
        hotspots = df[df[cluster_col] != -1].copy()
        
        if len(hotspots) == 0:
            logger.warning("No hotspots to plot")
            return self.map
        
        # Group by cluster
        for cluster_id in hotspots[cluster_col].unique():
            cluster_data = hotspots[hotspots[cluster_col] == cluster_id]
            
            # Calculate cluster center
            center_lat = cluster_data["latitude"].mean()
            center_lon = cluster_data["longitude"].mean()
            
            # Calculate cluster statistics
            total_cases = cluster_data[case_col].sum() if case_col in cluster_data.columns else len(cluster_data)
            severity = cluster_data[severity_col].mean() if severity_col and severity_col in cluster_data.columns else 0.5
            
            # Determine marker color based on severity
            if severity >= 0.7:
                color = "red"
                icon = "exclamation-triangle"
            elif severity >= 0.4:
                color = "orange"
                icon = "exclamation-circle"
            else:
                color = "yellow"
                icon = "info-sign"
            
            # Create marker
            popup_text = f"""
            <b>Hotspot Cluster {cluster_id}</b><br>
            Total Cases: {total_cases:,.0f}<br>
            Severity: {severity:.2f}<br>
            Points: {len(cluster_data)}
            """
            
            folium.Marker(
                location=[center_lat, center_lon],
                popup=folium.Popup(popup_text, max_width=200),
                icon=folium.Icon(color=color, icon=icon, prefix="fa")
            ).add_to(self.map)
            
            # Add circle for cluster extent
            max_distance = self._calculate_cluster_radius(cluster_data)
            folium.Circle(
                location=[center_lat, center_lon],
                radius=max_distance * 1000,  # Convert to meters
                popup=f"Cluster {cluster_id} extent",
                color=color,
                fill=True,
                fillOpacity=0.2
            ).add_to(self.map)
        
        logger.info(f"Plotted {len(hotspots[cluster_col].unique())} hotspot clusters")
        return self.map
    
    def add_risk_zones(self, df: pd.DataFrame,
                      risk_class_col: str = "risk_class",
                      latitude_col: str = "latitude",
                      longitude_col: str = "longitude") -> folium.Map:
        """
        Add color-coded risk zone markers
        
        Args:
            df: DataFrame with risk classifications
            risk_class_col: Name of risk class column
            latitude_col: Name of latitude column
            longitude_col: Name of longitude column
        
        Returns:
            Folium map with risk zone markers
        """
        if self.map is None:
            self.create_base_map()
        
        # Risk class colors
        risk_colors = {
            0: "green",   # Low
            1: "orange",  # Medium
            2: "red"      # High
        }
        
        risk_labels = {
            0: "Low Risk",
            1: "Medium Risk",
            2: "High Risk"
        }
        
        # Add markers for each risk zone
        for risk_class in [0, 1, 2]:
            risk_data = df[df[risk_class_col] == risk_class].copy()
            
            if len(risk_data) == 0:
                continue
            
            # Sample if too many points
            if len(risk_data) > 1000:
                risk_data = risk_data.sample(n=1000, random_state=42)
            
            color = risk_colors[risk_class]
            label = risk_labels[risk_class]
            
            # Create feature group
            fg = folium.FeatureGroup(name=label)
            
            for _, row in risk_data.iterrows():
                popup_text = f"""
                <b>{label}</b><br>
                Risk Score: {row.get('risk_score', 0):.3f}<br>
                Cases: {row.get('cases', 0):,.0f}
                """
                
                folium.CircleMarker(
                    location=[row[latitude_col], row[longitude_col]],
                    radius=5,
                    popup=folium.Popup(popup_text, max_width=200),
                    color=color,
                    fill=True,
                    fillOpacity=0.6
                ).add_to(fg)
            
            fg.add_to(self.map)
        
        # Add layer control
        folium.LayerControl().add_to(self.map)
        
        logger.info("Added risk zone markers")
        return self.map
    
    def create_interactive_map(self, df: pd.DataFrame,
                              show_heatmap: bool = True,
                              show_hotspots: bool = True,
                              show_risk_zones: bool = True) -> folium.Map:
        """
        Create comprehensive interactive map with all features
        
        Args:
            df: Input DataFrame
            show_heatmap: Whether to show risk heatmap
            show_hotspots: Whether to show hotspot clusters
            show_risk_zones: Whether to show risk zone markers
        
        Returns:
            Complete Folium map
        """
        # Create base map
        self.create_base_map()
        
        # Add heatmap
        if show_heatmap and "risk_score" in df.columns:
            self.create_risk_heatmap(df)
        
        # Add hotspots
        if show_hotspots and "cluster_label" in df.columns:
            self.plot_hotspots(df)
        
        # Add risk zones
        if show_risk_zones and "risk_class" in df.columns:
            self.add_risk_zones(df)
        
        logger.info("Created interactive map with all features")
        return self.map
    
    def _calculate_cluster_radius(self, cluster_data: pd.DataFrame) -> float:
        """
        Calculate approximate radius of cluster in kilometers
        
        Args:
            cluster_data: DataFrame with cluster points
        
        Returns:
            Radius in kilometers
        """
        from utils.helpers import calculate_haversine_distance
        
        if len(cluster_data) < 2:
            return 10.0  # Default radius
        
        center_lat = cluster_data["latitude"].mean()
        center_lon = cluster_data["longitude"].mean()
        
        distances = []
        for _, row in cluster_data.iterrows():
            dist = calculate_haversine_distance(
                center_lat, center_lon,
                row["latitude"], row["longitude"]
            )
            distances.append(dist)
        
        return max(distances) if distances else 10.0
    
    def add_forecast_markers(self, forecast_df: pd.DataFrame) -> folium.Map:
        """
        Add forecast markers to map
        
        Args:
            forecast_df: DataFrame with forecast data and coordinates
        
        Returns:
            Folium map with forecast markers
        """
        if self.map is None:
            self.create_base_map()
        
        if "latitude" not in forecast_df.columns or "longitude" not in forecast_df.columns:
            logger.warning("Forecast data missing coordinates")
            return self.map
        
        for _, row in forecast_df.iterrows():
            popup_text = f"""
            <b>Forecast</b><br>
            Date: {row.get('date', 'N/A')}<br>
            Cases: {row.get('forecasted_cases', 0):,.0f}
            """
            
            folium.Marker(
                location=[row["latitude"], row["longitude"]],
                popup=folium.Popup(popup_text, max_width=200),
                icon=folium.Icon(color="blue", icon="cloud", prefix="fa")
            ).add_to(self.map)
        
        logger.info("Added forecast markers")
        return self.map

