"""justiceaudit — hotspot forecasting and risk-tool auditing for criminal justice."""
from .hotspots import grid_counts, kde_surface, pai, pei, evaluate_hotspot_methods
from .feedback import simulate_feedback_loop
from .fairness import group_metrics, calibration_by_group
from .synthetic import make_crime_events, make_risk_scores

__all__ = ["grid_counts", "kde_surface", "pai", "pei", "evaluate_hotspot_methods",
           "simulate_feedback_loop", "group_metrics", "calibration_by_group",
           "make_crime_events", "make_risk_scores"]
__version__ = "0.1.0"
