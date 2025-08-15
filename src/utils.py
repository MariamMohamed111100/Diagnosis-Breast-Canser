"""
Utility functions for the breast cancer diagnosis application.
"""

import numpy as np
from typing import Dict, Any, Tuple


def create_sample_data() -> Dict[str, Dict[str, float]]:
    """
    Create sample data for testing the model.
    
    Returns:
        Dictionary with sample cases for testing
    """
    return {
        "benign_case": {
            'radius_mean': 12.0,
            'texture_mean': 15.0,
            'perimeter_mean': 80.0,
            'area_mean': 450.0,
            'smoothness_mean': 0.08,
            'compactness_mean': 0.05,
            'concavity_mean': 0.03,
            'concave_points_mean': 0.02,
            'symmetry_mean': 0.18,
            'fractal_dimension_mean': 0.06,
            'radius_se': 0.3,
            'texture_se': 1.0,
            'perimeter_se': 2.0,
            'area_se': 20.0,
            'smoothness_se': 0.003,
            'compactness_se': 0.01,
            'concavity_se': 0.01,
            'concave_points_se': 0.005,
            'symmetry_se': 0.02,
            'fractal_dimension_se': 0.003,
            'radius_worst': 15.0,
            'texture_worst': 20.0,
            'perimeter_worst': 100.0,
            'area_worst': 600.0,
            'smoothness_worst': 0.12,
            'compactness_worst': 0.15,
            'concavity_worst': 0.12,
            'concave_points_worst': 0.05,
            'symmetry_worst': 0.25,
            'fractal_dimension_worst': 0.07
        },
        "malignant_case": {
            'radius_mean': 18.0,
            'texture_mean': 25.0,
            'perimeter_mean': 120.0,
            'area_mean': 1200.0,
            'smoothness_mean': 0.12,
            'compactness_mean': 0.25,
            'concavity_mean': 0.30,
            'concave_points_mean': 0.15,
            'symmetry_mean': 0.28,
            'fractal_dimension_mean': 0.08,
            'radius_se': 0.8,
            'texture_se': 2.5,
            'perimeter_se': 5.0,
            'area_se': 80.0,
            'smoothness_se': 0.008,
            'compactness_se': 0.03,
            'concavity_se': 0.04,
            'concave_points_se': 0.015,
            'symmetry_se': 0.05,
            'fractal_dimension_se': 0.01,
            'radius_worst': 25.0,
            'texture_worst': 35.0,
            'perimeter_worst': 180.0,
            'area_worst': 2500.0,
            'smoothness_worst': 0.18,
            'compactness_worst': 0.35,
            'concavity_worst': 0.45,
            'concave_points_worst': 0.18,
            'symmetry_worst': 0.35,
            'fractal_dimension_worst': 0.12
        }
    }


def validate_inputs(inputs: Dict[str, Any]) -> Tuple[bool, list]:
    """
    Validate input features for the model.
    
    Args:
        inputs: Dictionary of input features
        
    Returns:
        Tuple of (is_valid, error_messages)
    """
    errors = []
    
    # Check for missing features
    required_features = [
        'radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean', 'smoothness_mean',
        'compactness_mean', 'concavity_mean', 'concave_points_mean', 'symmetry_mean',
        'fractal_dimension_mean', 'radius_se', 'texture_se', 'perimeter_se', 'area_se',
        'smoothness_se', 'compactness_se', 'concavity_se', 'concave_points_se',
        'symmetry_se', 'fractal_dimension_se', 'radius_worst', 'texture_worst',
        'perimeter_worst', 'area_worst', 'smoothness_worst', 'compactness_worst',
        'concavity_worst', 'concave_points_worst', 'symmetry_worst', 'fractal_dimension_worst'
    ]
    
    missing_features = set(required_features) - set(inputs.keys())
    if missing_features:
        errors.append(f"Missing features: {missing_features}")
    
    # Check for negative values in features that shouldn't be negative
    for feature, value in inputs.items():
        if isinstance(value, (int, float)) and value < 0:
            errors.append(f"Negative value for {feature}: {value}")
    
    # Check data types
    for feature, value in inputs.items():
        if not isinstance(value, (int, float)):
            errors.append(f"Invalid type for {feature}: expected numeric, got {type(value)}")
    
    return len(errors) == 0, errors


def normalize_features(features: Dict[str, float]) -> Dict[str, float]:
    """
    Normalize features to appropriate ranges.
    
    Args:
        features: Dictionary of raw features
        
    Returns:
        Dictionary of normalized features
    """
    # Simple min-max normalization based on typical ranges
    ranges = {
        'radius_mean': (6.0, 30.0),
        'texture_mean': (9.0, 40.0),
        'perimeter_mean': (40.0, 190.0),
        'area_mean': (140.0, 2500.0),
        'smoothness_mean': (0.05, 0.2),
        'compactness_mean': (0.01, 0.35),
        'concavity_mean': (0.0, 0.45),
        'concave_points_mean': (0.0, 0.2),
        'symmetry_mean': (0.1, 0.35),
        'fractal_dimension_mean': (0.04, 0.1),
        'radius_se': (0.1, 2.5),
        'texture_se': (0.3, 4.5),
        'perimeter_se': (0.4, 20.0),
        'area_se': (6.0, 500.0),
        'smoothness_se': (0.001, 0.03),
        'compactness_se': (0.002, 0.14),
        'concavity_se': (0.0, 0.04),
        'concave_points_se': (0.0, 0.02),
        'symmetry_se': (0.006, 0.08),
        'fractal_dimension_se': (0.0, 0.03),
        'radius_worst': (7.0, 40.0),
        'texture_worst': (12.0, 50.0),
        'perimeter_worst': (50.0, 250.0),
        'area_worst': (180.0, 4200.0),
        'smoothness_worst': (0.07, 0.3),
        'compactness_worst': (0.02, 1.4),
        'concavity_worst': (0.0, 1.4),
        'concave_points_worst': (0.0, 0.5),
        'symmetry_worst': (0.15, 0.7),
        'fractal_dimension_worst': (0.05, 0.2)
    }
    
    normalized = {}
    for feature, value in features.items():
        if feature in ranges:
            min_val, max_val = ranges[feature]
            normalized[feature] = (value - min_val) / (max_val - min_val)
        else:
            normalized[feature] = value
    
    return normalized


def get_feature_importance() -> Dict[str, float]:
    """
    Get feature importance scores.
    
    Returns:
        Dictionary of feature importance scores
    """
    # Based on typical breast cancer diagnosis feature importance
    return {
        'concave_points_worst': 0.15,
        'perimeter_worst': 0.12,
        'radius_worst': 0.11,
        'area_worst': 0.10,
        'concavity_worst': 0.09,
        'perimeter_mean': 0.08,
        'area_mean': 0.07,
        'radius_mean': 0.06,
        'concavity_mean': 0.05,
        'concave_points_mean': 0.05,
        'compactness_worst': 0.04,
        'compactness_mean': 0.03,
        'texture_worst': 0.03,
        'texture_mean': 0.02,
        'symmetry_worst': 0.02,
        'fractal_dimension_worst': 0.02,
        'smoothness_worst': 0.01,
        'smoothness_mean': 0.01
    }
