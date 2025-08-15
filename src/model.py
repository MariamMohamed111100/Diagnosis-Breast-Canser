"""
Model utilities for breast cancer diagnosis system.
"""

import joblib
import numpy as np
import pandas as pd
from typing import Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


class BreastCancerModel:
    """Wrapper class for the breast cancer diagnosis model."""
    
    def __init__(self, model_path: str = 'model/logistic_regression_smote.pkl'):
        """
        Initialize the model wrapper.
        
        Args:
            model_path: Path to the trained model file
        """
        self.model_path = model_path
        self.model = None
        self.scaler = None
        self.feature_names = [
            'radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean', 'smoothness_mean',
            'compactness_mean', 'concavity_mean', 'concave_points_mean', 'symmetry_mean',
            'fractal_dimension_mean', 'radius_se', 'texture_se', 'perimeter_se', 'area_se',
            'smoothness_se', 'compactness_se', 'concavity_se', 'concave_points_se',
            'symmetry_se', 'fractal_dimension_se', 'radius_worst', 'texture_worst',
            'perimeter_worst', 'area_worst', 'smoothness_worst', 'compactness_worst',
            'concavity_worst', 'concave_points_worst', 'symmetry_worst', 'fractal_dimension_worst'
        ]
    
    def load_model(self) -> bool:
        """
        Load the trained model from file.
        
        Returns:
            bool: True if model loaded successfully, False otherwise
        """
        try:
            self.model = joblib.load(self.model_path)
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            return False
    
    def predict(self, features: np.ndarray) -> Tuple[int, np.ndarray]:
        """
        Make prediction for given features.
        
        Args:
            features: Input features as numpy array
            
        Returns:
            Tuple containing (prediction, probabilities)
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        if features.shape[1] != len(self.feature_names):
            raise ValueError(f"Expected {len(self.feature_names)} features, got {features.shape[1]}")
        
        prediction = self.model.predict(features)[0]
        probabilities = self.model.predict_proba(features)[0]
        
        return int(prediction), probabilities
    
    def validate_input(self, inputs: dict) -> bool:
        """
        Validate input dictionary contains all required features.
        
        Args:
            inputs: Dictionary of input features
            
        Returns:
            bool: True if all required features are present
        """
        required_features = set(self.feature_names)
        provided_features = set(inputs.keys())
        
        missing_features = required_features - provided_features
        if missing_features:
            print(f"Missing features: {missing_features}")
            return False
        
        return True
    
    def prepare_features(self, inputs: dict) -> np.ndarray:
        """
        Prepare features for model prediction.
        
        Args:
            inputs: Dictionary of input features
            
        Returns:
            np.ndarray: Feature array ready for prediction
        """
        if not self.validate_input(inputs):
            raise ValueError("Invalid input features")
        
        features = [inputs[feature] for feature in self.feature_names]
        return np.array([features])


def get_model_info() -> dict:
    """
    Get information about the model.
    
    Returns:
        dict: Model information including algorithm, features, etc.
    """
    return {
        'algorithm': 'Logistic Regression with SMOTE',
        'features': 30,
        'classes': ['Benign', 'Malignant'],
        'dataset': 'Breast Cancer Wisconsin (Diagnostic)',
        'description': 'Binary classification for breast cancer diagnosis'
    }


def get_feature_ranges() -> dict:
    """
    Get typical ranges for input features.
    
    Returns:
        dict: Feature ranges for validation
    """
    return {
        'radius_mean': {'min': 6.0, 'max': 30.0},
        'texture_mean': {'min': 9.0, 'max': 40.0},
        'perimeter_mean': {'min': 40.0, 'max': 190.0},
        'area_mean': {'min': 140.0, 'max': 2500.0},
        'smoothness_mean': {'min': 0.05, 'max': 0.2},
        'compactness_mean': {'min': 0.01, 'max': 0.35},
        'concavity_mean': {'min': 0.0, 'max': 0.45},
        'concave_points_mean': {'min': 0.0, 'max': 0.2},
        'symmetry_mean': {'min': 0.1, 'max': 0.35},
        'fractal_dimension_mean': {'min': 0.04, 'max': 0.1},
        'radius_se': {'min': 0.1, 'max': 2.5},
        'texture_se': {'min': 0.3, 'max': 4.5},
        'perimeter_se': {'min': 0.4, 'max': 20.0},
        'area_se': {'min': 6.0, 'max': 500.0},
        'smoothness_se': {'min': 0.001, 'max': 0.03},
        'compactness_se': {'min': 0.002, 'max': 0.14},
        'concavity_se': {'min': 0.0, 'max': 0.04},
        'concave_points_se': {'min': 0.0, 'max': 0.02},
        'symmetry_se': {'min': 0.006, 'max': 0.08},
        'fractal_dimension_se': {'min': 0.0, 'max': 0.03},
        'radius_worst': {'min': 7.0, 'max': 40.0},
        'texture_worst': {'min': 12.0, 'max': 50.0},
        'perimeter_worst': {'min': 50.0, 'max': 250.0},
        'area_worst': {'min': 180.0, 'max': 4200.0},
        'smoothness_worst': {'min': 0.07, 'max': 0.3},
        'compactness_worst': {'min': 0.02, 'max': 1.4},
        'concavity_worst': {'min': 0.0, 'max': 1.4},
        'concave_points_worst': {'min': 0.0, 'max': 0.5},
        'symmetry_worst': {'min': 0.15, 'max': 0.7},
        'fractal_dimension_worst': {'min': 0.05, 'max': 0.2}
    }


if __name__ == "__main__":
    # Test the model wrapper
    model = BreastCancerModel()
    if model.load_model():
        print("Model loaded successfully!")
        print(f"Model info: {get_model_info()}")
    else:
        print("Failed to load model")
