#!/usr/bin/env python3
"""
Test script for the breast cancer diagnosis application.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from model import BreastCancerModel
from utils import create_sample_data, validate_inputs


def test_model_loading():
    """Test if the model loads successfully."""
    print("Testing model loading...")
    model = BreastCancerModel()
    success = model.load_model()
    
    if success:
        print("✅ Model loaded successfully")
        return True
    else:
        print("❌ Failed to load model")
        return False


def test_prediction():
    """Test model prediction with sample data."""
    print("\nTesting model prediction...")
    model = BreastCancerModel()
    
    if not model.load_model():
        print("❌ Cannot test prediction - model not loaded")
        return False
    
    # Test with sample data
    sample_data = create_sample_data()
    
    for case_name, features in sample_data.items():
        try:
            features_array = model.prepare_features(features)
            prediction, probabilities = model.predict(features_array)
            
            print(f"✅ {case_name}: Prediction = {'Malignant' if prediction == 1 else 'Benign'}")
            print(f"   Confidence: {max(probabilities)*100:.1f}%")
            
        except Exception as e:
            print(f"❌ Error testing {case_name}: {e}")
            return False
    
    return True


def test_input_validation():
    """Test input validation."""
    print("\nTesting input validation...")
    
    # Test valid inputs
    sample_data = create_sample_data()
    valid_inputs = list(sample_data.values())[0]
    
    is_valid, errors = validate_inputs(valid_inputs)
    if is_valid:
        print("✅ Valid inputs accepted")
    else:
        print(f"❌ Valid inputs rejected: {errors}")
        return False
    
    # Test invalid inputs
    invalid_inputs = valid_inputs.copy()
    invalid_inputs['radius_mean'] = -10  # Negative value
    
    is_valid, errors = validate_inputs(invalid_inputs)
    if not is_valid and len(errors) > 0:
        print("✅ Invalid inputs correctly rejected")
    else:
        print("❌ Invalid inputs not caught")
        return False
    
    return True


def test_feature_preparation():
    """Test feature preparation."""
    print("\nTesting feature preparation...")
    model = BreastCancerModel()
    
    sample_data = create_sample_data()
    features = list(sample_data.values())[0]
    
    try:
        features_array = model.prepare_features(features)
        
        if features_array.shape == (1, 30):
            print("✅ Features prepared correctly")
            return True
        else:
            print(f"❌ Wrong feature shape: {features_array.shape}")
            return False
            
    except Exception as e:
        print(f"❌ Error preparing features: {e}")
        return False


def run_all_tests():
    """Run all tests."""
    print("🧪 Running Breast Cancer Diagnosis Tests\n")
    
    tests = [
        test_model_loading,
        test_prediction,
        test_input_validation,
        test_feature_preparation
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        try:
            if test():
                passed += 1
        except Exception as e:
            print(f"❌ Test failed with exception: {e}")
    
    print(f"\n📊 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed!")
        return True
    else:
        print("⚠️ Some tests failed")
        return False


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
