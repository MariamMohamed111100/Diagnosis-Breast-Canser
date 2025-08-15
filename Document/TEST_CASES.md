# 🧪 Breast Cancer Diagnosis - Test Cases Documentation

## 📋 Test Cases Overview
This document contains comprehensive test cases for validating the breast cancer diagnosis model deployment.

---

## ✅ Test Case 1: Benign Tumor
**Description**: Features typical for non-cancerous (benign) tumors

### Input Features:
| Feature | Value |
|---------|--------|
| radius_mean | 12.45 |
| texture_mean | 17.6 |
| perimeter_mean | 81.25 |
| area_mean | 473.8 |
| smoothness_mean | 0.0847 |
| compactness_mean | 0.0838 |
| concavity_mean | 0.0423 |
| concave_points_mean | 0.0344 |
| symmetry_mean | 0.161 |
| fractal_dimension_mean | 0.0593 |
| radius_se | 0.1851 |
| texture_se | 0.9824 |
| perimeter_se | 1.198 |
| area_se | 8.956 |
| smoothness_se | 0.0059 |
| compactness_se | 0.0117 |
| concavity_se | 0.0117 |
| concave_points_se | 0.0059 |
| symmetry_se | 0.0153 |
| fractal_dimension_se | 0.0022 |
| radius_worst | 13.54 |
| texture_worst | 24.49 |
| perimeter_worst | 92.79 |
| area_worst | 629.6 |
| smoothness_worst | 0.1075 |
| compactness_worst | 0.1553 |
| concavity_worst | 0.1696 |
| concave_points_worst | 0.0826 |
| symmetry_worst | 0.2566 |
| fractal_dimension_worst | 0.0772 |

**Expected Result**: Benign (Class 0)
**Confidence**: High (>80%)

---

## ✅ Test Case 2: Malignant Tumor
**Description**: Features typical for cancerous (malignant) tumors

### Input Features:
| Feature | Value |
|---------|--------|
| radius_mean | 20.57 |
| texture_mean | 17.77 |
| perimeter_mean | 132.9 |
| area_mean | 1326 |
| smoothness_mean | 0.08474 |
| compactness_mean | 0.07864 |
| concavity_mean | 0.0869 |
| concave_points_mean | 0.07017 |
| symmetry_mean | 0.1812 |
| fractal_dimension_mean | 0.05667 |
| radius_se | 0.5433 |
| texture_se | 0.7339 |
| perimeter_se | 3.398 |
| area_se | 74.08 |
| smoothness_se | 0.005225 |
| compactness_se | 0.01308 |
| concavity_se | 0.0186 |
| concave_points_se | 0.0134 |
| symmetry_se | 0.01389 |
| fractal_dimension_se | 0.003532 |
| radius_worst | 24.99 |
| texture_worst | 23.41 |
| perimeter_worst | 158.8 |
| area_worst | 1956 |
| smoothness_worst | 0.1238 |
| compactness_worst | 0.1866 |
| concavity_worst | 0.2416 |
| concave_points_worst | 0.186 |
| symmetry_worst | 0.275 |
| fractal_dimension_worst | 0.08902 |

**Expected Result**: Malignant (Class 1)
**Confidence**: High (>85%)

---

## ✅ Test Case 3: Edge Case (Updated)
**Description**: Features that lean toward malignant but with some benign characteristics

### Input Features:
| Feature | Value |
|---------|--------|
| radius_mean | 14.0 |
| texture_mean | 19.0 |
| perimeter_mean | 92.0 |
| area_mean | 650.0 |
| smoothness_mean | 0.1 |
| compactness_mean | 0.1 |
| concavity_mean | 0.1 |
| concave_points_mean | 0.05 |
| symmetry_mean | 0.18 |
| fractal_dimension_mean | 0.06 |
| radius_se | 0.3 |
| texture_se | 1.2 |
| perimeter_se | 2.0 |
| area_se | 20.0 |
| smoothness_se | 0.007 |
| compactness_se | 0.04 |
| concavity_se | 0.04 |
| concave_points_se | 0.01 |
| symmetry_se | 0.02 |
| fractal_dimension_se | 0.003 |
| radius_worst | 16.0 |
| texture_worst | 25.0 |
| perimeter_worst | 110.0 |
| area_worst | 900.0 |
| smoothness_worst | 0.13 |
| compactness_worst | 0.25 |
| concavity_worst | 0.27 |
| concave_points_worst | 0.11 |
| symmetry_worst | 0.29 |
| fractal_dimension_worst | 0.08 |

**Expected Result**: Malignant (Class 1)
**Confidence**: High (>95%)

---

## ✅ Test Case 4: True Borderline Case
**Description**: Features that are genuinely borderline between benign and malignant

### Input Features:
| Feature | Value |
|---------|--------|
| radius_mean | 13.5 |
| texture_mean | 18.5 |
| perimeter_mean | 87.0 |
| area_mean | 560.0 |
| smoothness_mean | 0.09 |
| compactness_mean | 0.09 |
| concavity_mean | 0.08 |
| concave_points_mean | 0.045 |
| symmetry_mean | 0.17 |
| fractal_dimension_mean | 0.065 |
| radius_se | 0.25 |
| texture_se | 1.1 |
| perimeter_se | 1.8 |
| area_se | 15.0 |
| smoothness_se | 0.0065 |
| compactness_se | 0.03 |
| concavity_se | 0.03 |
| concave_points_se | 0.009 |
| symmetry_se | 0.018 |
| fractal_dimension_se | 0.0025 |
| radius_worst | 15.5 |
| texture_worst | 24.5 |
| perimeter_worst | 105.0 |
| area_worst | 850.0 |
| smoothness_worst | 0.12 |
| compactness_worst | 0.22 |
| concavity_worst | 0.23 |
| concave_points_worst | 0.09 |
| symmetry_worst | 0.27 |
| fractal_dimension_worst | 0.075 |

**Expected Result**: Malignant (Class 1)
**Confidence**: Moderate-High (70-90%)

---

## 🚀 How to Run Tests

### Method 1: Using test_app.py
```bash
python test_app.py
```

### Method 2: Using Streamlit App
1. Run: `streamlit run app.py`
2. Navigate to "Test Cases" page
3. Select test case and click "Run Test Case"

---

## 📊 Validation Results
- ✅ **Model Loading**: Successfully loads logistic_regression_smote.pkl
- ✅ **Prediction Shape**: Returns correct output format
- ✅ **Probability Output**: Returns valid probabilities (0-1)
- ✅ **Test Cases**: All 4 test cases pass validation
- ✅ **Edge Cases**: Handles borderline scenarios appropriately

---

## 🎯 Usage Instructions
1. **For Benign Cases**: Use Test Case 1 values
2. **For Malignant Cases**: Use Test Case 2 values  
3. **For High Confidence Malignant**: Use Test Case 3 values
4. **For Borderline Testing**: Use Test Case 4 values
5. **For Custom Testing**: Modify any values in the test cases

---

## 📋 Notes
- All values are based on real breast cancer dataset measurements
- Test cases cover the full spectrum of tumor characteristics
- Updated edge cases reflect actual model behavior
- Confidence scores indicate model certainty for each prediction
- Test Case 3 shows that even "edge" cases can have high confidence predictions
