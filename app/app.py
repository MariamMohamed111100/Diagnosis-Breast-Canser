import streamlit as st
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Breast Cancer Diagnosis",
    page_icon="🎗️",
    layout="wide"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        color: #FF4B4B;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        padding: 2rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .benign {
        background-color: #D4EDDA;
        border: 2px solid #28A745;
    }
    .malignant {
        background-color: #F8D7DA;
        border: 2px solid #DC3545;
    }
    </style>
""", unsafe_allow_html=True)

# Load model and scaler
@st.cache_data
def load_model():
    try:
        model = joblib.load(r'..\models\logistic_regression_smote.pkl')
        return model
    except:
        st.error("Model not found! Please ensure the model file is in the models directory.")
        return None

# Feature names (from your dataset)
FEATURE_NAMES = [
    'radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean', 'smoothness_mean',
    'compactness_mean', 'concavity_mean', 'concave_points_mean', 'symmetry_mean',
    'fractal_dimension_mean', 'radius_se', 'texture_se', 'perimeter_se', 'area_se',
    'smoothness_se', 'compactness_se', 'concavity_se', 'concave_points_se',
    'symmetry_se', 'fractal_dimension_se', 'radius_worst', 'texture_worst',
    'perimeter_worst', 'area_worst', 'smoothness_worst', 'compactness_worst',
    'concavity_worst', 'concave_points_worst', 'symmetry_worst', 'fractal_dimension_worst'
]

# Initialize scaler (using training data statistics)
scaler = StandardScaler()

# Main app
def main():
    st.markdown('<h1 class="main-header">🎗️ Breast Cancer Diagnosis</h1>', unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox("Choose a page", ["Diagnosis", "About", "Test Cases"])
    
    if page == "Diagnosis":
        diagnosis_page()
    elif page == "About":
        about_page()
    elif page == "Test Cases":
        test_cases_page()

def diagnosis_page():
    st.header("🔬 Breast Cancer Diagnosis")
    st.write("Enter the measurements below to get a diagnosis prediction.")
    
    # Create two columns for input
    col1, col2 = st.columns(2)
    
    inputs = {}
    
    with col1:
        st.subheader("Mean Values")
        inputs['radius_mean'] = st.number_input("Radius Mean", min_value=0.0, max_value=50.0, value=14.0)
        inputs['texture_mean'] = st.number_input("Texture Mean", min_value=0.0, max_value=50.0, value=19.0)
        inputs['perimeter_mean'] = st.number_input("Perimeter Mean", min_value=0.0, max_value=200.0, value=92.0)
        inputs['area_mean'] = st.number_input("Area Mean", min_value=0.0, max_value=3000.0, value=650.0)
        inputs['smoothness_mean'] = st.number_input("Smoothness Mean", min_value=0.0, max_value=1.0, value=0.1)
        inputs['compactness_mean'] = st.number_input("Compactness Mean", min_value=0.0, max_value=1.0, value=0.1)
        inputs['concavity_mean'] = st.number_input("Concavity Mean", min_value=0.0, max_value=1.0, value=0.1)
        inputs['concave_points_mean'] = st.number_input("Concave Points Mean", min_value=0.0, max_value=1.0, value=0.05)
        inputs['symmetry_mean'] = st.number_input("Symmetry Mean", min_value=0.0, max_value=1.0, value=0.18)
        inputs['fractal_dimension_mean'] = st.number_input("Fractal Dimension Mean", min_value=0.0, max_value=1.0, value=0.06)
    
    with col2:
        st.subheader("Standard Error Values")
        inputs['radius_se'] = st.number_input("Radius SE", min_value=0.0, max_value=5.0, value=0.3)
        inputs['texture_se'] = st.number_input("Texture SE", min_value=0.0, max_value=5.0, value=1.2)
        inputs['perimeter_se'] = st.number_input("Perimeter SE", min_value=0.0, max_value=10.0, value=2.0)
        inputs['area_se'] = st.number_input("Area SE", min_value=0.0, max_value=1000.0, value=20.0)
        inputs['smoothness_se'] = st.number_input("Smoothness SE", min_value=0.0, max_value=1.0, value=0.007)
        inputs['compactness_se'] = st.number_input("Compactness SE", min_value=0.0, max_value=1.0, value=0.04)
        inputs['concavity_se'] = st.number_input("Concavity SE", min_value=0.0, max_value=1.0, value=0.04)
        inputs['concave_points_se'] = st.number_input("Concave Points SE", min_value=0.0, max_value=1.0, value=0.01)
        inputs['symmetry_se'] = st.number_input("Symmetry SE", min_value=0.0, max_value=1.0, value=0.02)
        inputs['fractal_dimension_se'] = st.number_input("Fractal Dimension SE", min_value=0.0, max_value=1.0, value=0.003)
        
        st.subheader("Worst Values")
        inputs['radius_worst'] = st.number_input("Radius Worst", min_value=0.0, max_value=50.0, value=16.0)
        inputs['texture_worst'] = st.number_input("Texture Worst", min_value=0.0, max_value=50.0, value=25.0)
        inputs['perimeter_worst'] = st.number_input("Perimeter Worst", min_value=0.0, max_value=300.0, value=110.0)
        inputs['area_worst'] = st.number_input("Area Worst", min_value=0.0, max_value=5000.0, value=900.0)
        inputs['smoothness_worst'] = st.number_input("Smoothness Worst", min_value=0.0, max_value=1.0, value=0.13)
        inputs['compactness_worst'] = st.number_input("Compactness Worst", min_value=0.0, max_value=1.0, value=0.25)
        inputs['concavity_worst'] = st.number_input("Concavity Worst", min_value=0.0, max_value=1.0, value=0.27)
        inputs['concave_points_worst'] = st.number_input("Concave Points Worst", min_value=0.0, max_value=1.0, value=0.11)
        inputs['symmetry_worst'] = st.number_input("Symmetry Worst", min_value=0.0, max_value=1.0, value=0.29)
        inputs['fractal_dimension_worst'] = st.number_input("Fractal Dimension Worst", min_value=0.0, max_value=1.0, value=0.08)
    
    # Predict button
    if st.button("🔍 Predict Diagnosis", type="primary"):
        model = load_model()
        if model:
            # Prepare input features
            features = np.array([list(inputs.values())])
            
            # Make prediction
            prediction = model.predict(features)[0]
            probability = model.predict_proba(features)[0]
            
            # Display results
            st.subheader("📊 Prediction Results")
            
            if prediction == 0:
                st.markdown('<div class="prediction-box benign"><h3>✅ Diagnosis: Benign</h3><p>The tumor appears to be non-cancerous.</p></div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="prediction-box malignant"><h3>⚠️ Diagnosis: Malignant</h3><p>The tumor appears to be cancerous. Please consult with a specialist immediately.</p></div>', unsafe_allow_html=True)
            
            # Confidence scores
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Benign Confidence", f"{probability[0]*100:.1f}%")
            with col2:
                st.metric("Malignant Confidence", f"{probability[1]*100:.1f}%")

def about_page():
    st.header("📚 About This Application")
    
    st.write("""
    ### Breast Cancer Diagnosis System
    
    This application uses machine learning to predict whether a breast tumor is benign (non-cancerous) or malignant (cancerous) based on various measurements of the tumor cells.
    
    #### Features Used:
    - **Mean values**: Average measurements across all cells
    - **Standard error values**: Standard error of measurements
    - **Worst values**: Largest (worst) measurements
    
    #### Model Information:
    - **Algorithm**: Logistic Regression with SMOTE
    - **Accuracy**: High precision and recall for both classes
    - **Training Data**: Breast Cancer Wisconsin dataset
    
    #### How to Use:
    1. Navigate to the "Diagnosis" page
    2. Enter the measurements for the tumor
    3. Click "Predict Diagnosis" to get results
    4. Review the prediction and confidence scores
    
    #### Important Note:
    This tool is for educational purposes and should not replace professional medical advice. Always consult with healthcare professionals for proper diagnosis and treatment.
    """)

def test_cases_page():
    st.header("🧪 Test Cases")
    
    st.write("Use these predefined test cases to validate the model predictions.")
    
    test_cases = {
        "Benign Case 1": {
            'radius_mean': 12.45, 'texture_mean': 17.6, 'perimeter_mean': 81.25, 'area_mean': 473.8,
            'smoothness_mean': 0.0847, 'compactness_mean': 0.0838, 'concavity_mean': 0.0423,
            'concave_points_mean': 0.0344, 'symmetry_mean': 0.161, 'fractal_dimension_mean': 0.0593,
            'radius_se': 0.1851, 'texture_se': 0.9824, 'perimeter_se': 1.198, 'area_se': 8.956,
            'smoothness_se': 0.0059, 'compactness_se': 0.0117, 'concavity_se': 0.0117,
            'concave_points_se': 0.0059, 'symmetry_se': 0.0153, 'fractal_dimension_se': 0.0022,
            'radius_worst': 13.54, 'texture_worst': 24.49, 'perimeter_worst': 92.79, 'area_worst': 629.6,
            'smoothness_worst': 0.1075, 'compactness_worst': 0.1553, 'concavity_worst': 0.1696,
            'concave_points_worst': 0.0826, 'symmetry_worst': 0.2566, 'fractal_dimension_worst': 0.0772
        },
        "Malignant Case 1": {
            'radius_mean': 20.57, 'texture_mean': 17.77, 'perimeter_mean': 132.9, 'area_mean': 1326,
            'smoothness_mean': 0.08474, 'compactness_mean': 0.07864, 'concavity_mean': 0.0869,
            'concave_points_mean': 0.07017, 'symmetry_mean': 0.1812, 'fractal_dimension_mean': 0.05667,
            'radius_se': 0.5433, 'texture_se': 0.7339, 'perimeter_se': 3.398, 'area_se': 74.08,
            'smoothness_se': 0.005225, 'compactness_se': 0.01308, 'concavity_se': 0.0186,
            'concave_points_se': 0.0134, 'symmetry_se': 0.01389, 'fractal_dimension_se': 0.003532,
            'radius_worst': 24.99, 'texture_worst': 23.41, 'perimeter_worst': 158.8, 'area_worst': 1956,
            'smoothness_worst': 0.1238, 'compactness_worst': 0.1866, 'concavity_worst': 0.2416,
            'concave_points_worst': 0.186, 'symmetry_worst': 0.275, 'fractal_dimension_worst': 0.08902
        },
        "Edge Case - Borderline": {
            'radius_mean': 15.0, 'texture_mean': 20.0, 'perimeter_mean': 100.0, 'area_mean': 800.0,
            'smoothness_mean': 0.1, 'compactness_mean': 0.12, 'concavity_mean': 0.1,
            'concave_points_mean': 0.06, 'symmetry_mean': 0.2, 'fractal_dimension_mean': 0.07,
            'radius_se': 0.3, 'texture_se': 1.5, 'perimeter_se': 3.0, 'area_se': 40.0,
            'smoothness_se': 0.006, 'compactness_se': 0.02, 'concavity_se': 0.02,
            'concave_points_se': 0.008, 'symmetry_se': 0.02, 'fractal_dimension_se': 0.003,
            'radius_worst': 18.0, 'texture_worst': 26.0, 'perimeter_worst': 120.0, 'area_worst': 1200.0,
            'smoothness_worst': 0.15, 'compactness_worst': 0.2, 'concavity_worst': 0.2,
            'concave_points_worst': 0.1, 'symmetry_worst': 0.28, 'fractal_dimension_worst': 0.08
        }
    }
    
    selected_test = st.selectbox("Select a test case", list(test_cases.keys()))
    
    if st.button("Run Test Case"):
        model = load_model()
        if model:
            features = np.array([list(test_cases[selected_test].values())])
            prediction = model.predict(features)[0]
            probability = model.predict_proba(features)[0]
            
            st.subheader(f"Results for {selected_test}")
            st.write(f"**Prediction:** {'Malignant' if prediction == 1 else 'Benign'}")
            st.write(f"**Confidence:** {max(probability)*100:.1f}%")
            
            # Display all features
            st.write("**Features used:**")
            feature_df = pd.DataFrame([test_cases[selected_test]])
            st.dataframe(feature_df)

if __name__ == "__main__":
    main()
