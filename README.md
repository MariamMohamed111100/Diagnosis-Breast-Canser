# 🎗️ Breast Cancer Diagnosis System

An AI-powered web application for breast cancer diagnosis using machine learning. Built with Streamlit and scikit-learn.

## 🚀 Features

- **Interactive Web Interface**: Clean and intuitive Streamlit-based UI
- **Machine Learning Model**: Logistic Regression with SMOTE for balanced predictions
- **Real-time Predictions**: Instant diagnosis based on tumor measurements
- **Test Cases**: Predefined test cases for model validation
- **Responsive Design**: Works on desktop and mobile devices
- **Confidence Scores**: Shows prediction confidence for transparency

## 📊 Model Performance

- **Algorithm**: Logistic Regression with SMOTE
- **Dataset**: Breast Cancer Wisconsin (Diagnostic) Dataset
- **Features**: 30 features including mean, standard error, and worst values
- **Accuracy**: High precision and recall for both benign and malignant classes

## 🛠️ Installation & Setup

### Prerequisites
- Python 3.7+
- pip (Python package manager)

### Quick Start

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/breast-cancer-diagnosis.git
   cd breast-cancer-diagnosis
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**
   ```bash
   streamlit run app.py
   ```

4. **Open your browser**
   Navigate to `http://localhost:8501`

## 📁 Project Structure

```
Mariam_Mohamed(diagnose-breast-canser)/
│
├── README.md              # Project documentation
├── .gitignore            # Git ignore file
│
├── requirements/         # Python dependencies
│   └── requirements.txt
│
├── model/                # Trained models
│   └── logistic_regression_smote.pkl
│
├── src/                  # Source code
│   ├── model.py         # Model utilities and BreastCancerModel class
│   ├── utils.py         # Helper functions and test data
│   └── test_app.py      # Test script for model validation
│
├── data/                 # Data directory (placeholder)
├── Document/             # Documentation files
├── notebooks/            # Jupyter notebooks
└── app/                  # Application directory (placeholder)
```

## 🎯 Usage

### Making a Diagnosis
1. Open the web application
2. Navigate to "Diagnosis" page
3. Enter the 30 tumor measurements
4. Click "Predict Diagnosis"
5. Review the prediction and confidence scores

### Using Test Cases
1. Go to "Test Cases" page
2. Select a predefined test case
3. Click "Run Test Case"
4. Verify the prediction matches expected results

## 📊 Input Features

The model uses 30 features derived from digitized images of breast masses:

### Mean Values (10 features)
- Radius, texture, perimeter, area, smoothness
- Compactness, concavity, concave points, symmetry, fractal dimension

### Standard Error Values (10 features)
- Same measurements as above but representing standard error

### Worst Values (10 features)
- Same measurements as above but representing largest/worst values

## 🔧 Development

### Setting up development environment
```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Running tests
```bash
python src/test_app.py
```

### Adding new features
1. Create a new branch: `git checkout -b feature/new-feature`
2. Make your changes
3. Test thoroughly
4. Submit a pull request

## 📈 Model Training

To retrain the model with new data:

1. Open the Jupyter notebook: `notebooks/Diagnose-breast-canser.ipynb`
2. Run all cells to train the model
3. Save the new model to: `models/logistic_regression_smote.pkl`

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes, please open an issue first to discuss what you would like to change.


## ⚠️ Disclaimer

**Important**: This tool is for educational and research purposes only. It should not be used as a substitute for professional medical advice, diagnosis, or treatment. Always consult with qualified healthcare professionals for medical decisions.

## 🙏 Acknowledgments

- Dataset: Breast Cancer Wisconsin (Diagnostic) Dataset from UCI Machine Learning Repository
- Libraries: Streamlit, scikit-learn, pandas, numpy
- Icons: Emoji and Streamlit community

