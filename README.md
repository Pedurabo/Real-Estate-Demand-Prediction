# Real Estate Demand Prediction - China

## Competition Overview
This project addresses China's first real-estate demand prediction challenge on Kaggle. The goal is to develop machine learning models to forecast monthly residential demand and guide real investment decisions in China's dynamic housing market.

## Competition Details
- **Platform**: Kaggle
- **Competition**: [China Real Estate Demand Prediction](https://kaggle.com/competitions/china-real-estate-demand-prediction)
- **Prize Pool**: $10,000 USD
- **Timeline**: 2 months remaining
- **Participants**: 933+ entrants

## Problem Statement
Develop a machine learning model that predicts each sector's monthly sales for newly launched private residential projects using:
- Historical transaction data
- Market conditions
- Other relevant features

## Evaluation Metric
Custom two-stage metric based on absolute percentage error:

1. **First Stage**: If >30% of samples have absolute percentage errors >100%, score = 0
2. **Second Stage**: MAPE calculated on samples with absolute percentage errors ≤1, then scaled and converted to final score

## Submission Format
- **Columns**: `id`, `new_house_transaction_amount`
- **ID Format**: `YYYY MMM_sector N` (e.g., "2024 Aug_sector 1")
- **Target**: Total new house transaction amount in ten thousand Chinese Yuan
- **Calculation**: Total transaction area × Transaction price per area

## Project Structure
```
├── data/                   # Data files (train/, test.csv, sample_submission.csv)
├── notebooks/             # Jupyter notebooks for exploration and modeling
├── models/                # Trained models and model artifacts
├── src/                   # Source code modules
│   ├── data/             # Data loading and preprocessing
│   ├── features/         # Feature engineering (basic + advanced)
│   ├── models/           # Model training, evaluation, and optimization
│   ├── validation/       # Cross-validation strategies
│   └── utils/            # Utility functions and metrics
├── config/                # Configuration files
├── submissions/           # Competition submissions
├── test_*.py             # Test scripts for each component
└── requirements.txt       # Python dependencies
```

## 🚀 **Implementation Status**

### **✅ COMPLETED FEATURES**
1. **Data Loading & Integration**: Multi-file CSV processing with robust error handling
2. **Advanced Feature Engineering**: Time series, statistical, domain-specific, interaction features
3. **Machine Learning Models**: XGBoost, LightGBM, CatBoost, RandomForest with fast training (<30s)
4. **Hyperparameter Optimization**: Optuna integration with TPE sampler and time-bounded optimization
5. **Cross-Validation Strategies**: Comprehensive validation for real estate data
6. **Model Interpretability (SHAP)**: Feature importance, individual predictions, business insights
7. **Competition Submission Generation**: Complete pipeline from data to Kaggle submissions
8. **Ensemble Optimization**: Advanced ensemble strategies for combining multiple models

### **🎯 CROSS-VALIDATION IMPLEMENTATION**
- **Time Series CV**: Appropriate for temporal real estate data
- **Sector-Based CV**: Group-based validation by real estate sectors
- **Seasonal CV**: 4-season validation for market patterns
- **K-Fold CV**: Standard validation for comparison
- **Expanding Window CV**: Progressive training window expansion
- **Nested CV**: Hyperparameter tuning with validation
- **Comprehensive Reporting**: Detailed insights and recommendations
- **⚡ Speed Optimized**: Completes full validation pipeline in under 30 seconds

### **🔍 MODEL INTERPRETABILITY (SHAP) IMPLEMENTATION**
- **Feature Importance Analysis**: SHAP-based feature ranking and visualization
- **Individual Prediction Explanation**: Understand specific prediction factors
- **Feature Interaction Analysis**: Discover feature relationships and synergies
- **Model Comparison**: Compare multiple models using SHAP values
- **Business Insights**: Real estate-specific interpretation and recommendations
- **Comprehensive Reporting**: Detailed interpretability analysis and insights

### **🚀 COMPETITION SUBMISSION GENERATION IMPLEMENTATION**
- **Complete Pipeline**: End-to-end submission generation from data to predictions
- **Multiple Strategies**: Single model, ensemble, and weighted ensemble predictions
- **Feature Options**: Advanced features or basic features for different complexity levels
- **Model Management**: Automatic model loading, training, and saving
- **Submission Validation**: Format validation, ID parsing, and prediction quality checks
- **Multiple Submissions**: Generate submissions with different strategies simultaneously

### **🔧 ENSEMBLE OPTIMIZATION IMPLEMENTATION**
- **Simple Averaging**: Mean, median, min, max ensemble strategies
- **Weighted Averaging**: Gradient descent optimization of model weights
- **Stacking Ensemble**: Meta-learner approach with Ridge, Lasso, Linear, RandomForest
- **Blending Ensemble**: Validation-based weight optimization
- **Dynamic Selection**: Performance, diversity, and hybrid model selection
- **Cross-Validation Ensemble**: Fold-based ensemble with validation weights
- **Comprehensive Comparison**: Automated evaluation of all ensemble methods
- **Configuration Management**: Save/load ensemble configurations and weights

## Getting Started

### 1. Environment Setup
```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Data Download
Download the competition data from Kaggle and place it in the `data/` directory:
- `train.csv` - Training data
- `test.csv` - Test data
- `sample_submission.csv` - Sample submission format

### 3. Run Initial Exploration
```bash
# Start Jupyter notebook
jupyter notebook notebooks/
```

### 4. Test Components
```bash
# Test comprehensive cross-validation
python test_cross_validation.py

# Test advanced feature engineering
python test_advanced_features.py

# Test machine learning models
python test_ml_models.py

# Test hyperparameter optimization
python test_hyperparameter_optimization.py

# Test SHAP model interpretability
python test_shap_interpretability.py

# Test competition submission generation
python test_submission_generation.py

# Test ensemble optimization
python test_ensemble_optimization.py
```

## Key Challenges
1. **Data Quality**: Ensuring clean and consistent data across different sectors
2. **Feature Engineering**: Creating meaningful features from market conditions
3. **Model Selection**: Choosing appropriate algorithms for time series prediction
4. **Evaluation**: Understanding the custom two-stage metric
5. **Generalization**: Ensuring models work across different sectors and time periods

## Success Criteria
- **Target Score**: ≥0.75 for bonus prizes
- **Model Performance**: Accurate predictions across different sectors
- **Business Impact**: Actionable insights for real estate investment decisions

## Timeline
- **Week 1-2**: Data exploration and feature engineering
- **Week 3-4**: Model development and initial submissions
- **Week 5-6**: Model refinement and ensemble methods
- **Week 7-8**: Final optimization and submission

## Resources
- [Competition Page](https://kaggle.com/competitions/china-real-estate-demand-prediction)
- [Discussion Forum](https://kaggle.com/competitions/china-real-estate-demand-prediction/discussion)
- [Data Description](https://kaggle.com/competitions/china-real-estate-demand-prediction/data)

## Team
- **Competition**: Individual/Team participation
- **Goal**: Top 10 placement for code review consideration

Good luck with the competition! 🏠📈
