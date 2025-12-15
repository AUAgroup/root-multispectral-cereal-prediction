# Multispectral Cereal Prediction - Machine Learning Pipeline

## Overview

This repository contains a comprehensive machine learning pipeline for predicting cereal fertilization outcomes using multispectral remote sensing data. The pipeline evaluates multiple regression algorithms to predict key agricultural metrics including yield, nitrogen use efficiency (NUE), nitrogen utilization efficiency (NUtE), and nitrogen harvest index (NHI).

## 📁 Files Structure

```
repo/
├── experiments_paper.ipynb          # Main ML pipeline notebook
├── fertilization-all_years-sample.csv  # Sample dataset
├── data/                           # Full dataset directory
│   └── fertilization-all_years.csv
├── logs/                          # Logging directory
│   └── debug_a.log               # Debug logs
└── README.md                     # This file
```

## 🎯 Research Objectives

The code systematically evaluates different combinations of multispectral and morphological features to predict:

- **Yield (Kg/ha)**: Crop yield per hectare
- **NUE**: Nitrogen Use Efficiency
- **NUtE**: Nitrogen Utilization Efficiency  
- **NHI**: Nitrogen Harvest Index

## 📊 Dataset Description

The dataset contains measurements across multiple years (2023-2025) with the following feature categories:

### Multispectral Indices
- **MCARI** (Modified Chlorophyll Absorption Ratio Index): Stages 1-5
- **NDVI** (Normalized Difference Vegetation Index): Stages 1-5
- **SPAD**: Chlorophyll meter readings (Stages 1-4)

### Morphological Features
- **Plant Height**: Measurements across 5 growth stages
- **Root System**: Total root length and diameter measurements
- **Biomass**: Fresh and dry weight measurements
- **Diameter**: Average and maximum diameter measurements

### Target Variables
- **Yield (Kg/ha)**: Primary productivity measure
- **NUE, NUtE, NHI, NAE**: Nitrogen efficiency metrics

## 🤖 Machine Learning Models

The pipeline evaluates **9 different regression algorithms**:

### Traditional ML Models
1. **Ridge Regression**: L2 regularized linear model
2. **Lasso Regression**: L1 regularized linear model with feature selection
3. **Huber Regression**: Robust regression for outlier resistance
4. **ARD Regression**: Automatic Relevance Determination Bayesian regression

### Ensemble Methods
5. **Random Forest**: Bagging-based ensemble
6. **Extra Trees**: Extremely randomized trees
7. **AdaBoost**: Adaptive boosting with decision trees

### Advanced Models
8. **Support Vector Regression (SVR)**: Kernel-based regression
9. **TabPFN Regressor**: Transformer-based neural network for tabular data

## ⚙️ Key Features

### Robust Cross-Validation
- **10×5 Repeated K-Fold** cross-validation for reliable performance estimates
- Handles both categorical and numerical features automatically
- Stratified evaluation across multiple targets

### Comprehensive Hyperparameter Tuning
Each model includes extensive hyperparameter grids:
- **Ridge/Lasso**: Regularization strength, intercept fitting
- **Random Forest/Extra Trees**: Tree count, depth, splitting criteria
- **SVR**: Kernel types, regularization, epsilon values
- **ARD**: Precision parameters and iteration limits

### Feature Combination Analysis
- Systematic evaluation of **all 2-feature combinations** from 14 available features
- Total combinations: C(14,2) = 91 feature pairs
- Identifies optimal feature subsets for each target variable

### Automated Pipeline
```python
# Pipeline structure for each model:
Pipeline([
    ('impute', SimpleImputer(strategy='median')),  # Handle missing values
    ('scale', StandardScaler()),                   # Normalize features
    ('reg', Regressor())                          # Apply regression model
])
```

## 📈 Performance Metrics

### Primary Metrics
- **R² Score**: Coefficient of determination (refit metric)
- **RMSE**: Root Mean Square Error (evaluation metric)

### Statistical Reporting
- Mean and standard deviation across CV folds
- Best hyperparameters for each model-target combination
- Number of hyperparameter combinations tested

## 🔧 Usage

### Prerequisites
```bash
pip install numpy pandas scikit-learn tabpfn
```

### Running the Experiment
1. **Data Preparation**: Place your dataset in `data/fertilization-all_years.csv`
2. **Configure Features**: Modify `NUM_EXPLANATORY_VARIABLES` if needed (currently set to 2)
3. **Execute Pipeline**: Run all cells in `experiments_paper.ipynb`

### Output
- **CSV Files**: One file per feature combination (e.g., `MCARI 2_SPAD 3.csv`)
- **Log Files**: Detailed execution logs in `logs/debug_a.log`
- **Performance Results**: Sorted by R² score for each target variable

## 📋 Experiment Configuration

```python
# Key parameters
NUM_EXPLANATORY_VARIABLES = 2    # Feature combination size
N_JOBS = os.cpu_count()          # Parallel processing
RANDOM_STATE = 42                # Reproducibility

# Cross-validation setup
RepeatedKFold(n_splits=5, n_repeats=10, random_state=42)
```

## 🔍 Results Interpretation

Each output CSV contains:
- **target**: Target variable name
- **model**: Algorithm used
- **cv_protocol**: Cross-validation setup
- **best_params**: Optimal hyperparameters
- **r2_mean/std**: R² performance metrics
- **rmse_mean/std**: RMSE performance metrics
- **n_candidates**: Total hyperparameter combinations tested

## 🚀 Advanced Features

### Parallel Processing
- Utilizes all CPU cores for faster execution
- GridSearchCV parallelization across hyperparameter combinations

### Robust Error Handling
- Graceful handling of problematic feature combinations
- Comprehensive logging for debugging

### Scalable Design
- Easy addition of new models to the pipeline
- Configurable feature selection strategies
- Extensible to different target variables

## 📝 Research Applications

This pipeline is designed for:
- **Precision Agriculture**: Optimal feature selection for crop monitoring
- **Remote Sensing Research**: Multispectral index effectiveness evaluation  
- **Nitrogen Management**: Understanding N-efficiency relationships
- **Yield Prediction**: Early season yield forecasting

## 🔬 Scientific Rigor

- **Reproducible Results**: Fixed random seeds throughout
- **Statistical Validation**: Repeated cross-validation for robust estimates
- **Comprehensive Evaluation**: Multiple metrics and model types
- **Feature Engineering**: Systematic combination analysis

## 📚 Dependencies

- `pandas`: Data manipulation and analysis
- `numpy`: Numerical computing
- `scikit-learn`: Machine learning algorithms and evaluation
- `tabpfn`: Transformer-based tabular prediction
- `itertools`: Feature combination generation

## 🤝 Contributing

To extend the pipeline:
1. Add new models to `models_and_grids` dictionary
2. Include appropriate hyperparameter grids
3. Update feature lists as needed
4. Modify target variables for different research questions

## 📖 Citation

If you use this code in your research, please cite the associated paper and repository.

---