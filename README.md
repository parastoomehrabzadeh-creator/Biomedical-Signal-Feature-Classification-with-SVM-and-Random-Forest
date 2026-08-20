# Biomedical Signal Feature Classification with SVM and Random Forest

A clean, reproducible machine-learning project for binary classification of biomedical signal features using classical ML models.  
The original university lab notebook was refactored into a portfolio-ready GitHub project with a structured training pipeline, clear evaluation metrics, and reproducible outputs.

## Project Overview

This project applies machine-learning methods to a tabular biomedical dataset containing:

- **65 numeric signal-derived features**
- an optional `signal_id` column
- a binary target column named `class`, with labels such as `-1` and `+1`

The goal is to classify biomedical observations using two widely used classical ML approaches:

- **Support Vector Machine (SVM)**
- **Random Forest Classifier**

The workflow includes data loading, exploratory data analysis, preprocessing, baseline model training, hyperparameter tuning, and evaluation with clinically relevant metrics such as sensitivity and specificity.

## Why This Project Matters

In biomedical machine learning, accuracy alone is often not enough. A model can achieve high accuracy while still missing important positive cases.  
For that reason, this project evaluates models using:

- **Accuracy**
- **Confusion Matrix**
- **Sensitivity / Recall**
- **Specificity**
- **F1-score**

This makes the project more relevant for healthcare-related classification tasks, where false negatives and false positives can have very different consequences.

## Machine Learning Workflow

1. Load and validate the dataset
2. Remove non-predictive identifiers such as `signal_id`
3. Select numeric features
4. Handle missing values with median imputation
5. Split data into stratified train/test sets
6. Train baseline SVM and Random Forest models
7. Tune hyperparameters using randomized search
8. Evaluate all models using binary classification metrics
9. Save results and trained models

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- scikit-learn
- SciPy
- Joblib

## Reported Results from the Original Notebook

The following values are taken from the executed notebook output. They were not re-run in this repository because the raw CSV dataset is not included.

| Model | Accuracy | Sensitivity (+1) | Specificity | F1-score (+1) |
|---|---:|---:|---:|---:|
| SVM baseline | 0.7950 | 0.8763 | 0.7690 | 0.6746 |
| Random Forest baseline | 0.8725 | 0.6289 | 0.9505 | 0.7052 |
| Tuned SVM | 0.8225 | 0.8918 | 0.8003 | 0.7090 |
| Tuned Random Forest | 0.8775 | 0.7113 | 0.9307 | 0.7380 |

### Interpretation

The tuned SVM achieved the highest sensitivity, meaning it detected more positive cases.  
The tuned Random Forest achieved the best overall accuracy, specificity, and F1-score, making it the stronger balanced model in the reported experiment.

## Project Structure

```text
biomedical-signal-classification-ml/
├── data/
│   └── smaller_dataset.csv          # not included; add locally
├── models/
│   └── saved .joblib models
├── results/
│   ├── figures/
│   ├── model_comparison.csv
│   └── classification reports
├── src/
│   └── biomedical_signal_classifier.py
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

## Installation

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Activate it on macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Place the dataset in the `data/` folder as:

```text
data/smaller_dataset.csv
```

Run baseline models only:

```bash
python src/biomedical_signal_classifier.py --data data/smaller_dataset.csv --eda
```

Run baseline models plus hyperparameter tuning:

```bash
python src/biomedical_signal_classifier.py --data data/smaller_dataset.csv --eda --tune
```

Use faster tuning for quick testing:

```bash
python src/biomedical_signal_classifier.py --data data/smaller_dataset.csv --tune --n-iter-svm 6 --n-iter-rf 8
```

## Key Improvements Compared with the Original Notebook

- Removed hard-coded local Windows paths
- Removed package installation commands from notebook cells
- Replaced repeated code blocks with reusable functions
- Added a clean command-line interface
- Prevented preprocessing leakage by using scikit-learn pipelines
- Added median imputation inside the model pipeline
- Explicitly handled the positive class label for sensitivity and F1-score
- Added reproducible model saving with Joblib
- Added structured output files for metrics and reports
- Made the project suitable for GitHub and portfolio presentation

## Limitations

The raw dataset is not included in this repository.  
Results can only be reproduced after adding `smaller_dataset.csv` to the `data/` folder.

## Future Improvements

- Add feature selection inside the cross-validation pipeline
- Compare additional models such as XGBoost or Logistic Regression
- Add ROC-AUC and Precision-Recall curves
- Add SHAP-based model interpretability
- Package the project as a reusable Python module
- Add automated tests for the preprocessing and metric functions

## Author

Biomedical Engineering Master's student focused on medical imaging, AI-based signal processing, computer-assisted medicine, and medical device development.
