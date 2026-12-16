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

## Results

The dataset has 4000 rows but only 2283 unique `signal_id` values: one signal can contribute up to 7 rows. An earlier version split rows at random, so rows of the same signal could appear in both the training and the test set (data leakage), which makes test scores optimistic.

The values below come from running `src/biomedical_signal_classifier.py --tune` after fixing this:

- The train/test split and the cross-validation used for tuning are both **grouped by `signal_id`** (`StratifiedGroupKFold`), so every signal is entirely in train or entirely in test, while the class ratio is kept close to the overall ratio (positive class: 0.2430 overall, 0.2428 train, 0.2437 test).
- The script stops with an error if any `signal_id` appears in both train and test.
- **7 duplicate feature columns are dropped** in code, because they are exact copies of other columns (`ae_max`, `zcr_max`, `zcr_min`, `zcr_mean`, `zcr_median`, `zcr_std`, `cd_std`), leaving 58 features. The CSV file itself is unchanged.
- Test set: 800 rows from 456 signals; training set: 3200 rows from 1827 signals.

| Model | Accuracy | Sensitivity (+1) | Specificity | F1-score (+1) |
|---|---:|---:|---:|---:|
| SVM baseline | 0.8012 | 0.9026 | 0.7686 | 0.6888 |
| Random Forest baseline | 0.8550 | 0.5949 | 0.9388 | 0.6667 |
| Tuned SVM | 0.8288 | 0.8667 | 0.8165 | 0.7116 |
| Tuned Random Forest | 0.8500 | 0.7692 | 0.8760 | 0.7143 |

These results come from a **single train/test split**, so differences of a few points between models may be due to chance.

### Interpretation

The baseline SVM achieved the highest sensitivity, meaning it detected the most positive cases.  
The baseline Random Forest achieved the highest accuracy and specificity but missed many positive cases, and the tuned Random Forest achieved the highest F1-score, closely followed by the tuned SVM.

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
