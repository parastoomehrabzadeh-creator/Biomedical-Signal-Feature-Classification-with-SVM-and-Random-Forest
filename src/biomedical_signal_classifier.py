#!/usr/bin/env python3
"""
Biomedical Signal Feature Classification with SVM and Random Forest.

This script converts the original lab notebook into a reproducible machine-learning
pipeline. It trains baseline and tuned SVM / Random Forest classifiers on a
tabular biomedical feature dataset with:
    - 65 numeric feature columns
    - optional signal_id column
    - binary class column with labels such as {-1, 1}

The code intentionally avoids hard-coded local paths and prevents data leakage by
fitting preprocessing steps only on the training data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import loguniform, randint
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_recall_fscore_support,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedGroupKFold,
    StratifiedShuffleSplit,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


RANDOM_STATE = 42
POSITIVE_LABEL = 1
NEGATIVE_LABEL = -1


def load_dataset(csv_path: Path) -> pd.DataFrame:
    """Load the input CSV and validate the required target column."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {csv_path}\n"
            "Place the CSV file in data/ or pass the path with --data."
        )

    data = pd.read_csv(csv_path)

    if "class" not in data.columns:
        raise ValueError("The dataset must contain a target column named 'class'.")

    return data


def find_duplicate_columns(X: pd.DataFrame) -> List[str]:
    """
    Return columns whose values are exactly identical to an earlier column.

    The check compares raw values only (no labels), so it does not leak target
    information. In the provided dataset, the zcr_* summary statistics are copies
    of rm_*, ae_max equals ds_max and cd_std equals ca_std.
    """
    return X.columns[X.T.duplicated(keep="first")].tolist()


def prepare_features(data: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    """
    Split dataframe into numeric features, target and groups.

    signal_id is removed from the features because it is an identifier, but it is
    returned as the group label: several rows come from the same signal, and rows
    of one signal must never be split between train and test.
    Non-numeric feature columns and exact duplicate columns are excluded.
    """
    X = data.drop(columns=["class", "signal_id"], errors="ignore")
    X = X.select_dtypes(include=np.number)
    y = data["class"]

    if X.empty:
        raise ValueError("No numeric feature columns were found after preprocessing.")

    duplicate_columns = find_duplicate_columns(X)
    if duplicate_columns:
        print(f"Dropping {len(duplicate_columns)} duplicate columns: {duplicate_columns}")
        X = X.drop(columns=duplicate_columns)

    if "signal_id" in data.columns:
        groups = data["signal_id"].astype(str)
    else:
        print("Warning: no signal_id column; each row is treated as its own group.")
        groups = pd.Series(data.index.astype(str), index=data.index)

    return X, y, groups


def grouped_train_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    test_size: float,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.Series]:
    """
    Split into train/test so that every group lands entirely on one side, while
    keeping the class ratio as close as possible (StratifiedGroupKFold).

    The test fraction is approximated as 1 / round(1 / test_size): 0.20 -> 5 folds.
    """
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    n_splits = max(2, int(round(1 / test_size)))
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    train_idx, test_idx = next(splitter.split(X, y, groups))

    return (
        X.iloc[train_idx],
        X.iloc[test_idx],
        y.iloc[train_idx],
        y.iloc[test_idx],
        groups.iloc[train_idx],
        groups.iloc[test_idx],
    )


def check_no_group_overlap(groups_train: pd.Series, groups_test: pd.Series) -> None:
    """Raise an error if any signal_id appears in both train and test."""
    shared = set(groups_train) & set(groups_test)
    if shared:
        examples = sorted(shared)[:5]
        raise ValueError(
            f"Data leakage: {len(shared)} signal_id value(s) appear in both train and "
            f"test, e.g. {examples}."
        )


def generate_eda(data: pd.DataFrame, output_dir: Path) -> None:
    """Create basic EDA artifacts for GitHub/reporting."""
    output_dir.mkdir(parents=True, exist_ok=True)

    numeric_data = data.select_dtypes(include=np.number)

    # Save feature means.
    feature_means = numeric_data.drop(columns=["class", "signal_id"], errors="ignore").mean()
    feature_means.sort_values(ascending=False).to_csv(output_dir / "feature_means.csv")

    # Save class distribution.
    data["class"].value_counts().sort_index().to_csv(output_dir / "class_distribution.csv")

    # Correlation heatmap.
    corr = numeric_data.drop(columns=["class", "signal_id"], errors="ignore").corr()
    plt.figure(figsize=(14, 10))
    sns.heatmap(corr, cmap="coolwarm", center=0, square=False)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(output_dir / "figures" / "correlation_heatmap.png", dpi=200)
    plt.close()

    # Class distribution plot.
    plt.figure(figsize=(6, 4))
    data["class"].value_counts().sort_index().plot(kind="bar")
    plt.title("Class Distribution")
    plt.xlabel("Class")
    plt.ylabel("Number of Samples")
    plt.tight_layout()
    plt.savefig(output_dir / "figures" / "class_distribution.png", dpi=200)
    plt.close()


def build_baseline_models() -> Dict[str, BaseEstimator]:
    """Create baseline SVM and Random Forest models."""
    svm = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("svc", SVC(kernel="linear", class_weight="balanced", random_state=RANDOM_STATE)),
        ]
    )

    rf = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "rf",
                RandomForestClassifier(
                    n_estimators=300,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                    class_weight="balanced_subsample",
                ),
            ),
        ]
    )

    return {"svm_baseline": svm, "rf_baseline": rf}


def compute_binary_metrics(
    y_true: pd.Series,
    y_pred: np.ndarray,
    positive_label: int = POSITIVE_LABEL,
    negative_label: int = NEGATIVE_LABEL,
) -> Tuple[Dict[str, Any], np.ndarray]:
    """
    Compute accuracy, sensitivity, specificity and F1-score.

    Sensitivity/Recall is computed for the positive class (+1 by default).
    Specificity is computed as TN / (TN + FP) for the negative class.
    """
    labels = [negative_label, positive_label]
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    if cm.shape != (2, 2):
        raise ValueError(
            "This metric function expects a binary classification problem "
            f"with labels {labels}."
        )

    tn, fp, fn, tp = cm.ravel()

    accuracy = accuracy_score(y_true, y_pred)
    precision, sensitivity, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        average="binary",
        pos_label=positive_label,
        zero_division=0,
    )
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    metrics = {
        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "accuracy": float(accuracy),
        "precision_positive": float(precision),
        "sensitivity_recall_positive": float(sensitivity),
        "specificity": float(specificity),
        "f1_positive": float(f1),
    }

    return metrics, cm


def evaluate_model(
    name: str,
    model: BaseEstimator,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    output_dir: Path,
) -> Dict[str, Any]:
    """Evaluate one model and save metrics, confusion matrix and report."""
    y_pred = model.predict(X_test)
    metrics, cm = compute_binary_metrics(y_test, y_pred)

    report = classification_report(y_test, y_pred, digits=4, zero_division=0)

    model_result_dir = output_dir / name
    model_result_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(cm, index=["true_-1", "true_+1"], columns=["pred_-1", "pred_+1"]).to_csv(
        model_result_dir / "confusion_matrix.csv"
    )

    with open(model_result_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    with open(model_result_dir / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(report)

    return {"model": name, **metrics}


def tune_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    groups_train: pd.Series,
    search_fraction: float = 0.40,
    n_iter_svm: int = 20,
    n_iter_rf: int = 30,
) -> Dict[str, BaseEstimator]:
    """
    Tune SVM and Random Forest with randomized search.

    A stratified subset is used for search to keep runtime manageable. The best
    estimators are refitted on the full training set afterward. Cross-validation
    folds are grouped by signal_id, so no signal is in both a training fold and
    its validation fold.
    """
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    scorer = make_scorer(f1_score, pos_label=POSITIVE_LABEL)

    if not 0 < search_fraction <= 1:
        raise ValueError("search_fraction must be between 0 and 1.")

    if search_fraction < 1:
        splitter = StratifiedShuffleSplit(
            n_splits=1,
            train_size=search_fraction,
            random_state=RANDOM_STATE,
        )
        search_idx, _ = next(splitter.split(X_train, y_train))
        X_search = X_train.iloc[search_idx]
        y_search = y_train.iloc[search_idx]
        groups_search = groups_train.iloc[search_idx]
    else:
        X_search = X_train
        y_search = y_train
        groups_search = groups_train

    svm_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("svc", SVC(class_weight="balanced", random_state=RANDOM_STATE)),
        ]
    )

    svm_param_dist = {
        "svc__kernel": ["linear", "rbf"],
        "svc__C": loguniform(1e-2, 1e2),
        "svc__gamma": loguniform(1e-3, 1e0),
    }

    svm_search = RandomizedSearchCV(
        svm_pipe,
        svm_param_dist,
        n_iter=n_iter_svm,
        scoring=scorer,
        cv=cv,
        n_jobs=-1,
        random_state=RANDOM_STATE,
        refit=True,
    )
    svm_search.fit(X_search, y_search, groups=groups_search)
    best_svm = svm_search.best_estimator_
    best_svm.fit(X_train, y_train)

    rf_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "rf",
                RandomForestClassifier(
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                    class_weight="balanced_subsample",
                ),
            ),
        ]
    )

    rf_param_dist = {
        "rf__n_estimators": randint(100, 400),
        "rf__max_depth": randint(5, 30),
        "rf__min_samples_split": randint(2, 12),
        "rf__min_samples_leaf": randint(1, 8),
        "rf__max_features": ["sqrt", "log2"],
        "rf__bootstrap": [True, False],
    }

    rf_search = RandomizedSearchCV(
        rf_pipe,
        rf_param_dist,
        n_iter=n_iter_rf,
        scoring=scorer,
        cv=cv,
        n_jobs=-1,
        random_state=RANDOM_STATE,
        refit=True,
    )
    rf_search.fit(X_search, y_search, groups=groups_search)
    best_rf = rf_search.best_estimator_
    best_rf.fit(X_train, y_train)

    return {
        "svm_tuned": best_svm,
        "rf_tuned": best_rf,
        "svm_best_params": svm_search.best_params_,
        "rf_best_params": rf_search.best_params_,
    }


def run_pipeline(args: argparse.Namespace) -> None:
    """Main training and evaluation workflow."""
    data_path = Path(args.data)
    output_dir = Path(args.output_dir)
    model_dir = Path(args.model_dir)

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "figures").mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    data = load_dataset(data_path)
    X, y, groups = prepare_features(data)

    print(f"Dataset shape: {data.shape}")
    print(f"Feature matrix shape: {X.shape}")
    print("Class distribution:")
    print(y.value_counts().sort_index())

    if args.eda:
        generate_eda(data, output_dir)

    X_train, X_test, y_train, y_test, groups_train, groups_test = grouped_train_test_split(
        X, y, groups, test_size=args.test_size
    )
    check_no_group_overlap(groups_train, groups_test)

    print(f"Train shape: {X_train.shape} ({groups_train.nunique()} signals)")
    print(f"Test shape : {X_test.shape} ({groups_test.nunique()} signals)")
    print(f"Positive-class ratio: overall {(y == POSITIVE_LABEL).mean():.4f}, "
          f"train {(y_train == POSITIVE_LABEL).mean():.4f}, "
          f"test {(y_test == POSITIVE_LABEL).mean():.4f}")

    all_results = []

    baseline_models = build_baseline_models()
    for name, model in baseline_models.items():
        model.fit(X_train, y_train)
        result = evaluate_model(name, model, X_test, y_test, output_dir)
        all_results.append(result)
        joblib.dump(model, model_dir / f"{name}.joblib")

    if args.tune:
        tuned = tune_models(
            X_train,
            y_train,
            groups_train,
            search_fraction=args.search_fraction,
            n_iter_svm=args.n_iter_svm,
            n_iter_rf=args.n_iter_rf,
        )

        with open(output_dir / "best_hyperparameters.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "svm_tuned": tuned["svm_best_params"],
                    "rf_tuned": tuned["rf_best_params"],
                },
                f,
                indent=2,
            )

        for name in ["svm_tuned", "rf_tuned"]:
            model = tuned[name]
            result = evaluate_model(name, model, X_test, y_test, output_dir)
            all_results.append(result)
            joblib.dump(model, model_dir / f"{name}.joblib")

    results_df = pd.DataFrame(all_results)
    results_df.to_csv(output_dir / "model_comparison.csv", index=False)

    display_cols = [
        "model",
        "accuracy",
        "sensitivity_recall_positive",
        "specificity",
        "f1_positive",
        "TP",
        "TN",
        "FP",
        "FN",
    ]

    print("\nModel comparison:")
    print(results_df[display_cols].round(4))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate SVM and Random Forest models on biomedical signal features."
    )
    parser.add_argument(
        "--data",
        type=str,
        default="data/smaller_dataset.csv",
        help="Path to the CSV dataset.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Directory for metrics, plots and reports.",
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default="models",
        help="Directory for saved joblib models.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.20,
        help="Test-set fraction.",
    )
    parser.add_argument(
        "--eda",
        action="store_true",
        help="Generate EDA outputs such as feature means and correlation heatmap.",
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Run randomized hyperparameter tuning.",
    )
    parser.add_argument(
        "--search-fraction",
        type=float,
        default=0.40,
        help="Fraction of the training set used for hyperparameter search.",
    )
    parser.add_argument(
        "--n-iter-svm",
        type=int,
        default=20,
        help="Number of randomized-search iterations for SVM.",
    )
    parser.add_argument(
        "--n-iter-rf",
        type=int,
        default=30,
        help="Number of randomized-search iterations for Random Forest.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run_pipeline(parse_args())
