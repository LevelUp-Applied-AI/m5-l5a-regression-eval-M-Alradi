"""
Module 5 Week A — Lab: Regression & Evaluation

Build and evaluate logistic and linear regression models on the
Petra Telecom customer churn dataset.

Run: python lab_regression.py
"""

import pandas as pd
import numpy as np
import json
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression, Ridge, Lasso
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    classification_report,
    ConfusionMatrixDisplay,
    mean_absolute_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


def load_data(filepath="data/telecom_churn.csv"):
    """Load the telecom churn dataset.

    Returns:
        DataFrame with all columns.
    """
    # Load the CSV and return the DataFrame
    df = pd.read_csv(filepath)
    return df


def split_data(df, target_col, test_size=0.2, random_state=42):
    """Split data into train and test sets with stratification.

    Args:
        df: DataFrame with features and target.
        target_col: Name of the target column.
        test_size: Fraction for test set.
        random_state: Random seed.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test).
    """
    # Separate features and target, then split with stratification
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Detect if target is class-like 
    is_classification = (
        y.dtype == "object"
        or y.dtype == "bool"
        or y.nunique() <= 10
    )

    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y if is_classification else None
    )


def build_logistic_pipeline():
    """Build a Pipeline with StandardScaler and LogisticRegression.

    Returns:
        sklearn Pipeline object.
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            random_state=42,
            max_iter=1000,
            class_weight="balanced"
        ))
    ])


def build_ridge_pipeline():
    """Build a Pipeline with StandardScaler and Ridge regression.

    Returns:
        sklearn Pipeline object.
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=1.0))
    ])


def build_lasso_pipeline():
    """Lasso regression pipeline for feature selection comparison."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", Lasso(alpha=0.1))
    ])


def evaluate_classifier(pipeline, X_train, X_test, y_train, y_test):
    """Train the pipeline and return classification metrics.

    Args:
        pipeline: sklearn Pipeline with a classifier.
        X_train, X_test: Feature arrays.
        y_train, y_test: Label arrays.

    Returns:
        Dictionary with keys: 'accuracy', 'precision', 'recall', 'f1'.
    """
    # Fit the pipeline on training data, predict on test, compute metrics
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    # Metrics
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred)
    }


def evaluate_regressor(pipeline, X_train, X_test, y_train, y_test):
    """Train the pipeline and return regression metrics.

    Args:
        pipeline: sklearn Pipeline with a regressor.
        X_train, X_test: Feature arrays.
        y_train, y_test: Target arrays.

    Returns:
        Dictionary with keys: 'mae', 'r2'.
    """
    # Fit the pipeline, predict, and compute MAE and R²
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    # Metrics
    return {
        "mae": mean_absolute_error(y_test, y_pred),
        "r2": r2_score(y_test, y_pred)
    }


def run_cross_validation(pipeline, X_train, y_train, cv=5):
    """Run stratified cross-validation on the pipeline.

    Args:
        pipeline: sklearn Pipeline.
        X_train: Training features.
        y_train: Training labels.
        cv: Number of folds.

    Returns:
        Array of cross-validation scores.
    """
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)

    scores = cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=skf,
        scoring="accuracy"
    )
    return scores


def run_model_sweep_from_config(config_path, X, y, cv=5):
    """
    Reads a JSON config file, builds pipelines, runs cross-validation,
    and returns a results DataFrame.

    Works for logistic, ridge, and lasso models.
    """

    with open(config_path, "r") as f:
        config = json.load(f)

    results = []

    for model_cfg in config["models"]:

        name = model_cfg["name"]
        model_type = model_cfg["type"]
        params = model_cfg["params"]

        # Instantiate model dynamically
        if model_type == "logistic":
            model = LogisticRegression(**params, random_state=42)
            scoring = "accuracy"
            cv_strategy = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)

        elif model_type == "ridge":
            model = Ridge(**params)
            scoring = "r2"
            cv_strategy = cv

        elif model_type == "lasso":
            model = Lasso(**params)
            scoring = "r2"
            cv_strategy = cv

        else:
            raise ValueError(f"Unsupported model type: {model_type}")

        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("model", model)
        ])

        scores = cross_val_score(
            pipeline,
            X,
            y,
            cv=cv_strategy,
            scoring=scoring
        )

        results.append({
            "model_name": name,
            "model_type": model_type,
            "mean_score": scores.mean(),
            "std_score": scores.std()
        })

    return pd.DataFrame(results).sort_values("mean_score", ascending=False)


def plot_confusion_matrix(model, X_test, y_test):
    y_pred = model.predict(X_test)
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
    plt.show()


def plot_precision_recall_vs_threshold(y_test, y_probs, thresholds):
    """
    Plot precision and recall as a function of classification threshold.

    Args:
        y_test: True labels.
        y_probs: Predicted probabilities for positive class.
        thresholds: List of thresholds to evaluate.

    Returns:
        DataFrame with threshold metrics.
    """
    results = []

    for t in thresholds:
        y_pred = (y_probs >= t).astype(int)

        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)

        results.append((t, precision, recall, f1))

    thresh_df = pd.DataFrame(
        results,
        columns=["threshold", "precision", "recall", "f1"]
    )

    # Plot
    plt.figure()
    plt.plot(thresh_df["threshold"], thresh_df["precision"])
    plt.plot(thresh_df["threshold"], thresh_df["recall"])
    plt.xlabel("Threshold")
    plt.ylabel("Score")
    plt.title("Precision & Recall vs Threshold")
    plt.show()

    return thresh_df


def main():
    df = load_data()

    print("Dataset shape:", df.shape)
    print("\nMissing values:\n", df.isnull().sum())
    print("\nChurn distribution:\n", df["churned"].value_counts())

    numeric_features = [
        "tenure", "monthly_charges", "total_charges",
        "num_support_calls", "senior_citizen",
        "has_partner", "has_dependents"
    ]

    # =========================
    # CLASSIFICATION PIPELINE
    # =========================
    df_cls = df[numeric_features + ["churned"]].dropna()

    X_train, X_test, y_train, y_test = split_data(df_cls, "churned")

    log_pipe = build_logistic_pipeline()

    cls_metrics = evaluate_classifier(log_pipe, X_train, X_test, y_train, y_test)

    print("\nLogistic Regression Metrics:", cls_metrics)

    print("\nClassification Report:")
    log_pipe.fit(X_train, y_train)
    plot_confusion_matrix(log_pipe, X_test, y_test)
    print(classification_report(y_test, log_pipe.predict(X_test)))

    # CV
    scores = run_cross_validation(log_pipe, X_train, y_train)

    print("\nCV scores:", scores)
    print(f"Mean: {scores.mean():.3f} ± {scores.std():.3f}")

    print("\n--- Config-Driven Model Sweep ---")

    sweep_results = run_model_sweep_from_config(
        "model_config.json",
        X_train,
        y_train
    )

    print(sweep_results)

    # =========================
    # THRESHOLD TUNING
    # =========================
    print("\n--- Threshold Tuning ---")

    y_probs = log_pipe.predict_proba(X_test)[:, 1]
    thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]

    thresh_df = plot_precision_recall_vs_threshold(
        y_test,
        y_probs,
        thresholds
    )

    print(thresh_df)

    best_row = thresh_df.loc[thresh_df["f1"].idxmax()]
    print(f"\nBest Threshold by F1: {best_row['threshold']}")
    print(f"Best F1 Score: {best_row['f1']:.3f}")
    
    # =========================
    # REGRESSION PIPELINE
    # =========================
    df_reg = df[
        ["tenure", "total_charges", "num_support_calls",
         "senior_citizen", "has_partner", "has_dependents",
         "monthly_charges"]
    ].dropna()

    X_train, X_test, y_train, y_test = split_data(df_reg, "monthly_charges")

    ridge = build_ridge_pipeline()
    lasso = build_lasso_pipeline()

    ridge_metrics = evaluate_regressor(ridge, X_train, X_test, y_train, y_test)
    lasso_metrics = evaluate_regressor(lasso, X_train, X_test, y_train, y_test)

    print("\nRidge Metrics:", ridge_metrics)
    print("Lasso Metrics:", lasso_metrics)

    # Coefficient comparison
    ridge.fit(X_train, y_train)
    lasso.fit(X_train, y_train)

    print("\nFeature Coefficients (Ridge vs Lasso):")
    for f, r, l in zip(X_train.columns, ridge.named_steps["model"].coef_, lasso.named_steps["model"].coef_):
        print(f"{f:20} Ridge: {r:10.4f} | Lasso: {l:10.4f}")

    print("\nLasso removes weak features by shrinking coefficients to zero.")


"""
SUMMARY OF FINDINGS

1. Key Drivers of Churn:
Looking at the coefficients, total_charges and tenure are clearly the biggest 
players. High total charges seem to drive people away, while a longer tenure 
acts as a strong anchor keeping them with us. Things like support calls and 
having a partner matter, but they aren't moving the needle nearly as much.

2. How the Model is Doing:
The logistic regression isn't doing great. An accuracy of 63% 
is okay, but the F1-score of 0.31 tells me it's struggling to find a good 
balance. My CV scores are hovering around 60%, so the model is consistent, 
just not very sharp yet.

3. Precision vs. Recall:
The precision is only 22%, I'm basically crying wolf—predicting 
churn correctly only about 1 out of 5 times. 
If we use this to send out discounts, we’d be giving away money to 
a lot of people who were never actually planning to leave.

4. My Recommendations:
First, I want to try a different model, maybe a Random Forest, to see 
if we can catch more complex patterns. I also think we need to handle 
the data imbalance since we have way fewer churners than non-churners. 
Finally, I’d like to test some new features, like monthly averages.

5. Threshold tuning showed that the best F1-score remained at the default
threshold of 0.5. Lowering the threshold increased recall significantly but
caused precision to drop sharply, resulting in no overall improvement in
F1-score. This suggests that the logistic regression model does not produce 
strong probability separation between churners and non-churners.
"""

if __name__ == "__main__":
    main()