"""Train, compare, tune and evaluate churn models.

Run with:  python -m src.train

Method:
  1. Hold out 20% of customers as a test set (stratified).
  2. Tune each model with 5-fold cross-validation on the other 80%.
  3. Pick the model with the best cross-validated ROC-AUC.
  4. Pick the decision threshold from out-of-fold training predictions (max F1).
  5. Report on the test set, which played no part in steps 2-4.
"""
import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay,
    accuracy_score, average_precision_score, brier_score_loss, classification_report,
    confusion_matrix, f1_score, make_scorer, precision_recall_curve, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src import config
from src.data import load_data, split_xy
from src.features import build_preprocessor

SCORING = {
    "roc_auc": "roc_auc", "pr_auc": "average_precision", "accuracy": "accuracy",
    "precision": make_scorer(precision_score, zero_division=0), "recall": "recall", "f1": "f1",
}


def candidates():
    """Model name -> (estimator, hyperparameter grid)."""
    rs = config.RANDOM_STATE
    return {
        "Baseline (majority class)": (DummyClassifier(strategy="prior"), {}),
        "Logistic Regression": (
            LogisticRegression(max_iter=5000),
            {"model__C": [0.01, 0.1, 1, 10], "model__class_weight": [None, "balanced"]},
        ),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=rs),
            {"model__max_depth": [3, 5, 7], "model__min_samples_leaf": [20, 50, 100],
             "model__class_weight": [None, "balanced"]},
        ),
        "Random Forest": (
            RandomForestClassifier(n_estimators=300, random_state=rs, n_jobs=1),
            {"model__max_depth": [6, 10], "model__min_samples_leaf": [5, 20],
             "model__class_weight": [None, "balanced"]},
        ),
        "Gradient Boosting": (
            GradientBoostingClassifier(random_state=rs),
            {"model__n_estimators": [100, 200], "model__learning_rate": [0.03, 0.1],
             "model__max_depth": [2, 3]},
        ),
        "XGBoost": (
            XGBClassifier(random_state=rs, n_jobs=1, eval_metric="logloss",
                          subsample=0.8, colsample_bytree=0.8),
            {"model__n_estimators": [100, 300], "model__learning_rate": [0.02, 0.1],
             "model__max_depth": [2, 4]},
        ),
    }


def compare_models(X, y, cv):
    rows, searches = [], {}
    for name, (estimator, grid) in candidates().items():
        pipe = Pipeline([("prep", build_preprocessor()), ("model", estimator)])
        search = GridSearchCV(pipe, grid, scoring=SCORING, refit="roc_auc", cv=cv, n_jobs=-1)
        search.fit(X, y)
        i = search.best_index_
        row = {"model": name}
        for metric in SCORING:
            row[f"cv_{metric}"] = search.cv_results_[f"mean_test_{metric}"][i]
        row["cv_roc_auc_std"] = search.cv_results_["std_test_roc_auc"][i]
        row["best_params"] = json.dumps(search.best_params_)
        rows.append(row)
        searches[name] = search
        print(f"{name:<28} CV ROC-AUC = {row['cv_roc_auc']:.4f} +/- {row['cv_roc_auc_std']:.4f}")
    table = pd.DataFrame(rows).sort_values("cv_roc_auc", ascending=False)
    return table, searches


def best_f1_threshold(y_true, proba):
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return float(thresholds[np.argmax(f1[:-1])])


def scores_at(y_true, proba, threshold):
    pred = (proba >= threshold).astype(int)
    return {
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred),
        "f1": f1_score(y_true, pred),
        "confusion_matrix": confusion_matrix(y_true, pred).tolist(),
    }


def top_fraction_capture(y_true, proba, fraction):
    """Share of all churners found in the highest-risk `fraction` of customers."""
    n = int(round(len(proba) * fraction))
    top = np.argsort(-proba, kind="stable")[:n]
    y_arr = np.asarray(y_true)
    return {"customers": n, "churn_rate": float(y_arr[top].mean()),
            "share_of_churners": float(y_arr[top].sum() / y_arr.sum())}


def save_figure(fig, name):
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / name, dpi=150)
    plt.close(fig)


def evaluation_plots(model, X_test, y_test, proba, threshold):
    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_predictions(y_test, proba, ax=ax, name="Final model",
                                     plot_chance_level=True)
    ax.set_title("ROC curve (test set)")
    save_figure(fig, "06_roc_curve.png")

    fig, ax = plt.subplots(figsize=(6, 5))
    PrecisionRecallDisplay.from_predictions(y_test, proba, ax=ax, name="Final model",
                                            plot_chance_level=True)
    ax.set_title("Precision-recall curve (test set)")
    save_figure(fig, "07_precision_recall_curve.png")

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        y_test, (proba >= threshold).astype(int), display_labels=["Stayed", "Churned"],
        cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(f"Confusion matrix (threshold = {threshold:.2f})")
    save_figure(fig, "08_confusion_matrix.png")

    # Permutation importance on the raw input columns.
    result = permutation_importance(
        model, X_test, y_test, scoring="roc_auc", n_repeats=20,
        random_state=config.RANDOM_STATE, n_jobs=-1)
    importance = pd.DataFrame({
        "feature": X_test.columns, "importance": result.importances_mean,
        "std": result.importances_std,
    }).sort_values("importance", ascending=False)
    importance.to_csv(config.REPORTS_DIR / "feature_importance.csv", index=False)
    top = importance.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(top.feature, top.importance, xerr=top["std"], color="#2a78d6")
    ax.set(title="Top 10 drivers (permutation importance, test set)",
           xlabel="Drop in ROC-AUC when the column is shuffled")
    save_figure(fig, "09_feature_importance.png")


def main():
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    config.MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    X, y = split_xy(load_data())
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.RANDOM_STATE)
    cv = StratifiedKFold(config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)

    table, searches = compare_models(X_train, y_train, cv)
    table.to_csv(config.REPORTS_DIR / "model_comparison.csv", index=False)

    best_name = table.iloc[0]["model"]
    model = searches[best_name].best_estimator_
    oof = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    threshold = best_f1_threshold(y_train, oof)

    proba = model.predict_proba(X_test)[:, 1]
    metrics = {
        "best_model": best_name,
        "best_params": searches[best_name].best_params_,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "test_churners": int(y_test.sum()),
        "test_roc_auc": roc_auc_score(y_test, proba),
        "test_pr_auc": average_precision_score(y_test, proba),
        "test_brier": brier_score_loss(y_test, proba),
        "default_threshold": scores_at(y_test, proba, 0.5),
        "tuned_threshold": scores_at(y_test, proba, threshold),
        "top_10_percent": top_fraction_capture(y_test, proba, 0.10),
        "top_20_percent": top_fraction_capture(y_test, proba, 0.20),
        "sklearn_version": sklearn.__version__,
    }
    (config.REPORTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    report = classification_report(
        y_test, (proba >= threshold).astype(int), target_names=["Stayed", "Churned"])
    (config.REPORTS_DIR / "classification_report.txt").write_text(report)

    evaluation_plots(model, X_test, y_test, proba, threshold)
    joblib.dump({"model": model, "threshold": threshold, "model_name": best_name},
                config.MODEL_PATH, compress=3)

    print(f"\nBest model: {best_name}")
    print(f"Test ROC-AUC: {metrics['test_roc_auc']:.4f}  PR-AUC: {metrics['test_pr_auc']:.4f}")
    print(report)
    print(f"Model saved to {config.MODEL_PATH}")


if __name__ == "__main__":
    main()
