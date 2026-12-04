
import os
import json
import time
import warnings
import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import (
    StratifiedGroupKFold,
    RandomizedSearchCV,
    cross_val_score
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
    classification_report
)

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from config import (
    PROCESSED_DIR,
    RESULTS_DIR,
    FIGURES_DIR,
    ARTIFACTS_DIR,
    FEATURES,
    TARGET,
    RANDOM_STATE
)

warnings.filterwarnings(
    "ignore",
    category=FutureWarning
)

N_JOBS = min(4, os.cpu_count() or 1)

sns.set_theme(style="whitegrid")


# =========================================================
# 1. LOAD DATA
# =========================================================

def load_data():

    train_df = pd.read_csv(
        PROCESSED_DIR / "train.csv"
    )

    test_df = pd.read_csv(
        PROCESSED_DIR / "test.csv"
    )

    X_train = train_df[FEATURES]
    y_train = train_df[TARGET]

    X_test = test_df[FEATURES]
    y_test = test_df[TARGET]

    groups = pd.util.hash_pandas_object(
        X_train,
        index=False
    ).to_numpy()

    print("\nTraining features:", X_train.shape)
    print("Testing features:", X_test.shape)

    print("CPU workers:", N_JOBS)

    return X_train, X_test, y_train, y_test, groups


# =========================================================
# 2. DEFINE MODELS AND SEARCH SPACES
# =========================================================

def get_models():

    models = {

        "Logistic Regression": {

            "model": Pipeline([
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=2000,
                        random_state=RANDOM_STATE
                    )
                )
            ]),

            "params": {
                "classifier__C": [
                    0.01, 0.1, 1.0
                ],
                "classifier__class_weight": [
                    None, "balanced"
                ]
            },

            "n_iter": 6,

            "filename": "logistic_regression"
        },

        "Random Forest": {

            "model": RandomForestClassifier(
                random_state=RANDOM_STATE,
                n_jobs=1
            ),

            "params": {
                "n_estimators": [
                    150, 250, 400
                ],
                "max_depth": [
                    5, 8, 12, 16, None
                ],
                "min_samples_split": [
                    2, 5, 10, 20
                ],
                "min_samples_leaf": [
                    1, 3, 5, 10
                ],
                "max_features": [
                    "sqrt", 0.7, 1.0
                ],
                "class_weight": [
                    None, "balanced"
                ]
            },

            "n_iter": 12,

            "filename": "random_forest"
        },

        "XGBoost": {

            "model": XGBClassifier(
                objective="binary:logistic",
                eval_metric="logloss",
                tree_method="hist",
                random_state=RANDOM_STATE,
                n_jobs=1,
                verbosity=0
            ),

            "params": {
                "n_estimators": [
                    100, 200, 300, 500
                ],
                "max_depth": [
                    3, 4, 5, 6
                ],
                "learning_rate": [
                    0.01, 0.03, 0.05, 0.1
                ],
                "subsample": [
                    0.7, 0.8, 1.0
                ],
                "colsample_bytree": [
                    0.7, 0.8, 1.0
                ],
                "min_child_weight": [
                    1, 3, 5, 10
                ],
                "reg_lambda": [
                    1, 5, 10
                ]
            },

            "n_iter": 16,

            "filename": "xgboost"
        },

        "LightGBM": {

            "model": LGBMClassifier(
                objective="binary",
                random_state=RANDOM_STATE,
                n_jobs=1,
                verbosity=-1
            ),

            "params": {
                "n_estimators": [
                    100, 200, 300, 500
                ],
                "learning_rate": [
                    0.01, 0.03, 0.05, 0.1
                ],
                "num_leaves": [
                    15, 31, 63
                ],
                "max_depth": [
                    4, 6, 8, -1
                ],
                "min_child_samples": [
                    20, 40, 60, 100
                ],
                "subsample": [
                    0.7, 0.8, 1.0
                ],
                "subsample_freq": [1],
                "colsample_bytree": [
                    0.7, 0.8, 1.0
                ],
                "reg_lambda": [
                    0, 1, 5, 10
                ]
            },

            "n_iter": 16,

            "filename": "lightgbm"
        }
    }

    return models


# =========================================================
# 3. HYPERPARAMETER TUNING
# =========================================================

def tune_models(X_train, y_train, groups):

    models = get_models()

    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    # Materialize the folds so every model
    # uses exactly the same validation splits.
    cv_splits = list(
        cv.split(X_train, y_train, groups)
    )

    for train_idx, val_idx in cv_splits:

        train_groups = set(groups[train_idx])
        val_groups = set(groups[val_idx])

        assert not train_groups.intersection(
            val_groups
        )

    trained_models = {}
    experiment_records = []
    validation_results = []

    for name, config in models.items():

        print("\n" + "=" * 60)
        print("TRAINING:", name)
        print("=" * 60)

        start = time.perf_counter()

        # Evaluate untuned baseline
        baseline_scores = cross_val_score(
            clone(config["model"]),
            X_train,
            y_train,
            cv=cv_splits,
            scoring="roc_auc",
            n_jobs=N_JOBS,
            error_score="raise"
        )

        baseline_auc = baseline_scores.mean()

        print(
            f"\nBaseline CV ROC-AUC: "
            f"{baseline_auc:.6f}"
        )

        # Systematic hyperparameter search
        search = RandomizedSearchCV(
            estimator=config["model"],
            param_distributions=config["params"],
            n_iter=config["n_iter"],
            scoring="roc_auc",
            cv=cv_splits,
            n_jobs=N_JOBS,
            random_state=RANDOM_STATE,
            verbose=2,
            refit=True,
            return_train_score=True,
            error_score="raise"
        )

        search.fit(X_train, y_train)

        elapsed = time.perf_counter() - start

        best_model = search.best_estimator_
        best_auc = float(search.best_score_)

        best_std = float(
            search.cv_results_[
                "std_test_score"
            ][search.best_index_]
        )

        print("\nBest parameters:")
        print(search.best_params_)

        print(f"Best CV ROC-AUC: {best_auc:.6f}")

        print(
            f"CV standard deviation: "
            f"{best_std:.6f}"
        )

        print(
            f"Training time: "
            f"{elapsed / 60:.2f} minutes"
        )

        # Save every hyperparameter experiment
        cv_results = pd.DataFrame(
            search.cv_results_
        )

        cv_results.insert(0, "model", name)

        cv_results.to_csv(
            RESULTS_DIR /
            f"{config['filename']}_experiments.csv",
            index=False
        )

        experiment_records.append(cv_results)

        # Save each tuned model
        model_path = (
            ARTIFACTS_DIR /
            f"{config['filename']}.joblib"
        )

        joblib.dump(
            best_model,
            model_path,
            compress=3
        )

        trained_models[name] = best_model

        validation_results.append({
            "model": name,
            "baseline_cv_roc_auc": float(
                baseline_auc
            ),
            "tuned_cv_roc_auc": best_auc,
            "cv_std": best_std,
            "cv_improvement": float(
                best_auc - baseline_auc
            ),
            "training_seconds": elapsed,
            "best_parameters": json.dumps(
                search.best_params_,
                default=str
            )
        })

        # Save incremental results
        pd.DataFrame(validation_results).to_csv(
            RESULTS_DIR / "validation_results.csv",
            index=False
        )

    all_experiments = pd.concat(
        experiment_records,
        ignore_index=True
    )

    all_experiments.to_csv(
        RESULTS_DIR / "hyperparameter_results.csv",
        index=False
    )

    validation_df = pd.DataFrame(
        validation_results
    )

    validation_df = validation_df.sort_values(
        "tuned_cv_roc_auc",
        ascending=False
    )

    validation_df.to_csv(
        RESULTS_DIR / "validation_results.csv",
        index=False
    )

    return trained_models, validation_df


# =========================================================
# 4. SELECT FINAL BLACK-BOX MODEL
# =========================================================

def select_best_model(
    trained_models,
    validation_df
):

    black_box_results = validation_df[
        validation_df["model"] !=
        "Logistic Regression"
    ]

    winner = black_box_results.iloc[0]

    best_name = winner["model"]
    best_model = trained_models[best_name]

    joblib.dump(
        best_model,
        ARTIFACTS_DIR / "best_model.joblib",
        compress=3
    )

    model_info = {
        "model_name": best_name,
        "selection_metric": "CV ROC-AUC",
        "cv_roc_auc": float(
            winner["tuned_cv_roc_auc"]
        ),
        "cv_std": float(winner["cv_std"]),
        "best_parameters": json.loads(
            winner["best_parameters"]
        ),
        "features": FEATURES,
        "positive_class": 1,
        "classification_threshold": 0.5,
        "random_state": RANDOM_STATE
    }

    with open(
        ARTIFACTS_DIR / "model_info.json",
        "w"
    ) as file:

        json.dump(
            model_info,
            file,
            indent=4
        )

    print("\n" + "=" * 60)
    print("FINAL MODEL SELECTED:", best_name)
    print("=" * 60)

    print(
        "Validation ROC-AUC:",
        model_info["cv_roc_auc"]
    )

    print(
        "Model selected before examining "
        "held-out test performance."
    )

    return best_name


# =========================================================
# 5. HELD-OUT TEST EVALUATION
# =========================================================

def evaluate_models(
    trained_models,
    X_test,
    y_test,
    validation_df,
    best_name
):

    results = []
    predictions = {}

    prediction_df = pd.DataFrame({
        "actual": y_test.to_numpy()
    })

    for name, model in trained_models.items():

        probabilities = model.predict_proba(
            X_test
        )[:, 1]

        predicted = (
            probabilities >= 0.5
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_test,
            predicted,
            labels=[0, 1]
        ).ravel()

        cv_auc = validation_df.loc[
            validation_df["model"] == name,
            "tuned_cv_roc_auc"
        ].iloc[0]

        metrics = {
            "model": name,
            "selected": name == best_name,
            "cv_roc_auc": float(cv_auc),

            "accuracy": accuracy_score(
                y_test, predicted
            ),

            "precision": precision_score(
                y_test,
                predicted,
                zero_division=0
            ),

            "recall": recall_score(
                y_test,
                predicted,
                zero_division=0
            ),

            "f1_score": f1_score(
                y_test,
                predicted,
                zero_division=0
            ),

            "roc_auc": roc_auc_score(
                y_test,
                probabilities
            ),

            "average_precision":
                average_precision_score(
                    y_test,
                    probabilities
                ),

            "brier_score": brier_score_loss(
                y_test,
                probabilities
            ),

            "specificity": tn / (tn + fp),

            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp)
        }

        results.append(metrics)

        predictions[name] = {
            "probabilities": probabilities,
            "predicted": predicted
        }

        filename = name.lower().replace(
            " ", "_"
        )

        prediction_df[
            f"{filename}_probability"
        ] = probabilities

        prediction_df[
            f"{filename}_prediction"
        ] = predicted

        report = classification_report(
            y_test,
            predicted,
            output_dict=True,
            zero_division=0
        )

        pd.DataFrame(report).transpose().to_csv(
            RESULTS_DIR /
            f"{filename}_classification_report.csv"
        )

        print("\n" + "-" * 60)
        print("TEST RESULTS:", name)
        print("-" * 60)

        for metric, value in metrics.items():

            if isinstance(value, float):
                print(f"{metric}: {value:.6f}")

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "cv_roc_auc",
        ascending=False
    )

    results_df.to_csv(
        RESULTS_DIR / "model_comparison.csv",
        index=False
    )

    prediction_df.to_csv(
        RESULTS_DIR / "test_predictions.csv",
        index=False
    )

    return results_df, predictions


# =========================================================
# 6. PERFORMANCE VISUALIZATIONS
# =========================================================

def save_plot(filename):

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved:", filename)


def plot_roc_curves(y_test, predictions):

    plt.figure(figsize=(9, 7))

    for name, values in predictions.items():

        probabilities = values["probabilities"]

        fpr, tpr, _ = roc_curve(
            y_test,
            probabilities
        )

        auc = roc_auc_score(
            y_test,
            probabilities
        )

        plt.plot(
            fpr,
            tpr,
            linewidth=2,
            label=f"{name} (AUC = {auc:.4f})"
        )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        label="Random classifier"
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Held-Out Test ROC Curves")
    plt.legend(loc="lower right")

    save_plot("09_roc_curves.png")


def plot_pr_curves(y_test, predictions):

    plt.figure(figsize=(9, 7))

    for name, values in predictions.items():

        probabilities = values["probabilities"]

        precision, recall, _ = (
            precision_recall_curve(
                y_test,
                probabilities
            )
        )

        ap = average_precision_score(
            y_test,
            probabilities
        )

        plt.plot(
            recall,
            precision,
            linewidth=2,
            label=f"{name} (AP = {ap:.4f})"
        )

    plt.axhline(
        y_test.mean(),
        linestyle="--",
        color="gray",
        label="Positive class prevalence"
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curves")
    plt.legend()

    save_plot("10_precision_recall_curves.png")


def plot_confusion_matrices(
    y_test,
    predictions
):

    fig, axes = plt.subplots(
        2, 2,
        figsize=(12, 10)
    )

    for ax, (name, values) in zip(
        axes.flatten(),
        predictions.items()
    ):

        cm = confusion_matrix(
            y_test,
            values["predicted"],
            labels=[0, 1]
        )

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=[
                "No Default",
                "Default"
            ],
            yticklabels=[
                "No Default",
                "Default"
            ],
            ax=ax
        )

        ax.set_title(name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    fig.suptitle(
        "Model Confusion Matrices",
        fontsize=16
    )

    save_plot("11_confusion_matrices.png")


def plot_model_comparison(results_df):

    metrics = [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
        "average_precision"
    ]

    melted = results_df.melt(
        id_vars="model",
        value_vars=metrics,
        var_name="metric",
        value_name="score"
    )

    plt.figure(figsize=(14, 7))

    sns.barplot(
        data=melted,
        x="metric",
        y="score",
        hue="model"
    )

    plt.ylim(0, 1)
    plt.xlabel("Evaluation Metric")
    plt.ylabel("Score")
    plt.title("Held-Out Test Model Comparison")
    plt.xticks(rotation=15)
    plt.legend(loc="best")

    save_plot("12_model_comparison.png")


def plot_tuning_improvement(validation_df):

    melted = validation_df.melt(
        id_vars="model",
        value_vars=[
            "baseline_cv_roc_auc",
            "tuned_cv_roc_auc"
        ],
        var_name="experiment",
        value_name="roc_auc"
    )

    plt.figure(figsize=(11, 6))

    ax = sns.barplot(
        data=melted,
        x="model",
        y="roc_auc",
        hue="experiment"
    )

    for container in ax.containers:

        ax.bar_label(
            container,
            fmt="%.4f",
            fontsize=9
        )

    plt.ylim(0, 1)
    plt.xlabel("Model")
    plt.ylabel("Cross-Validation ROC-AUC")
    plt.title("Baseline vs Tuned Performance")

    save_plot("13_tuning_improvement.png")


def save_logistic_coefficients(model):

    classifier = model.named_steps[
        "classifier"
    ]

    coefficients = pd.DataFrame({
        "feature": FEATURES,
        "coefficient": classifier.coef_[0]
    })

    coefficients["absolute_coefficient"] = (
        coefficients["coefficient"].abs()
    )

    coefficients["odds_ratio"] = np.exp(
        coefficients["coefficient"]
    )

    coefficients = coefficients.sort_values(
        "absolute_coefficient",
        ascending=False
    )

    coefficients.to_csv(
        RESULTS_DIR / "logistic_coefficients.csv",
        index=False
    )

    plot_df = coefficients.sort_values(
        "coefficient"
    )

    plt.figure(figsize=(10, 8))

    colors = [
        "#EF4444" if value > 0 else "#2563EB"
        for value in plot_df["coefficient"]
    ]

    plt.barh(
        plot_df["feature"],
        plot_df["coefficient"],
        color=colors
    )

    plt.axvline(
        0,
        color="black",
        linewidth=0.8
    )

    plt.xlabel(
        "Coefficient (standardized features)"
    )

    plt.title(
        "Logistic Regression Interpretability"
    )

    save_plot("14_logistic_coefficients.png")


# =========================================================
# 7. MAIN EXECUTION
# =========================================================

if __name__ == "__main__":

    total_start = time.perf_counter()

    print("=" * 60)
    print("CREDITLENS - MODEL DEVELOPMENT")
    print("=" * 60)

    (
        X_train,
        X_test,
        y_train,
        y_test,
        groups
    ) = load_data()

    trained_models, validation_df = tune_models(
        X_train,
        y_train,
        groups
    )

    best_name = select_best_model(
        trained_models,
        validation_df
    )

    results_df, predictions = evaluate_models(
        trained_models,
        X_test,
        y_test,
        validation_df,
        best_name
    )

    plot_roc_curves(
        y_test,
        predictions
    )

    plot_pr_curves(
        y_test,
        predictions
    )

    plot_confusion_matrices(
        y_test,
        predictions
    )

    plot_model_comparison(results_df)

    plot_tuning_improvement(validation_df)

    save_logistic_coefficients(
        trained_models["Logistic Regression"]
    )

    print("\n" + "=" * 60)
    print("FINAL MODEL COMPARISON")
    print("=" * 60)

    columns = [
        "model",
        "cv_roc_auc",
        "roc_auc",
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "average_precision",
        "brier_score"
    ]

    print(
        results_df[columns].round(5).to_string(
            index=False
        )
    )

    print("\nSelected black-box model:", best_name)

    elapsed = (
        time.perf_counter() - total_start
    )

    print(
        f"\nTotal runtime: "
        f"{elapsed / 60:.2f} minutes"
    )

    print("\nTraining completed successfully!")

    print("Models saved to:", ARTIFACTS_DIR)
    print("Results saved to:", RESULTS_DIR)
    print("Figures saved to:", FIGURES_DIR)
