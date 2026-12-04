
import json
import time
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from config import (
    PROCESSED_DIR,
    RESULTS_DIR,
    FIGURES_DIR,
    FEATURES,
    TARGET,
    RANDOM_STATE
)

from explainability import ExplanationEngine


N_OBSERVATIONS = 50
SEEDS = [42, 123, 2026, 7, 99]

CASE_DIR = RESULTS_DIR / "case_studies"
CASE_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


# =====================================================
# 1. EVALUATE RANDOM TEST OBSERVATIONS
# =====================================================

def evaluate_observations(engine, test_df):

    sampled = test_df.sample(
        n=N_OBSERVATIONS,
        random_state=RANDOM_STATE
    )

    records = []
    feature_records = []
    start = time.time()

    for i, (index, row) in enumerate(
        sampled.iterrows(), start=1
    ):

        observation = row[FEATURES]

        result = engine.explain(
            observation,
            seed=RANDOM_STATE
        )

        prediction = result["prediction"]
        lime = result["lime"]
        shap = result["shap"]
        agreement = result["agreement"]

        records.append({
            "sample_number": i,
            "test_index": int(index),
            "actual_class": int(row[TARGET]),
            "predicted_class": prediction["prediction"],
            "default_probability":
                prediction["default_probability"],
            "lime_r2": lime["fidelity_r2"],
            "lime_black_box_prediction":
                lime["black_box_prediction"],
            "lime_surrogate_prediction":
                lime["surrogate_prediction"],
            "lime_prediction_error":
                lime["prediction_error"],
            "shap_baseline": shap["baseline"],
            "shap_reconstructed_output":
                shap["reconstructed_output"],
            "shap_reconstruction_error":
                shap["reconstruction_error"],
            "top3_agreement":
                agreement["top3_agreement"],
            "directional_agreement":
                agreement["directional_agreement"],
            "direction_matches":
                agreement["direction_matches"],
            "comparable_features":
                agreement["comparable_features"],
            "lime_top3":
                ", ".join(agreement["lime_top3"]),
            "shap_top3":
                ", ".join(agreement["shap_top3"]),
            "shared_features":
                ", ".join(agreement["shared_features"]),
            "interpretation": result["interpretation"]
        })

        for method in ["lime", "shap"]:

            table = result[method]["features"].copy()

            table["sample_number"] = i
            table["test_index"] = int(index)
            table["method"] = method

            feature_records.append(table)

        print(
            f"[{i:02d}/{N_OBSERVATIONS}] "
            f"Probability={prediction['default_probability']:.4f} | "
            f"LIME R2={lime['fidelity_r2']:.4f} | "
            f"SHAP error={shap['reconstruction_error']:.2e} | "
            f"Agreement={agreement['top3_agreement']:.2%}",
            flush=True
        )

        # Save progress after every observation.
        pd.DataFrame(records).to_csv(
            RESULTS_DIR / "explanation_evaluation_50.csv",
            index=False
        )

        pd.concat(
            feature_records,
            ignore_index=True
        ).to_csv(
            RESULTS_DIR / "explanation_feature_values.csv",
            index=False
        )

    evaluation = pd.DataFrame(records)

    features = pd.concat(
        feature_records,
        ignore_index=True
    )

    evaluation.head(30).to_csv(
        RESULTS_DIR / "explanation_evaluation_30.csv",
        index=False
    )

    elapsed = time.time() - start

    print(
        f"\nEvaluation time: {elapsed / 60:.2f} minutes"
    )

    return evaluation, features


# =====================================================
# 2. SUMMARY STATISTICS
# =====================================================

def summarize_results(evaluation, filename):

    metrics = [
        "lime_r2",
        "lime_prediction_error",
        "shap_reconstruction_error",
        "top3_agreement",
        "directional_agreement"
    ]

    summary = evaluation[metrics].describe().T

    summary["median"] = evaluation[metrics].median()

    summary = summary[
        [
            "count",
            "mean",
            "median",
            "std",
            "min",
            "25%",
            "75%",
            "max"
        ]
    ]

    summary.to_csv(RESULTS_DIR / filename)

    print("\nSUMMARY STATISTICS")
    print(summary.to_string())

    return summary


def additional_statistics(evaluation):

    comparable = evaluation[
        evaluation["comparable_features"] > 0
    ]

    total_comparable = int(
        evaluation["comparable_features"].sum()
    )

    total_matches = int(
        evaluation["direction_matches"].sum()
    )

    statistics = {
        "observations": len(evaluation),

        "mean_lime_r2":
            float(evaluation["lime_r2"].mean()),

        "median_lime_r2":
            float(evaluation["lime_r2"].median()),

        "lime_r2_below_0_5":
            int((evaluation["lime_r2"] < 0.5).sum()),

        "lime_r2_at_least_0_7":
            int((evaluation["lime_r2"] >= 0.7).sum()),

        "mean_lime_prediction_error":
            float(
                evaluation["lime_prediction_error"].mean()
            ),

        "mean_shap_reconstruction_error":
            float(
                evaluation["shap_reconstruction_error"].mean()
            ),

        "maximum_shap_reconstruction_error":
            float(
                evaluation["shap_reconstruction_error"].max()
            ),

        "shap_reconstruction_passes":
            int(
                (
                    evaluation["shap_reconstruction_error"]
                    <= 1e-5
                ).sum()
            ),

        "mean_top3_agreement":
            float(evaluation["top3_agreement"].mean()),

        "perfect_top3_agreement":
            int((evaluation["top3_agreement"] == 1).sum()),

        "zero_top3_agreement":
            int((evaluation["top3_agreement"] == 0).sum()),

        "observations_with_comparable_directions":
            len(comparable),

        "mean_directional_agreement":
            float(comparable["directional_agreement"].mean())
            if len(comparable) else None,

        "pooled_directional_agreement":
            total_matches / total_comparable
            if total_comparable else None
    }

    return statistics


# =====================================================
# 3. SELECT THREE REPRESENTATIVE CASE STUDIES
# =====================================================

def select_case_studies(evaluation, feature_values, test_df):

    # Prefer strong agreement and high local fidelity.
    candidates = evaluation[
        (evaluation["lime_r2"] >= 0.7)
        & (evaluation["top3_agreement"] >= 2 / 3)
    ]

    if candidates.empty:
        candidates = evaluation

    high_case = candidates.sort_values(
        ["top3_agreement", "lime_r2"],
        ascending=[False, False]
    ).iloc[0]

    remaining = evaluation[
        evaluation["sample_number"]
        != high_case["sample_number"]
    ]

    low_case = remaining.sort_values(
        "lime_r2",
        ascending=True
    ).iloc[0]

    remaining = remaining[
        remaining["sample_number"]
        != low_case["sample_number"]
    ]

    disagreement_case = remaining.sort_values(
        ["top3_agreement", "lime_r2"],
        ascending=[True, False]
    ).iloc[0]

    cases = {
        "high_fidelity_agreement": high_case,
        "low_fidelity": low_case,
        "explanation_disagreement": disagreement_case
    }

    case_records = []

    for name, case in cases.items():

        record = case.to_dict()
        record["case_type"] = name
        case_records.append(record)

        sample_number = int(case["sample_number"])
        test_index = int(case["test_index"])

        case_features = feature_values[
            feature_values["sample_number"] == sample_number
        ]

        case_features.to_csv(
            CASE_DIR / f"{name}_features.csv",
            index=False
        )

        test_df.loc[[test_index]].to_csv(
            CASE_DIR / f"{name}_observation.csv",
            index=False
        )

        print(f"\nCASE STUDY: {name}")
        print(f"Test index: {test_index}")
        print(f"LIME R2: {case['lime_r2']:.6f}")
        print(f"Top-3 agreement: {case['top3_agreement']:.2%}")
        print(f"LIME features: {case['lime_top3']}")
        print(f"SHAP features: {case['shap_top3']}")
        print(case["interpretation"])

        plot_case_study(case_features, name)

    pd.DataFrame(case_records).to_csv(
        CASE_DIR / "selected_cases.csv",
        index=False
    )

    return cases


def plot_case_study(feature_values, name):

    for method in ["lime", "shap"]:

        table = feature_values[
            feature_values["method"] == method
        ].nlargest(
            10,
            "absolute_importance"
        ).sort_values("absolute_importance")

        colors = [
            "#dc2626" if value > 0 else "#2563eb"
            for value in table["importance"]
        ]

        plt.figure(figsize=(10, 6))

        plt.barh(
            table["feature"],
            table["importance"],
            color=colors
        )

        plt.axvline(0, color="black", linewidth=0.8)

        plt.title(
            f"{method.upper()} - "
            f"{name.replace('_', ' ').title()}"
        )

        plt.xlabel(
            "Local surrogate coefficient"
            if method == "lime"
            else "Contribution to default probability"
        )

        plt.tight_layout()

        plt.savefig(
            CASE_DIR / f"{name}_{method}.png",
            dpi=200,
            bbox_inches="tight"
        )

        plt.close()


# =====================================================
# 4. FIVE-SEED LIME STABILITY EXPERIMENT
# =====================================================

def evaluate_stability(engine, test_df, test_index):

    observation = test_df.loc[test_index, FEATURES]

    # Keep SHAP fixed while varying the LIME seed.
    shap_result = engine.explain_shap(observation)

    records = []
    feature_records = []
    top3_sets = {}

    for seed in SEEDS:

        lime_result = engine.explain_lime(
            observation,
            seed=seed
        )

        agreement = engine.compare_explanations(
            lime_result,
            shap_result
        )

        top3 = lime_result["features"].head(3)[
            "feature"
        ].tolist()

        top3_sets[seed] = set(top3)

        records.append({
            "test_index": int(test_index),
            "seed": seed,
            "lime_r2": lime_result["fidelity_r2"],
            "black_box_prediction":
                lime_result["black_box_prediction"],
            "surrogate_prediction":
                lime_result["surrogate_prediction"],
            "prediction_error":
                lime_result["prediction_error"],
            "top3_features": ", ".join(top3),
            "agreement_with_shap":
                agreement["top3_agreement"],
            "directional_agreement_with_shap":
                agreement["directional_agreement"]
        })

        table = lime_result["features"].copy()
        table["seed"] = seed
        feature_records.append(table)

        print(
            f"Seed {seed}: "
            f"R2={lime_result['fidelity_r2']:.6f} | "
            f"Top-3={top3}"
        )

    stability = pd.DataFrame(records)

    stability.to_csv(
        RESULTS_DIR / "lime_seed_stability.csv",
        index=False
    )

    feature_stability = pd.concat(
        feature_records,
        ignore_index=True
    )

    feature_stability.to_csv(
        RESULTS_DIR / "lime_seed_feature_values.csv",
        index=False
    )

    pairwise_records = []

    for seed_a, seed_b in combinations(SEEDS, 2):

        a = top3_sets[seed_a]
        b = top3_sets[seed_b]

        pairwise_records.append({
            "seed_a": seed_a,
            "seed_b": seed_b,
            "top3_overlap": len(a & b) / 3,
            "jaccard_similarity":
                len(a & b) / len(a | b)
        })

    pairwise = pd.DataFrame(pairwise_records)

    pairwise.to_csv(
        RESULTS_DIR / "lime_pairwise_seed_agreement.csv",
        index=False
    )

    weights = feature_stability.pivot(
        index="feature",
        columns="seed",
        values="importance"
    )

    weight_summary = pd.DataFrame({
        "mean_importance": weights.mean(axis=1),
        "std_importance": weights.std(axis=1),
        "minimum_importance": weights.min(axis=1),
        "maximum_importance": weights.max(axis=1)
    })

    weight_summary.to_csv(
        RESULTS_DIR / "lime_feature_stability_summary.csv"
    )

    stability_summary = {
        "test_index": int(test_index),
        "seeds": SEEDS,
        "mean_r2": float(stability["lime_r2"].mean()),
        "std_r2": float(stability["lime_r2"].std()),
        "min_r2": float(stability["lime_r2"].min()),
        "max_r2": float(stability["lime_r2"].max()),
        "mean_prediction_error":
            float(stability["prediction_error"].mean()),
        "mean_pairwise_top3_overlap":
            float(pairwise["top3_overlap"].mean()),
        "mean_pairwise_jaccard":
            float(pairwise["jaccard_similarity"].mean())
    }

    with open(
        RESULTS_DIR / "lime_stability_summary.json",
        "w"
    ) as file:
        json.dump(stability_summary, file, indent=4)

    print("\nSTABILITY SUMMARY")
    print(json.dumps(stability_summary, indent=4))

    return stability, weights


# =====================================================
# 5. GENERATE EVALUATION GRAPHS
# =====================================================

def save_plot(filename):

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / filename,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()


def plot_evaluation(evaluation):

    # LIME fidelity distribution
    plt.figure(figsize=(9, 5))

    sns.histplot(
        evaluation["lime_r2"],
        bins=12,
        kde=True,
        color="#2563eb"
    )

    plt.axvline(
        evaluation["lime_r2"].mean(),
        color="red",
        linestyle="--",
        label="Mean R2"
    )

    plt.xlabel("Weighted local R2")
    plt.title("Distribution of LIME Local Fidelity")
    plt.legend()

    save_plot("15_lime_fidelity_distribution.png")

    # LIME surrogate prediction error
    plt.figure(figsize=(9, 5))

    sns.histplot(
        evaluation["lime_prediction_error"],
        bins=12,
        color="#7c3aed"
    )

    plt.xlabel("Absolute probability error")
    plt.title("LIME Surrogate Prediction Error")

    save_plot("16_lime_prediction_error.png")

    # Black-box versus surrogate predictions
    plt.figure(figsize=(7, 7))

    plt.scatter(
        evaluation["lime_black_box_prediction"],
        evaluation["lime_surrogate_prediction"],
        alpha=0.75
    )

    lower = min(
        0,
        evaluation["lime_surrogate_prediction"].min()
    )

    upper = max(
        1,
        evaluation["lime_surrogate_prediction"].max()
    )

    plt.plot(
        [lower, upper],
        [lower, upper],
        "r--",
        label="Perfect agreement"
    )

    plt.xlabel("XGBoost probability")
    plt.ylabel("LIME surrogate output")
    plt.title("Black-Box vs LIME Predictions")
    plt.legend()

    save_plot("17_lime_prediction_comparison.png")

    # SHAP reconstruction errors
    plt.figure(figsize=(10, 5))

    plt.scatter(
        evaluation["sample_number"],
        evaluation["shap_reconstruction_error"],
        color="#059669"
    )

    plt.xlabel("Observation")
    plt.ylabel("Absolute reconstruction error")
    plt.title("SHAP Reconstruction Accuracy")

    save_plot("18_shap_reconstruction_error.png")

    # Top-3 agreement distribution
    counts = (
        evaluation["top3_agreement"]
        .mul(3)
        .round()
        .astype(int)
        .value_counts()
        .reindex([0, 1, 2, 3], fill_value=0)
    )

    plt.figure(figsize=(8, 5))

    bars = plt.bar(
        ["0/3", "1/3", "2/3", "3/3"],
        counts.values,
        color="#2563eb"
    )

    plt.bar_label(bars)
    plt.xlabel("Shared top-3 features")
    plt.ylabel("Number of observations")
    plt.title("LIME and SHAP Feature Agreement")

    save_plot("19_top3_agreement.png")

    # Directional agreement distribution
    valid = evaluation["directional_agreement"].dropna()

    plt.figure(figsize=(8, 5))

    if not valid.empty:

        counts = valid.value_counts().sort_index()

        bars = plt.bar(
            [f"{v:.0%}" for v in counts.index],
            counts.values,
            color="#059669"
        )

        plt.bar_label(bars)

    else:

        plt.text(
            0.5, 0.5,
            "No comparable shared features",
            ha="center"
        )

    plt.xlabel("Directional agreement")
    plt.ylabel("Number of observations")
    plt.title("LIME and SHAP Directional Agreement")

    save_plot("20_directional_agreement.png")

    # Fidelity versus agreement
    plt.figure(figsize=(9, 5))

    sns.scatterplot(
        data=evaluation,
        x="lime_r2",
        y="top3_agreement",
        hue="default_probability",
        palette="viridis",
        s=75
    )

    plt.yticks(
        [0, 1/3, 2/3, 1],
        ["0%", "33%", "67%", "100%"]
    )

    plt.xlabel("LIME weighted R2")
    plt.ylabel("Top-3 agreement")
    plt.title("Relationship Between Fidelity and Agreement")

    save_plot("21_fidelity_vs_agreement.png")


def plot_stability(stability, weights):

    plt.figure(figsize=(9, 5))

    plt.bar(
        stability["seed"].astype(str),
        stability["lime_r2"],
        color="#7c3aed"
    )

    plt.xlabel("Random seed")
    plt.ylabel("Weighted local R2")
    plt.title("LIME Fidelity Across Five Random Seeds")

    save_plot("22_lime_seed_fidelity.png")

    plt.figure(figsize=(9, 9))

    sns.heatmap(
        weights,
        cmap="RdBu_r",
        center=0,
        annot=True,
        fmt=".3f"
    )

    plt.xlabel("Random seed")
    plt.ylabel("Feature")
    plt.title("LIME Feature Weight Stability")

    save_plot("23_lime_seed_feature_heatmap.png")


# =====================================================
# 6. MAIN PROGRAM
# =====================================================

def main():

    start = time.time()

    print("=" * 65)
    print("CREDITLENS - EXPLAINABILITY EVALUATION")
    print("=" * 65)

    print("\nLoading saved model and explainers...")

    engine = ExplanationEngine()

    test_df = pd.read_csv(
        PROCESSED_DIR / "test.csv"
    )

    if len(test_df) < N_OBSERVATIONS:
        raise ValueError("Insufficient test observations.")

    print(f"Test observations: {len(test_df)}")
    print(f"Selected observations: {N_OBSERVATIONS}")

    print("\n1. EVALUATING OBSERVATIONS")

    evaluation, feature_values = evaluate_observations(
        engine,
        test_df
    )

    print("\n2. GENERATING SUMMARY STATISTICS")

    summarize_results(
        evaluation,
        "explanation_summary_50.csv"
    )

    summarize_results(
        evaluation.head(30),
        "explanation_summary_30.csv"
    )

    statistics = {
        "evaluation_50":
            additional_statistics(evaluation),
        "evaluation_30":
            additional_statistics(evaluation.head(30))
    }

    with open(
        RESULTS_DIR / "explanation_statistics.json",
        "w"
    ) as file:
        json.dump(statistics, file, indent=4)

    print(json.dumps(statistics, indent=4))

    print("\n3. SELECTING CASE STUDIES")

    cases = select_case_studies(
        evaluation,
        feature_values,
        test_df
    )

    print("\n4. RUNNING FIVE-SEED STABILITY EXPERIMENT")

    # Select the first randomly sampled observation.
    # This avoids cherry-picking a particularly stable case.
    stability_index = int(
        evaluation.iloc[0]["test_index"]
    )

    stability, weights = evaluate_stability(
        engine,
        test_df,
        stability_index
    )

    print("\n5. GENERATING VISUALIZATIONS")

    plot_evaluation(evaluation)
    plot_stability(stability, weights)

    elapsed = time.time() - start

    print("\n" + "=" * 65)
    print("EXPLAINABILITY EVALUATION COMPLETED")
    print("=" * 65)

    print(f"Observations evaluated: {len(evaluation)}")
    print(f"Case studies generated: {len(cases)}")
    print(f"Random seeds evaluated: {len(SEEDS)}")
    print(f"Total runtime: {elapsed / 60:.2f} minutes")
    print(f"Results saved in: {RESULTS_DIR}")
    print(f"Figures saved in: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
