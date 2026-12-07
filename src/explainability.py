import json
import copy
import joblib
import numpy as np
import pandas as pd
import shap
import cloudpickle

from lime.lime_tabular import LimeTabularExplainer
from sklearn.utils import check_random_state

from config import (
    PROCESSED_DIR,
    ARTIFACTS_DIR,
    FEATURES,
    FEATURE_LABELS,
    TARGET,
    RANDOM_STATE
)

LIME_SAMPLES = 5000
SHAP_BACKGROUND_SIZE = 100
SHAP_MAX_EVALS = 1000

PAY_FEATURES = [
    "PAY_0", "PAY_2", "PAY_3",
    "PAY_4", "PAY_5", "PAY_6"
]


# =====================================================
# 1. CREATE AND SAVE EXPLAINERS
# =====================================================

def create_explainers():

    print("Loading trained model...")

    model = joblib.load(
        ARTIFACTS_DIR / "best_model.joblib"
    )

    train_df = pd.read_csv(
        PROCESSED_DIR / "train.csv"
    )

    X_train = train_df[FEATURES]

    categorical_indices = [
        FEATURES.index(feature)
        for feature in PAY_FEATURES
        if feature in FEATURES
    ]

    print("Creating LIME explainer...")

    lime_explainer = LimeTabularExplainer(
        training_data=X_train.to_numpy(),
        feature_names=FEATURES,
        class_names=[
            "No Default",
            "Default"
        ],
        categorical_features=categorical_indices,
        mode="classification",
        discretize_continuous=True,
        feature_selection="none",
        random_state=RANDOM_STATE
    )

    with open(
        ARTIFACTS_DIR / "lime_explainer.pkl",
        "wb"
    ) as file:
        cloudpickle.dump(lime_explainer, file)

    print("Creating SHAP explainer...")

    background = X_train.sample(
        n=SHAP_BACKGROUND_SIZE,
        random_state=RANDOM_STATE
    )

    shap_explainer = shap.PermutationExplainer(
        model.predict_proba,
        shap.maskers.Independent(background),
        feature_names=FEATURES,
        seed=RANDOM_STATE
    )

    with open(ARTIFACTS_DIR / "shap_explainer.pkl", "wb") as file:
        cloudpickle.dump(shap_explainer, file)

    background.to_csv(
        ARTIFACTS_DIR / "shap_background.csv",
        index=False
    )

    metadata = {
        "explained_class": 1,
        "output_scale": "probability",
        "lime_samples": LIME_SAMPLES,
        "shap_background_size": len(background),
        "shap_method": "Permutation SHAP",
        "shap_max_evals": SHAP_MAX_EVALS,
        "random_state": RANDOM_STATE,
        "features": FEATURES,
        "categorical_features": PAY_FEATURES
    }

    with open(
        ARTIFACTS_DIR / "explainer_info.json",
        "w"
    ) as file:

        json.dump(metadata, file, indent=4)

    print("Explainer artifacts saved successfully!")


# =====================================================
# 2. REUSABLE EXPLANATION ENGINE
# =====================================================

class ExplanationEngine:

    def __init__(self):

        self.model = joblib.load(
            ARTIFACTS_DIR / "best_model.joblib"
        )

        with open(
            ARTIFACTS_DIR / "lime_explainer.pkl",
            "rb"
        ) as file:
            self.lime_explainer = cloudpickle.load(file)

        with open(ARTIFACTS_DIR / "shap_explainer.pkl", "rb") as file:
            self.shap_explainer = cloudpickle.load(file)

        self.features = FEATURES

        self.positive_index = list(
            self.model.classes_
        ).index(1)


    def prepare_input(self, observation):

        if isinstance(observation, pd.Series):

            values = observation[
                self.features
            ].to_numpy(dtype=float)

        elif isinstance(observation, dict):

            values = np.array([
                observation[feature]
                for feature in self.features
            ], dtype=float)

        else:

            values = np.asarray(
                observation,
                dtype=float
            ).reshape(-1)

        if len(values) != len(self.features):

            raise ValueError(
                "Incorrect number of input features."
            )

        if not np.isfinite(values).all():

            raise ValueError(
                "Input contains missing or infinite values."
            )

        return values


    def predict_proba(self, values):

        frame = pd.DataFrame(
            values,
            columns=self.features
        )

        return self.model.predict_proba(frame)


    def predict(self, observation):

        values = self.prepare_input(observation)

        probabilities = self.predict_proba(
            values.reshape(1, -1)
        )[0]

        probability = float(
            probabilities[self.positive_index]
        )

        return {
            "prediction": int(probability >= 0.5),
            "default_probability": probability,
            "no_default_probability": 1 - probability
        }


    # =================================================
    # 3. LIME EXPLANATION
    # =================================================

    def explain_lime(
        self,
        observation,
        seed=RANDOM_STATE
    ):

        values = self.prepare_input(observation)

        # Copy the explainer to avoid changing
        # shared random state between requests.
        explainer = copy.deepcopy(self.lime_explainer)

        rng = check_random_state(seed)

        explainer.random_state = rng
        explainer.base.random_state = rng

        if explainer.discretizer is not None:

            explainer.discretizer.random_state = rng

        explanation = explainer.explain_instance(
            data_row=values,
            predict_fn=self.predict_proba,
            labels=(self.positive_index,),
            num_features=len(self.features),
            num_samples=LIME_SAMPLES
        )

        weights = dict(
            explanation.local_exp[
                self.positive_index
            ]
        )

        conditions = dict(
            explanation.as_list(
                label=self.positive_index
            )
        )

        mapped_conditions = (
            explanation.domain_mapper.map_exp_ids(
                explanation.local_exp[
                    self.positive_index
                ]
            )
        )

        condition_map = {
            feature_id: condition
            for (feature_id, _), (condition, _)
            in zip(
                explanation.local_exp[
                    self.positive_index
                ],
                mapped_conditions
            )
        }

        feature_table = pd.DataFrame({

            "feature": self.features,

            "value": values,

            "importance": [
                float(weights.get(i, 0.0))
                for i in range(len(self.features))
            ],

            "condition": [
                condition_map.get(i, feature)
                for i, feature
                in enumerate(self.features)
            ]
        })

        feature_table["absolute_importance"] = (
            feature_table["importance"].abs()
        )

        feature_table = feature_table.sort_values(
            "absolute_importance",
            ascending=False
        ).reset_index(drop=True)

        black_box_probability = self.predict(
            values
        )["default_probability"]

        surrogate_probability = float(
            np.asarray(
                explanation.local_pred
            ).reshape(-1)[0]
        )

        return {
            "fidelity_r2": float(explanation.score),

            "black_box_prediction":
                black_box_probability,

            "surrogate_prediction":
                surrogate_probability,

            "prediction_error": abs(
                black_box_probability -
                surrogate_probability
            ),

            "intercept": float(
                explanation.intercept[
                    self.positive_index
                ]
            ),

            "features": feature_table,

            "seed": seed,

            "output_scale": "probability"
        }


    # =================================================
    # 4. SHAP EXPLANATION
    # =================================================

    def explain_shap(self, observation):

        values = self.prepare_input(observation)

        frame = pd.DataFrame(
            [values],
            columns=self.features
        )

        explanation = self.shap_explainer(
            frame,
            max_evals=SHAP_MAX_EVALS,
            silent=True
        )

        shap_values = np.asarray(
            explanation.values
        )

        base_values = np.asarray(
            explanation.base_values
        )

        # Handle SHAP versions that return
        # an additional class dimension.
        if shap_values.ndim == 3:

            contributions = shap_values[
                0, :, self.positive_index
            ]

            baseline = float(
                base_values[
                    0, self.positive_index
                ]
            )

        else:

            contributions = shap_values[0]

            baseline = float(
                base_values.reshape(-1)[0]
            )

        reconstructed = float(
            baseline + np.sum(contributions)
        )

        model_output = self.predict(
            values
        )["default_probability"]

        reconstruction_error = abs(
            model_output - reconstructed
        )

        if not np.isfinite(reconstruction_error) or reconstruction_error > 1e-5:
            raise RuntimeError(f"SHAP probability reconstruction failed: {reconstruction_error}")

        feature_table = pd.DataFrame({

            "feature": self.features,

            "value": values,

            "importance": contributions
        })

        feature_table["absolute_importance"] = (
            feature_table["importance"].abs()
        )

        feature_table = feature_table.sort_values(
            "absolute_importance",
            ascending=False
        ).reset_index(drop=True)

        return {
            "baseline": baseline,

            "model_output": model_output,

            "reconstructed_output": reconstructed,

            "reconstruction_error":
                reconstruction_error,

            "features": feature_table,

            "output_scale": "probability"
        }


    # =================================================
    # 5. AGREEMENT BETWEEN LIME AND SHAP
    # =================================================

    def compare_explanations(
        self,
        lime_result,
        shap_result
    ):

        lime_table = lime_result["features"]

        shap_table = shap_result["features"]

        lime_top3 = lime_table.head(3)[
            "feature"
        ].tolist()

        shap_top3 = shap_table.head(3)[
            "feature"
        ].tolist()

        shared = sorted(
            set(lime_top3).intersection(
                shap_top3
            )
        )

        agreement = len(shared) / 3

        lime_weights = lime_table.set_index(
            "feature"
        )["importance"]

        shap_weights = shap_table.set_index(
            "feature"
        )["importance"]

        direction_matches = 0
        comparable_features = 0

        for feature in shared:

            lime_weight = lime_weights[feature]
            shap_weight = shap_weights[feature]

            if (
                abs(lime_weight) < 1e-10
                or abs(shap_weight) < 1e-10
            ):

                continue

            comparable_features += 1

            if np.sign(lime_weight) == np.sign(
                shap_weight
            ):

                direction_matches += 1

        directional_agreement = (

            direction_matches /
            comparable_features

            if comparable_features > 0

            else None
        )

        return {
            "lime_top3": lime_top3,

            "shap_top3": shap_top3,

            "shared_features": shared,

            "top3_agreement": agreement,

            "directional_agreement":
                directional_agreement,

            "direction_matches":
                direction_matches,

            "comparable_features":
                comparable_features
        }


    # =================================================
    # 6. PLAIN-LANGUAGE INTERPRETATION
    # =================================================

    def interpret(
        self,
        prediction,
        lime_result,
        shap_result,
        agreement
    ):

        probability = prediction[
            "default_probability"
        ]

        table = shap_result["features"]

        increasing = table[
            table["importance"] > 0
        ].head(3)

        decreasing = table[
            table["importance"] < 0
        ].head(3)

        messages = [

            f"The model estimates a "
            f"{probability:.1%} probability "
            f"of credit card default."
        ]

        if not increasing.empty:

            names = ", ".join(
                FEATURE_LABELS.get(f, f)
                for f in increasing["feature"].tolist()
            )

            messages.append(
                f"The main factors increasing "
                f"the estimated risk are {names}."
            )

        if not decreasing.empty:

            names = ", ".join(
                FEATURE_LABELS.get(f, f)
                for f in decreasing["feature"].tolist()
            )

            messages.append(
                f"The main factors reducing "
                f"the estimated risk are {names}."
            )

        messages.append(
            f"LIME and SHAP share "
            f"{len(agreement['shared_features'])} "
            f"of their three most important features."
        )

        if lime_result["fidelity_r2"] < 0.5:

            messages.append(
                "The LIME explanation has low "
                "local fidelity and should be "
                "interpreted cautiously."
            )

        messages.append(
            "These explanations describe model "
            "behavior, not causal relationships. "
            "The model is an educational prototype "
            "and should not be used for real "
            "credit approval decisions."
        )

        return " ".join(messages)


    # =================================================
    # 7. COMPLETE EXPLANATION PIPELINE
    # =================================================

    def explain(
        self,
        observation,
        seed=RANDOM_STATE
    ):

        prediction = self.predict(observation)

        lime_result = self.explain_lime(
            observation,
            seed=seed
        )

        shap_result = self.explain_shap(
            observation
        )

        agreement = self.compare_explanations(
            lime_result,
            shap_result
        )

        interpretation = self.interpret(
            prediction,
            lime_result,
            shap_result,
            agreement
        )

        return {
            "prediction": prediction,
            "lime": lime_result,
            "shap": shap_result,
            "agreement": agreement,
            "interpretation": interpretation
        }


# =====================================================
# 8. TEST THE PIPELINE
# =====================================================

if __name__ == "__main__":

    print("=" * 60)
    print("CREDITLENS - EXPLAINABILITY")
    print("=" * 60)

    create_explainers()

    engine = ExplanationEngine()

    test_df = pd.read_csv(
        PROCESSED_DIR / "test.csv"
    )

    observation = test_df.iloc[0][FEATURES]

    result = engine.explain(observation)

    print("\nPREDICTION")
    print(result["prediction"])

    print("\nLIME DIAGNOSTICS")

    for key, value in result["lime"].items():

        if key != "features":
            print(f"{key}: {value}")

    print("\nLIME TOP FEATURES")

    print(
        result["lime"]["features"]
        .head(10)
        .to_string(index=False)
    )

    print("\nSHAP DIAGNOSTICS")

    for key, value in result["shap"].items():

        if key != "features":
            print(f"{key}: {value}")

    print("\nSHAP TOP FEATURES")

    print(
        result["shap"]["features"]
        .head(10)
        .to_string(index=False)
    )

    print("\nEXPLANATION AGREEMENT")

    print(
        json.dumps(
            result["agreement"],
            indent=4
        )
    )

    print("\nPLAIN-LANGUAGE INTERPRETATION")

    print(result["interpretation"])

    error = result["shap"][
        "reconstruction_error"
    ]

    if error > 1e-5:

        print(
            "\nWARNING: Investigate SHAP "
            "reconstruction error."
        )

    else:

        print(
            "\nSHAP reconstruction check passed."
        )

    print("\nExplainability pipeline completed!")
