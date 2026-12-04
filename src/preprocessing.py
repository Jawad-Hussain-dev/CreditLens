
import json
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split

from src.config import (
    RAW_DATA,
    PROCESSED_DIR,
    RESULTS_DIR,
    ARTIFACTS_DIR,
    COLUMN_MAPPING,
    FEATURES,
    FEATURE_LABELS,
    REPAYMENT_FEATURES,
    PAYMENT_FEATURES,
    TARGET,
    RANDOM_STATE,
    TEST_SIZE
)


def load_and_clean_data():

    print("=" * 60)
    print("CREDITLENS - DATA PREPROCESSING")
    print("=" * 60)

    df = pd.read_csv(RAW_DATA)

    print("\nOriginal dataset shape:", df.shape)

    df = df.rename(columns=COLUMN_MAPPING)

    # Verify all required columns exist
    required_columns = FEATURES + [TARGET]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    print("\nMissing values:", df.isnull().sum().sum())

    # Validate target
    if not df[TARGET].isin([0, 1]).all():
        raise ValueError("Invalid target values found.")

    # Select original financial features
    df = df[required_columns].copy()

    # Convert all selected columns to numeric
    for col in required_columns:
        df[col] = pd.to_numeric(
            df[col],
            errors="raise"
        )

    if not np.isfinite(df.to_numpy()).all():
        raise ValueError("Non-finite values found.")

    # Validate credit limits
    if (df["LIMIT_BAL"] <= 0).any():
        raise ValueError("Invalid credit limits found.")

    # Validate repayment status codes
    for col in REPAYMENT_FEATURES:
        if not df[col].between(-2, 9).all():
            raise ValueError(
                f"Unexpected repayment status in {col}"
            )

    # Payment amounts must be non-negative
    for col in PAYMENT_FEATURES:
        if (df[col] < 0).any():
            raise ValueError(
                f"Negative payment amount in {col}"
            )

    # Negative bill amounts are retained because
    # they can represent a credit balance.

    print("\nSelected financial features:", len(FEATURES))

    # Audit identical feature profiles
    duplicate_count = int(
        df.duplicated(subset=FEATURES).sum()
    )

    exact_duplicate_count = int(
        df.duplicated().sum()
    )

    print(
        "Repeated financial profiles:",
        duplicate_count
    )

    print(
        "Identical feature and target records:",
        exact_duplicate_count
    )

    # Keep repeated profiles because they may belong
    # to different customers. Group identical profiles
    # together to prevent overlap across splits.

    df.to_csv(
        PROCESSED_DIR / "cleaned_data.csv",
        index=False
    )

    return df


def split_data(df):

    # Assign the same group to identical input profiles
    groups = pd.util.hash_pandas_object(
        df[FEATURES],
        index=False
    )

    group_table = pd.DataFrame({
        "group": groups,
        "target": df[TARGET]
    })

    # Stratify groups by majority target
    group_targets = (
        group_table.groupby("group")["target"]
        .mean()
        .ge(0.5)
        .astype(int)
    )

    train_groups, test_groups = train_test_split(
        group_targets.index.to_numpy(),
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=group_targets.to_numpy()
    )

    train_mask = groups.isin(train_groups)
    test_mask = groups.isin(test_groups)

    train_df = df.loc[train_mask].reset_index(drop=True)
    test_df = df.loc[test_mask].reset_index(drop=True)

    assert len(train_df) + len(test_df) == len(df)

    assert not set(train_groups).intersection(test_groups)

    train_df.to_csv(
        PROCESSED_DIR / "train.csv",
        index=False
    )

    test_df.to_csv(
        PROCESSED_DIR / "test.csv",
        index=False
    )

    print("\nTraining set shape:", train_df.shape)
    print("Test set shape:", test_df.shape)

    print("\nTraining target distribution:")
    print(train_df[TARGET].value_counts(normalize=True))

    print("\nTest target distribution:")
    print(test_df[TARGET].value_counts(normalize=True))

    return train_df, test_df


def save_metadata(df, train_df, test_df):

    metadata = {
        "dataset_rows": int(len(df)),
        "number_of_features": len(FEATURES),
        "features": FEATURES,
        "feature_labels": FEATURE_LABELS,
        "target": TARGET,
        "random_state": RANDOM_STATE,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_default_rate": float(
            train_df[TARGET].mean()
        ),
        "test_default_rate": float(
            test_df[TARGET].mean()
        ),
        "feature_statistics": {}
    }

    # All inference-related statistics come from
    # training data only.
    for feature in FEATURES:

        values = train_df[feature]

        metadata["feature_statistics"][feature] = {
            "min": float(values.min()),
            "max": float(values.max()),
            "mean": float(values.mean()),
            "median": float(values.median()),
            "std": float(values.std())
        }

    with open(
        ARTIFACTS_DIR / "feature_metadata.json",
        "w"
    ) as file:
        json.dump(metadata, file, indent=4)

    summary = {
        "total_observations": int(len(df)),
        "input_features": len(FEATURES),
        "missing_values": int(
            df.isnull().sum().sum()
        ),
        "repeated_financial_profiles": int(
            df.duplicated(subset=FEATURES).sum()
        ),
        "exact_duplicate_records": int(
            df.duplicated().sum()
        ),
        "training_observations": int(len(train_df)),
        "test_observations": int(len(test_df)),
        "default_rate": float(df[TARGET].mean())
    }

    with open(
        RESULTS_DIR / "dataset_summary.json",
        "w"
    ) as file:
        json.dump(summary, file, indent=4)


if __name__ == "__main__":

    df = load_and_clean_data()

    train_df, test_df = split_data(df)

    save_metadata(df, train_df, test_df)

    print("\nPreprocessing completed successfully!")
    print("Processed datasets saved.")
    print("Feature metadata saved.")
