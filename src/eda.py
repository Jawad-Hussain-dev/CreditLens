
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

from config import (
    PROCESSED_DIR,
    FIGURES_DIR,
    RESULTS_DIR,
    FEATURES,
    REPAYMENT_FEATURES,
    BILL_FEATURES,
    PAYMENT_FEATURES,
    TARGET
)

sns.set_theme(style="whitegrid")

COLORS = ["#2563EB", "#EF4444"]


def save_plot(filename):

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved:", filename)


def target_distribution(df):

    counts = df[TARGET].value_counts().sort_index()

    plt.figure(figsize=(8, 5))

    ax = sns.barplot(
        x=["No Default", "Default"],
        y=counts.values,
        hue=["No Default", "Default"],
        palette=COLORS,
        legend=False
    )

    for container in ax.containers:
        ax.bar_label(container)

    plt.title("Credit Card Default Distribution")
    plt.ylabel("Number of Customers")
    plt.xlabel("Outcome")

    save_plot("01_target_distribution.png")


def correlation_heatmap(df):

    plt.figure(figsize=(16, 12))

    corr = df[FEATURES + [TARGET]].corr()

    sns.heatmap(
        corr,
        cmap="coolwarm",
        center=0,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 7},
        square=True
    )

    plt.title("Financial Feature Correlation Matrix")

    save_plot("02_correlation_heatmap.png")

    corr.to_csv(
        RESULTS_DIR / "correlation_matrix.csv"
    )


def credit_limit_distribution(df):

    plt.figure(figsize=(10, 6))

    sns.histplot(
        data=df,
        x="LIMIT_BAL",
        hue=TARGET,
        bins=35,
        palette=COLORS,
        element="step",
        stat="density",
        common_norm=False
    )

    plt.title("Credit Limit by Default Status")
    plt.xlabel("Credit Limit (NT$)")
    plt.ylabel("Density")

    save_plot("03_credit_limit_distribution.png")


def repayment_default_rate(df):

    rates = (
        df.groupby("PAY_0")[TARGET]
        .agg(["mean", "count"])
        .reset_index()
    )

    rates["default_rate"] = rates["mean"] * 100

    plt.figure(figsize=(11, 6))

    ax = sns.barplot(
        data=rates,
        x="PAY_0",
        y="default_rate",
        color="#2563EB"
    )

    for container in ax.containers:
        ax.bar_label(
            container,
            fmt="%.1f%%",
            fontsize=9
        )

    plt.title(
        "Default Rate by Latest Repayment Status"
    )

    plt.xlabel("September Repayment Status")
    plt.ylabel("Default Rate (%)")
    plt.ylim(0, 110)

    save_plot("04_repayment_default_rate.png")

    rates.to_csv(
        RESULTS_DIR / "repayment_default_rates.csv",
        index=False
    )


def monthly_bill_analysis(df):

    bill_summary = df.groupby(TARGET)[BILL_FEATURES].median()

    plt.figure(figsize=(11, 6))

    months = [
        "September", "August", "July",
        "June", "May", "April"
    ]

    for target, label, color in [
        (0, "No Default", COLORS[0]),
        (1, "Default", COLORS[1])
    ]:

        plt.plot(
            months,
            bill_summary.loc[target].values,
            marker="o",
            linewidth=2,
            label=label,
            color=color
        )

    plt.title("Median Monthly Bill Amount")
    plt.xlabel("Month")
    plt.ylabel("Bill Amount (NT$)")
    plt.legend()

    save_plot("05_monthly_bill_analysis.png")


def monthly_payment_analysis(df):

    payment_summary = (
        df.groupby(TARGET)[PAYMENT_FEATURES].median()
    )

    plt.figure(figsize=(11, 6))

    months = [
        "September", "August", "July",
        "June", "May", "April"
    ]

    for target, label, color in [
        (0, "No Default", COLORS[0]),
        (1, "Default", COLORS[1])
    ]:

        plt.plot(
            months,
            payment_summary.loc[target].values,
            marker="o",
            linewidth=2,
            label=label,
            color=color
        )

    plt.title("Median Monthly Payment Amount")
    plt.xlabel("Month")
    plt.ylabel("Payment Amount (NT$)")
    plt.legend()

    save_plot("06_monthly_payment_analysis.png")


def feature_target_correlation(df):

    correlations = (
        df[FEATURES + [TARGET]]
        .corr()[TARGET]
        .drop(TARGET)
        .sort_values()
    )

    plt.figure(figsize=(10, 9))

    colors = [
        "#EF4444" if value > 0 else "#2563EB"
        for value in correlations
    ]

    plt.barh(
        correlations.index,
        correlations.values,
        color=colors
    )

    plt.axvline(0, color="black", linewidth=0.8)

    plt.title("Feature Correlation with Default")
    plt.xlabel("Pearson Correlation")

    save_plot("07_feature_target_correlation.png")

    correlations.to_csv(
        RESULTS_DIR / "feature_target_correlation.csv"
    )

    print("\nTop correlations with target:")
    print(
        correlations.reindex(
            correlations.abs()
            .sort_values(ascending=False)
            .index
        ).head(10)
    )


def repayment_status_distribution(df):

    fig, axes = plt.subplots(
        2, 3,
        figsize=(16, 9)
    )

    for ax, feature in zip(
        axes.flatten(),
        REPAYMENT_FEATURES
    ):

        sns.countplot(
            data=df,
            x=feature,
            hue=TARGET,
            palette=COLORS,
            ax=ax
        )

        ax.set_title(feature)
        ax.set_xlabel("Repayment Status")
        ax.set_ylabel("Count")

    fig.suptitle(
        "Six-Month Repayment Status Distribution",
        fontsize=16
    )

    save_plot("08_repayment_status_distribution.png")


def statistical_summary(df):

    df.describe().transpose().to_csv(
        RESULTS_DIR / "descriptive_statistics.csv"
    )

    summary = []

    for feature in FEATURES:

        q1 = df[feature].quantile(0.25)
        q3 = df[feature].quantile(0.75)
        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        outliers = (
            (df[feature] < lower)
            | (df[feature] > upper)
        ).sum()

        summary.append({
            "feature": feature,
            "min": df[feature].min(),
            "max": df[feature].max(),
            "mean": df[feature].mean(),
            "median": df[feature].median(),
            "std": df[feature].std(),
            "iqr_outlier_count": outliers,
            "iqr_outlier_percentage": (
                outliers / len(df) * 100
            )
        })

    pd.DataFrame(summary).to_csv(
        RESULTS_DIR / "feature_analysis.csv",
        index=False
    )


if __name__ == "__main__":

    print("=" * 60)
    print("CREDITLENS - EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    # Use training data only for exploratory analysis.
    df = pd.read_csv(PROCESSED_DIR / "train.csv")

    print("\nTraining dataset shape:", df.shape)

    target_distribution(df)

    correlation_heatmap(df)

    credit_limit_distribution(df)

    repayment_default_rate(df)

    monthly_bill_analysis(df)

    monthly_payment_analysis(df)

    feature_target_correlation(df)

    repayment_status_distribution(df)

    statistical_summary(df)

    print("\nEDA completed successfully!")
    print("Figures saved to:", FIGURES_DIR)
    print("Statistics saved to:", RESULTS_DIR)
