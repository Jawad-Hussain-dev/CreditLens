
from pathlib import Path

# Project directories
ROOT_DIR = Path(__file__).resolve().parents[1]

RAW_DATA = ROOT_DIR / "data" / "raw" / "credit_default.csv"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"

# Reproducibility
RANDOM_STATE = 42
TEST_SIZE = 0.20

# Rename original UCI columns
COLUMN_MAPPING = {
    "X1": "LIMIT_BAL",
    "X2": "SEX",
    "X3": "EDUCATION",
    "X4": "MARRIAGE",
    "X5": "AGE",
    "X6": "PAY_0",
    "X7": "PAY_2",
    "X8": "PAY_3",
    "X9": "PAY_4",
    "X10": "PAY_5",
    "X11": "PAY_6",
    "X12": "BILL_AMT1",
    "X13": "BILL_AMT2",
    "X14": "BILL_AMT3",
    "X15": "BILL_AMT4",
    "X16": "BILL_AMT5",
    "X17": "BILL_AMT6",
    "X18": "PAY_AMT1",
    "X19": "PAY_AMT2",
    "X20": "PAY_AMT3",
    "X21": "PAY_AMT4",
    "X22": "PAY_AMT5",
    "X23": "PAY_AMT6",
    "Y": "DEFAULT"
}

TARGET = "DEFAULT"

DEMOGRAPHIC_FEATURES = [
    "SEX", "EDUCATION", "MARRIAGE", "AGE"
]

REPAYMENT_FEATURES = [
    "PAY_0", "PAY_2", "PAY_3",
    "PAY_4", "PAY_5", "PAY_6"
]

BILL_FEATURES = [
    f"BILL_AMT{i}" for i in range(1, 7)
]

PAYMENT_FEATURES = [
    f"PAY_AMT{i}" for i in range(1, 7)
]

FEATURES = (
    ["LIMIT_BAL"]
    + REPAYMENT_FEATURES
    + BILL_FEATURES
    + PAYMENT_FEATURES
)

FEATURE_LABELS = {
    "LIMIT_BAL": "Credit limit",
    "PAY_0": "September repayment status",
    "PAY_2": "August repayment status",
    "PAY_3": "July repayment status",
    "PAY_4": "June repayment status",
    "PAY_5": "May repayment status",
    "PAY_6": "April repayment status"
}

MONTHS = [
    "September", "August", "July",
    "June", "May", "April"
]

for i, month in enumerate(MONTHS, start=1):
    FEATURE_LABELS[f"BILL_AMT{i}"] = f"{month} bill amount"
    FEATURE_LABELS[f"PAY_AMT{i}"] = f"{month} payment amount"

# Ensure required directories exist
for directory in [
    PROCESSED_DIR,
    RESULTS_DIR,
    FIGURES_DIR,
    ARTIFACTS_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)
