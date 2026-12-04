from pathlib import Path
import pandas as pd
from ucimlrepo import fetch_ucirepo

print("Downloading dataset...")

dataset = fetch_ucirepo(id=350)

X = dataset.data.features
y = dataset.data.targets

df = pd.concat([X, y], axis=1)

output = Path("data/raw/credit_default.csv")
output.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(output, index=False)

print("\nDataset downloaded successfully!")

print("\nDataset shape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nMissing values:")
print(df.isnull().sum())

print("\nTarget distribution:")
print(y.value_counts())

print("\nFirst five rows:")
print(df.head())

print("\nDataset saved at:", output)