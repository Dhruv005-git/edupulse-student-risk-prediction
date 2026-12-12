
from pathlib import Path

import pandas as pd

# Locate the dataset relative to this script.
DATA_PATH = Path(__file__).parent / "data" / "student-por.csv"

# The UCI student dataset uses semicolons as separators.
df = pd.read_csv(DATA_PATH, sep=";")

print("=" * 60)
print("1. DATASET OVERVIEW")
print("=" * 60)
print(f"Dataset shape: {df.shape}")
print(f"Number of records: {df.shape[0]}")
print(f"Number of features/columns: {df.shape[1]}")

print("\nColumn names:")
print(df.columns.tolist())

print("\n" + "=" * 60)
print("2. DATA TYPES")
print("=" * 60)
print(df.dtypes)

print("\n" + "=" * 60)
print("3. MISSING VALUES")
print("=" * 60)
missing = df.isnull().sum()
print(missing[missing > 0] if missing.any() else "No missing values found.")

print("\n" + "=" * 60)
print("4. DUPLICATE RECORDS")
print("=" * 60)
print(f"Duplicate rows: {df.duplicated().sum()}")

print("\n" + "=" * 60)
print("5. FIRST FIVE RECORDS")
print("=" * 60)
print(df.head().to_string())

print("\n" + "=" * 60)
print("6. NUMERICAL SUMMARY")
print("=" * 60)
print(df.describe().round(2).to_string())

print("\n" + "=" * 60)
print("7. TARGET VARIABLE: FINAL GRADE (G3)")
print("=" * 60)
print(df["G3"].describe())
print("\nFinal grade distribution:")
print(df["G3"].value_counts().sort_index())

# Project definition: G3 < 10 means at risk.
df["risk"] = (df["G3"] < 10).astype(int)

print("\n" + "=" * 60)
print("8. ACADEMIC RISK DISTRIBUTION")
print("=" * 60)

counts = df["risk"].value_counts().reindex([0, 1], fill_value=0)
labels = {0: "Not at risk (G3 >= 10)", 1: "At risk (G3 < 10)"}

for label, count in counts.items():
    percentage = count / len(df) * 100
    print(f"{labels[label]}: {count} students ({percentage:.2f}%)")

print("\n" + "=" * 60)
print("9. CATEGORICAL FEATURE VALUES")
print("=" * 60)

categorical_cols = df.select_dtypes(include=["object", "category"]).columns

for col in categorical_cols:
    print(f"\n{col}: {df[col].nunique()} unique values")
    print(df[col].value_counts().head(10).to_dict())

print("\nDataset inspection completed successfully.")
