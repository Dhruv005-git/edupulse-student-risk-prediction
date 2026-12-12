import json
from pathlib import Path

import numpy as np
import pandas as pd

# Paths
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "student-por.csv"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
ARTIFACTS_DIR.mkdir(exist_ok=True)

# Features selected for early academic risk prediction
FEATURES = [
    "age",
    "Medu",
    "Fedu",
    "traveltime",
    "studytime",
    "failures",
    "absences",
    "schoolsup",
    "famsup",
    "internet",
    "higher",
]

BINARY_COLUMNS = ["schoolsup", "famsup", "internet", "higher"]

def stratified_split(X, y, test_fraction, seed):
    """Split data while approximately preserving class proportions."""
    rng = np.random.default_rng(seed)
    selected_indices = []
    remaining_indices = []

    for label in np.unique(y):
        class_indices = np.where(y == label)[0].copy()
        rng.shuffle(class_indices)

        n_test = round(len(class_indices) * test_fraction)

        remaining_indices.extend(class_indices[n_test:])
        selected_indices.extend(class_indices[:n_test])

    rng.shuffle(selected_indices)
    rng.shuffle(remaining_indices)

    return (
        X[remaining_indices],
        X[selected_indices],
        y[remaining_indices],
        y[selected_indices],
    )

def standardize(X, mean, std):
    """Standardize features using parameters learned from training data."""
    return (X - mean) / std


def main():
    df = pd.read_csv(DATA_PATH, sep=";")

    # Convert yes/no columns to 1/0
    for column in BINARY_COLUMNS:
        df[column] = df[column].map({"yes": 1, "no": 0})

    X = df[FEATURES].to_numpy(dtype=float)

    # 1 = at risk; 0 = not at risk
    y = (df["G3"].to_numpy() < 10).astype(int)

    # First reserve 20% for the final test set
    X_trainval, X_test, y_trainval, y_test = stratified_split(
        X, y, test_fraction=0.20, seed=42
    )

    # Split the remaining 80% into training and validation sets
    X_train, X_val, y_train, y_val = stratified_split(
        X_trainval, y_trainval, test_fraction=0.20, seed=43
    )

    # Learn scaling parameters ONLY from the training subset
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)

    # Prevent division by zero if a feature has no variation
    std[std == 0] = 1.0

    X_train = standardize(X_train, mean, std)
    X_val = standardize(X_val, mean, std)
    X_test = standardize(X_test, mean, std)

    # Save datasets
    np.savez(
        ARTIFACTS_DIR / "preprocessed_data.npz",
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
    )

    # Save preprocessing parameters for future predictions
    preprocessing_parameters = {
        "features": FEATURES,
        "binary_columns": BINARY_COLUMNS,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "risk_definition": "G3 < 10",
        "random_seeds": {"test_split": 42, "validation_split": 43},
    }

    with open(
        ARTIFACTS_DIR / "preprocessing_parameters.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(preprocessing_parameters, file, indent=4)

    print("Dataset split and preprocessing completed.")
    print(f"Training samples:   {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    print(f"Test samples:       {len(X_test)}")

    for name, labels in [
        ("Training", y_train),
        ("Validation", y_val),
        ("Test", y_test),
    ]:
        print(
            f"{name} classes — not at risk: {np.sum(labels == 0)}, "
            f"at risk: {np.sum(labels == 1)}"
        )

    print("\nTraining feature means (approximately zero):")
    print(np.round(X_train.mean(axis=0), 4))


if __name__ == "__main__":
    main()
