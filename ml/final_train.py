
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from logistic_regression import LogisticRegressionScratch


BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"



def calculate_metrics(y_true, y_pred, probabilities):
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)

    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))

    accuracy = (tp + tn) / len(y_true)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    positive = probabilities[y_true == 1]
    negative = probabilities[y_true == 0]

    if len(positive) == 0 or len(negative) == 0:
        roc_auc = None
    else:
        comparisons = positive[:, None] - negative[None, :]
        roc_auc = (
            np.sum(comparisons > 0)
            + 0.5 * np.sum(comparisons == 0)
        ) / (len(positive) * len(negative))

    return {
        "accuracy": round(float(accuracy), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1_score": round(float(f1), 4),
        "roc_auc": round(float(roc_auc), 4) if roc_auc is not None else None,
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def main():
    data = np.load(ARTIFACTS_DIR / "preprocessed_data.npz")

    # Combine training and validation sets for final training
    X_trainval = np.vstack([data["X_train"], data["X_val"]])
    y_trainval = np.concatenate([data["y_train"], data["y_val"]])

    X_test = data["X_test"]
    y_test = data["y_test"]

    # Reload the raw CSV to refit scaling on all 519 training rows.
    # Reconstruct the same deterministic splits as preprocessing.py.
    import pandas as pd

    csv_path = BASE_DIR / "data" / "student-por.csv"
    df = pd.read_csv(csv_path, sep=";")

    features = [
        "age", "Medu", "Fedu", "traveltime", "studytime",
        "failures", "absences", "schoolsup", "famsup",
        "internet", "higher",
    ]
    binary_columns = ["schoolsup", "famsup", "internet", "higher"]

    for column in binary_columns:
        df[column] = df[column].map({"yes": 1, "no": 0})

    X_raw = df[features].to_numpy(dtype=float)
    y_raw = (df["G3"].to_numpy() < 10).astype(int)

    def stratified_split(X, y, test_fraction, seed):
        rng = np.random.default_rng(seed)
        selected_indices = []
        remaining_indices = []

        for label in np.unique(y):
            class_indices = np.where(y == label)[0].copy()
            rng.shuffle(class_indices)
            n_selected = round(len(class_indices) * test_fraction)
            selected_indices.extend(class_indices[:n_selected])
            remaining_indices.extend(class_indices[n_selected:])

        rng.shuffle(selected_indices)
        rng.shuffle(remaining_indices)

        return (
            X[remaining_indices],
            X[selected_indices],
            y[remaining_indices],
            y[selected_indices],
        )

    X_trainval_raw, X_test_raw, y_trainval_raw, y_test_raw = stratified_split(
        X_raw, y_raw, test_fraction=0.20, seed=42
    )

    # Reproduce the validation split to check row counts and labels
    X_train_raw, X_val_raw, y_train_raw, y_val_raw = stratified_split(
        X_trainval_raw, y_trainval_raw, test_fraction=0.20, seed=43
    )

    # Fit scaler on all training-plus-validation rows only
    mean = X_trainval_raw.mean(axis=0)
    std = X_trainval_raw.std(axis=0)
    std[std == 0] = 1.0

    X_trainval_scaled = (X_trainval_raw - mean) / std
    X_test_scaled = (X_test_raw - mean) / std

    # Sanity checks: data split must match preprocessing artifacts
    assert len(X_trainval_scaled) == len(X_trainval) == 519
    assert len(X_test_scaled) == len(X_test) == 130
    assert np.array_equal(y_test_raw, y_test)
    assert len(y_trainval_raw) == 519
    assert len(y_test_raw) == 130

    model = LogisticRegressionScratch(
        learning_rate=0.05,
        epochs=3000,
        l2=0.01,
        class_weight="balanced",
    )
    model.fit(X_trainval_scaled, y_trainval_raw)

    # Use the threshold selected on validation data
    threshold = 0.50
    probabilities = model.predict_proba(X_test_scaled)
    predictions = (probabilities >= threshold).astype(int)

    metrics = calculate_metrics(y_test_raw, predictions, probabilities)

    print("\n--- FINAL TEST RESULTS ---")
    print(f"Training rows: {len(X_trainval_scaled)}")
    print(f"Test rows: {len(X_test_scaled)}")
    print(f"Classification threshold: {threshold:.2f}")
    print(json.dumps(metrics, indent=4))

    # Save final model parameters
    model_parameters = {
        "weights": model.weights.tolist(),
        "bias": float(model.bias),
        "threshold": threshold,
        "learning_rate": model.learning_rate,
        "epochs": model.epochs,
        "l2": model.l2,
        "class_weight": model.class_weight,
        "features": features,
    }

    with open(
        ARTIFACTS_DIR / "model_parameters.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(model_parameters, file, indent=4)

    # Save matching scaler parameters for backend inference
    preprocessing_parameters = {
        "features": features,
        "binary_columns": binary_columns,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "risk_definition": "G3 < 10",
    }

    with open(
        ARTIFACTS_DIR / "preprocessing_parameters.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(preprocessing_parameters, file, indent=4)

    with open(
        ARTIFACTS_DIR / "final_test_results.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metrics, file, indent=4)

    
    # Record the model-selection decision made using validation data.
    selection_record = {
        "selected_model": "Scratch Logistic Regression",
        "class_weight": "balanced",
        "threshold": 0.50,
        "selection_metric": "validation_f1_score",
        "validation_results": {
            "accuracy": 0.8077,
            "precision": 0.4231,
            "recall": 0.6875,
            "f1_score": 0.5238,
            "roc_auc": 0.7479,
            "confusion_matrix": [[73, 15], [5, 11]]
        },
        "alternative": {
            "method": "Random oversampling",
            "threshold": 0.40,
            "validation_f1_score": 0.4528,
            "validation_recall": 0.75,
            "validation_precision": 0.3243
        },
        "note": (
            "Selection was based on validation results. "
            "The existing test results were previously inspected "
            "during development and are exploratory."
        )
    }

    with open(
        ARTIFACTS_DIR / "model_selection.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(selection_record, file, indent=4)


    # Plot final model's training loss
    plt.figure(figsize=(9, 5))
    plt.plot(np.arange(len(model.loss_history)) * 10, model.loss_history)
    plt.xlabel("Epoch")
    plt.ylabel("Weighted training loss")
    plt.title("Final Logistic Regression Training Loss")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "final_training_loss.png", dpi=150)
    plt.close()

    print("\nSaved:")
    print("- model_parameters.json")
    print("- preprocessing_parameters.json")
    print("- final_test_results.json")
    print("- final_training_loss.png")
    print("- model_selection.json")


if __name__ == "__main__":
    main()
