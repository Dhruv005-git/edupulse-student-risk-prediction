
import json
from pathlib import Path

import numpy as np

from logistic_regression import LogisticRegressionScratch


BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"


def calculate_metrics(y_true, y_pred, probabilities):
    """Calculate classification metrics without scikit-learn."""
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))

    accuracy = (tn + tp) / len(y_true)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    # ROC-AUC: probability that a positive gets a higher score
    # than a negative, with half credit for tied scores.
    positive = probabilities[y_true == 1]
    negative = probabilities[y_true == 0]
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
        "roc_auc": round(float(roc_auc), 4),
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def random_oversample(X, y, seed=42):
    """
    Randomly duplicate minority-class training rows until
    both classes have equal counts. Never use on val/test.
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y).astype(int)

    class_0 = np.where(y == 0)[0]
    class_1 = np.where(y == 1)[0]

    if len(class_0) == 0 or len(class_1) == 0:
        raise ValueError("Training data must contain both classes.")

    if len(class_0) >= len(class_1):
        majority, minority = class_0, class_1
    else:
        majority, minority = class_1, class_0

    extra_indices = rng.choice(
        minority,
        size=len(majority) - len(minority),
        replace=True,
    )

    combined_indices = np.concatenate([majority, minority, extra_indices])
    rng.shuffle(combined_indices)

    return X[combined_indices], y[combined_indices]


def evaluate_model(model, X_val, y_val, threshold=0.5):
    probabilities = model.predict_proba(X_val)
    predictions = (probabilities >= threshold).astype(int)
    return calculate_metrics(y_val, predictions, probabilities)


def main():
    data_path = ARTIFACTS_DIR / "preprocessed_data.npz"

    if not data_path.exists():
        raise FileNotFoundError(f"Could not find {data_path}")

    data = np.load(data_path)

    X_train = data["X_train"]
    y_train = data["y_train"].astype(int)
    X_val = data["X_val"]
    y_val = data["y_val"].astype(int)

    print("Original training class counts:", np.bincount(y_train))

    # Experiment A: class-weighted logistic regression.
    weighted_model = LogisticRegressionScratch(
        learning_rate=0.05,
        epochs=3000,
        l2=0.01,
        class_weight="balanced",
    )
    weighted_model.fit(X_train, y_train)

    weighted_metrics = evaluate_model(
        weighted_model, X_val, y_val
    )

    # Experiment B: random oversampling on training data only.
    X_resampled, y_resampled = random_oversample(
        X_train, y_train, seed=42
    )

    print("Oversampled training class counts:", np.bincount(y_resampled))
    print("Validation class counts (unchanged):", np.bincount(y_val))

    oversampled_model = LogisticRegressionScratch(
        learning_rate=0.05,
        epochs=3000,
        l2=0.01,
        class_weight=None,
    )
    oversampled_model.fit(X_resampled, y_resampled)

    oversampled_metrics = evaluate_model(
        oversampled_model, X_val, y_val
    )

    results = {
        "experiment": "Class weighting vs random oversampling",
        "threshold": 0.5,
        "training_rows_original": int(len(y_train)),
        "training_rows_oversampled": int(len(y_resampled)),
        "validation_rows": int(len(y_val)),
        "class_weighted": weighted_metrics,
        "random_oversampling": oversampled_metrics,
        "note": (
            "Validation set was not resampled. "
            "Test set was not used for model selection."
        ),
    }

    print("\n--- VALIDATION COMPARISON ---")
    print(json.dumps(results, indent=4))

    output_path = ARTIFACTS_DIR / "balancing_comparison.json"
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
