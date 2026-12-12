
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
PLOTS_DIR = ARTIFACTS_DIR / "visualizations"


def stratified_split(X, y, test_fraction, seed):
    """Reproduce the deterministic stratified split."""
    rng = np.random.default_rng(seed)
    selected = []
    remaining = []

    for label in np.unique(y):
        indices = np.where(y == label)[0].copy()
        rng.shuffle(indices)

        n_selected = round(len(indices) * test_fraction)
        selected.extend(indices[:n_selected])
        remaining.extend(indices[n_selected:])

    rng.shuffle(selected)
    rng.shuffle(remaining)

    return X[remaining], X[selected], y[remaining], y[selected]


def calculate_metrics(y_true, y_pred):
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))

    accuracy = (tn + tp) / len(y_true)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return {
        "accuracy": round(float(accuracy), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1_score": round(float(f1), 4),
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def calculate_roc_auc(y_true, scores):
    """Calculate ROC-AUC from scratch using pairwise comparisons."""
    positive_scores = scores[y_true == 1]
    negative_scores = scores[y_true == 0]

    if len(positive_scores) == 0 or len(negative_scores) == 0:
        raise ValueError("ROC-AUC requires both classes in the test set.")

    comparisons = (
        positive_scores[:, None] - negative_scores[None, :]
    )

    auc = (
        np.sum(comparisons > 0)
        + 0.5 * np.sum(comparisons == 0)
    ) / (len(positive_scores) * len(negative_scores))

    return round(float(auc), 4)


def calculate_roc_curve(y_true, scores):
    """Calculate ROC points at every unique probability threshold."""
    positives = int(np.sum(y_true == 1))
    negatives = int(np.sum(y_true == 0))

    if positives == 0 or negatives == 0:
        raise ValueError("ROC curve requires both classes.")

    order = np.argsort(-scores)
    sorted_scores = scores[order]
    sorted_y = y_true[order]

    tpr = [0.0]
    fpr = [0.0]
    tp = 0
    fp = 0
    i = 0

    while i < len(sorted_scores):
        current_score = sorted_scores[i]
        j = i

        # Process tied scores together.
        while (
            j < len(sorted_scores)
            and sorted_scores[j] == current_score
        ):
            if sorted_y[j] == 1:
                tp += 1
            else:
                fp += 1
            j += 1

        tpr.append(tp / positives)
        fpr.append(fp / negatives)
        i = j

    if fpr[-1] != 1.0 or tpr[-1] != 1.0:
        fpr.append(1.0)
        tpr.append(1.0)

    return np.array(fpr), np.array(tpr)


def save_roc_plot(y_true, probabilities, auc):
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    fpr, tpr = calculate_roc_curve(y_true, probabilities)

    plt.figure(figsize=(7.5, 6))
    plt.plot(
        fpr,
        tpr,
        linewidth=2,
        label=f"Logistic Regression (AUC = {auc:.3f})",
    )
    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        linewidth=1.5,
        label="Random classifier",
    )

    plt.xlim(0, 1)
    plt.ylim(0, 1.02)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve - Student Risk Prediction")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.25)
    plt.tight_layout()

    path = PLOTS_DIR / "roc_curve.png"
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()

    return path


def save_confusion_heatmap(y_true, y_pred):
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    metrics = calculate_metrics(y_true, y_pred)
    matrix = np.array(metrics["confusion_matrix"])

    plt.figure(figsize=(7, 5.5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=[
            "Predicted not at risk",
            "Predicted at risk",
        ],
        yticklabels=[
            "Actual not at risk",
            "Actual at risk",
        ],
        linewidths=0.5,
        linecolor="white",
    )

    plt.title("Confusion Matrix - Student Risk Prediction")
    plt.xlabel("Predicted label")
    plt.ylabel("Actual label")
    plt.tight_layout()

    path = PLOTS_DIR / "confusion_matrix_heatmap.png"
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()

    return path


def main():
    # Load saved model and preprocessing parameters.
    with open(
        ARTIFACTS_DIR / "model_parameters.json",
        encoding="utf-8",
    ) as file:
        model = json.load(file)

    with open(
        ARTIFACTS_DIR / "preprocessing_parameters.json",
        encoding="utf-8",
    ) as file:
        preprocessing = json.load(file)

    df = pd.read_csv(
        BASE_DIR / "data" / "student-por.csv",
        sep=";",
    )

    features = preprocessing["features"]

    for column in preprocessing["binary_columns"]:
        df[column] = df[column].map({"yes": 1, "no": 0})

    X = df[features].to_numpy(dtype=float)
    y = (df["G3"].to_numpy() < 10).astype(int)

    # Reconstruct the existing deterministic test split.
    _, X_test, _, y_test = stratified_split(
        X,
        y,
        test_fraction=0.20,
        seed=42,
    )

    # Apply the scaler saved with the final model.
    mean = np.array(preprocessing["mean"], dtype=float)
    std = np.array(preprocessing["std"], dtype=float)
    X_test_scaled = (X_test - mean) / std

    weights = np.array(model["weights"], dtype=float)
    bias = float(model["bias"])
    threshold = float(model["threshold"])

    logits = np.clip(X_test_scaled @ weights + bias, -500, 500)
    probabilities = 1 / (1 + np.exp(-logits))
    predictions = (probabilities >= threshold).astype(int)

    # Evaluate the model.
    model_metrics = calculate_metrics(y_test, predictions)
    auc = calculate_roc_auc(y_test, probabilities)
    model_metrics["roc_auc"] = auc

    # Majority-class baseline.
    baseline_predictions = np.zeros_like(y_test)
    baseline_metrics = calculate_metrics(
        y_test,
        baseline_predictions,
    )

    results = {
        "test_samples": int(len(y_test)),
        "at_risk_test_samples": int(np.sum(y_test == 1)),
        "threshold": threshold,
        "scratch_logistic_regression": model_metrics,
        "majority_class_baseline": baseline_metrics,
        "note": (
            "Exploratory evaluation on the existing held-out test split. "
            "Test results were previously inspected during development."
        ),
    }

    print("\n--- SAME TEST SET: MODEL VS BASELINE ---")
    print(json.dumps(results, indent=4))

    output_path = ARTIFACTS_DIR / "comparison_results.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    # Generate the two evaluation plots.
    roc_path = save_roc_plot(y_test, probabilities, auc)
    cm_path = save_confusion_heatmap(y_test, predictions)

    print(f"\nResults saved to: {output_path}")
    print(f"ROC curve saved to: {roc_path}")
    print(f"Confusion matrix heatmap saved to: {cm_path}")


if __name__ == "__main__":
    main()
