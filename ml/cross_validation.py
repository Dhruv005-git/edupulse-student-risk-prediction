import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from preprocessing import (
    DATA_PATH,
    FEATURES,
    BINARY_COLUMNS,
    stratified_split,
    standardize,
)
from logistic_regression import LogisticRegressionScratch


BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
PLOTS_DIR = ARTIFACTS_DIR / "visualizations"

N_SPLITS = 5
RANDOM_SEED = 44
THRESHOLD = 0.50
L2 = 0.01
EPOCHS = 3000
LEARNING_RATE = 0.05


def calculate_metrics(y_true, probabilities, threshold=0.50):
    """Calculate binary classification metrics without external ML libraries."""
    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    predictions = (probabilities >= threshold).astype(int)

    tn = int(np.sum((y_true == 0) & (predictions == 0)))
    fp = int(np.sum((y_true == 0) & (predictions == 1)))
    fn = int(np.sum((y_true == 1) & (predictions == 0)))
    tp = int(np.sum((y_true == 1) & (predictions == 1)))

    accuracy = (tp + tn) / max(len(y_true), 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def calculate_roc_auc(y_true, probabilities):
    """Calculate ROC-AUC using pairwise positive-negative comparisons."""
    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)

    positive_scores = probabilities[y_true == 1]
    negative_scores = probabilities[y_true == 0]

    if len(positive_scores) == 0 or len(negative_scores) == 0:
        return None

    comparisons = (
        positive_scores[:, None] - negative_scores[None, :]
    )

    # A tied positive-negative pair receives half credit.
    auc = (
        np.sum(comparisons > 0)
        + 0.5 * np.sum(comparisons == 0)
    ) / (len(positive_scores) * len(negative_scores))

    return float(auc)


def create_stratified_folds(y, n_splits=5, seed=44):
    """Create stratified folds, preserving class proportions approximately."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype=int)

    class_indices = {}

    for label in [0, 1]:
        indices = np.where(y == label)[0].copy()
        rng.shuffle(indices)

        if len(indices) < n_splits:
            raise ValueError(
                f"Class {label} has fewer than {n_splits} samples."
            )

        class_indices[label] = np.array_split(indices, n_splits)

    folds = []

    for fold_number in range(n_splits):
        validation_indices = np.concatenate([
            class_indices[0][fold_number],
            class_indices[1][fold_number],
        ])
        rng.shuffle(validation_indices)
        folds.append(validation_indices)

    return folds


def main():
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load and prepare the same dataset as the existing pipeline.
    df = pd.read_csv(DATA_PATH, sep=";")

    for column in BINARY_COLUMNS:
        df[column] = df[column].map({"yes": 1, "no": 0})

    X = df[FEATURES].to_numpy(dtype=float)
    y = (df["G3"].to_numpy() < 10).astype(int)

    # Recreate the existing 80/20 development/test split.
    # Cross-validation is conducted ONLY on the development portion.
    X_development, _, y_development, _ = stratified_split(
        X,
        y,
        test_fraction=0.20,
        seed=42,
    )

    folds = create_stratified_folds(
        y_development,
        n_splits=N_SPLITS,
        seed=RANDOM_SEED,
    )

    fold_results = []

    print("=" * 65)
    print("5-FOLD STRATIFIED CROSS-VALIDATION")
    print("=" * 65)
    print(f"Development samples: {len(y_development)}")
    print(f"Features: {len(FEATURES)}")
    print(f"Model: Scratch Logistic Regression")
    print(f"Class weighting: balanced")
    print(f"L2 regularization: {L2}")
    print(f"Decision threshold: {THRESHOLD}")
    print(f"Epochs: {EPOCHS}")

    for fold_number, validation_indices in enumerate(folds, start=1):
        training_mask = np.ones(
            len(y_development),
            dtype=bool,
        )
        training_mask[validation_indices] = False

        training_indices = np.where(training_mask)[0]

        X_train = X_development[training_indices]
        y_train = y_development[training_indices]

        X_val = X_development[validation_indices]
        y_val = y_development[validation_indices]

        # Fit the scaler using this fold's training samples only.
        mean = X_train.mean(axis=0)
        std = X_train.std(axis=0)
        std[std == 0] = 1.0

        X_train = standardize(X_train, mean, std)
        X_val = standardize(X_val, mean, std)

        model = LogisticRegressionScratch(
            learning_rate=LEARNING_RATE,
            epochs=EPOCHS,
            l2=L2,
            class_weight="balanced",
        )

        model.fit(X_train, y_train)

        probabilities = model.predict_proba(X_val)

        metrics = calculate_metrics(
            y_val,
            probabilities,
            threshold=THRESHOLD,
        )

        metrics["roc_auc"] = calculate_roc_auc(
            y_val,
            probabilities,
        )

        metrics["fold"] = fold_number
        metrics["training_samples"] = len(training_indices)
        metrics["validation_samples"] = len(validation_indices)
        metrics["at_risk_validation_samples"] = int(np.sum(y_val == 1))

        fold_results.append(metrics)

        print(f"\n--- FOLD {fold_number} ---")
        print(f"Training samples:   {len(training_indices)}")
        print(f"Validation samples: {len(validation_indices)}")
        print(f"At-risk validation samples: {np.sum(y_val == 1)}")

        for metric_name in [
            "accuracy",
            "precision",
            "recall",
            "f1_score",
            "roc_auc",
        ]:
            value = metrics[metric_name]
            if value is None:
                print(f"{metric_name}: N/A")
            else:
                print(f"{metric_name}: {value:.4f}")

        print(f"Confusion matrix: {metrics['confusion_matrix']}")

    metric_names = [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
    ]

    summary = {}

    print("\n" + "=" * 65)
    print("CROSS-VALIDATION SUMMARY (MEAN ± STANDARD DEVIATION)")
    print("=" * 65)

    for metric_name in metric_names:
        values = [
            result[metric_name]
            for result in fold_results
            if result[metric_name] is not None
        ]

        mean_value = float(np.mean(values))
        std_value = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0

        summary[metric_name] = {
            "mean": mean_value,
            "std": std_value,
            "formatted": f"{mean_value:.4f} ± {std_value:.4f}",
        }

        print(
            f"{metric_name:12s}: "
            f"{mean_value:.4f} ± {std_value:.4f}"
        )

    output = {
        "experiment": "5-fold stratified cross-validation",
        "model": "LogisticRegressionScratch",
        "development_samples": int(len(y_development)),
        "number_of_features": len(FEATURES),
        "features": FEATURES,
        "folds": N_SPLITS,
        "random_seed": RANDOM_SEED,
        "class_weight": "balanced",
        "l2": L2,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "threshold": THRESHOLD,
        "fold_results": fold_results,
        "summary": summary,
        "methodology": (
            "The original 20% test split was excluded. "
            "Each fold uses its own training-only feature scaler. "
            "The classification threshold and hyperparameters were fixed "
            "before running cross-validation. The development data has "
            "previously been used for model selection, so these results "
            "are not a fully independent final evaluation."
        ),
    }

    output_path = ARTIFACTS_DIR / "cross_validation_results.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=4)

    # Plot each fold's metrics.
    plt.figure(figsize=(10, 6))

    for metric_name in metric_names:
        values = [
            result[metric_name]
            for result in fold_results
        ]

        plt.plot(
            range(1, N_SPLITS + 1),
            values,
            marker="o",
            label=metric_name.replace("_", " ").title(),
        )

    plt.xticks(range(1, N_SPLITS + 1))
    plt.ylim(0, 1.05)
    plt.xlabel("Fold")
    plt.ylabel("Score")
    plt.title("5-Fold Cross-Validation Performance")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plot_path = PLOTS_DIR / "cross_validation_metrics.png"
    plt.savefig(plot_path, dpi=180, bbox_inches="tight")
    plt.close()

    # Plot means and standard deviations.
    means = [summary[name]["mean"] for name in metric_names]
    stds = [summary[name]["std"] for name in metric_names]

    plt.figure(figsize=(9, 5))
    plt.bar(
        [name.replace("_", " ").title() for name in metric_names],
        means,
        yerr=stds,
        capsize=5,
    )
    plt.ylim(0, 1.05)
    plt.ylabel("Score")
    plt.title("Cross-Validation Mean Scores with Standard Deviation")
    plt.xticks(rotation=15)
    plt.tight_layout()

    summary_plot_path = PLOTS_DIR / "cross_validation_summary.png"
    plt.savefig(summary_plot_path, dpi=180, bbox_inches="tight")
    plt.close()

    print(f"\nResults saved to: {output_path}")
    print(f"Fold metrics plot saved to: {plot_path}")
    print(f"Summary plot saved to: {summary_plot_path}")
    print("\nCross-validation complete.")


if __name__ == "__main__":
    main()