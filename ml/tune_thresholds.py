
import json
from pathlib import Path

import numpy as np

from logistic_regression import LogisticRegressionScratch
from compare_balancing import random_oversample, calculate_metrics


BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"


def main():
    data = np.load(ARTIFACTS_DIR / "preprocessed_data.npz")

    X_train = data["X_train"]
    y_train = data["y_train"].astype(int)
    X_val = data["X_val"]
    y_val = data["y_val"].astype(int)

    # Train class-weighted model.
    weighted_model = LogisticRegressionScratch(
        learning_rate=0.05,
        epochs=3000,
        l2=0.01,
        class_weight="balanced",
    )
    weighted_model.fit(X_train, y_train)

    # Oversample training data only, then train the second model.
    X_resampled, y_resampled = random_oversample(
        X_train, y_train, seed=42
    )

    oversampled_model = LogisticRegressionScratch(
        learning_rate=0.05,
        epochs=3000,
        l2=0.01,
        class_weight=None,
    )
    oversampled_model.fit(X_resampled, y_resampled)

    models = {
        "class_weighted": weighted_model,
        "random_oversampling": oversampled_model,
    }

    thresholds = np.round(np.arange(0.10, 0.801, 0.05), 2)
    results = {}

    for model_name, model in models.items():
        probabilities = model.predict_proba(X_val)
        threshold_results = []

        for threshold in thresholds:
            predictions = (probabilities >= threshold).astype(int)
            metrics = calculate_metrics(y_val, predictions, probabilities)
            metrics["threshold"] = float(threshold)
            threshold_results.append(metrics)

        # Choose using validation F1, then recall, then precision.
        best = max(
            threshold_results,
            key=lambda row: (
                row["f1_score"],
                row["recall"],
                row["precision"],
            ),
        )

        results[model_name] = {
            "best_validation_result": best,
            "all_thresholds": threshold_results,
        }

    print("\n--- VALIDATION THRESHOLD TUNING ---")
    for model_name, result in results.items():
        print(f"\n{model_name}:")
        print(json.dumps(result["best_validation_result"], indent=4))

    output_path = ARTIFACTS_DIR / "threshold_tuning_results.json"
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print(f"\nFull results saved to: {output_path}")


if __name__ == "__main__":
    main()
