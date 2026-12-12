
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from logistic_regression import LogisticRegressionScratch


BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
PLOTS_DIR = ARTIFACTS_DIR / "visualizations"


def calculate_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))

    accuracy = (tp + tn) / max(tp + tn + fp + fn, 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )

    return {
        "accuracy": round(float(accuracy), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1_score": round(float(f1), 4),
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def binary_cross_entropy(y_true, probabilities):
    """Unweighted binary cross-entropy, useful for comparable loss curves."""
    eps = 1e-12
    probabilities = np.clip(probabilities, eps, 1 - eps)

    return float(-np.mean(
        y_true * np.log(probabilities)
        + (1 - y_true) * np.log(1 - probabilities)
    ))


def evaluate_thresholds(y_true, probabilities):
    results = []

    for threshold in np.arange(0.10, 0.81, 0.05):
        predictions = (probabilities >= threshold).astype(int)
        metrics = calculate_metrics(y_true, predictions)

        results.append({
            "threshold": round(float(threshold), 2),
            **metrics,
        })

    best = max(
        results,
        key=lambda result: (
            result["f1_score"],
            result["recall"],
            result["precision"],
        ),
    )

    return results, best


def save_training_validation_loss_plot(history, filename, title):
    """Plot unweighted BCE over training epochs for train and validation data."""
    plt.figure(figsize=(9, 5))

    for name, losses in history.items():
        epochs = np.arange(len(losses)) * 10
        plt.plot(epochs, losses, label=name)

    plt.xlabel("Epoch")
    plt.ylabel("Binary cross-entropy loss")
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / filename, dpi=180, bbox_inches="tight")
    plt.close()


def main():
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    data = np.load(ARTIFACTS_DIR / "preprocessed_data.npz")

    X_train = data["X_train"]
    X_val = data["X_val"]
    y_train = data["y_train"].astype(int)
    y_val = data["y_val"].astype(int)

    # ---------------------------------------------------------
    # EXPERIMENT 1: Ordinary vs class-weighted logistic regression
    # ---------------------------------------------------------
    models = {
        "ordinary": LogisticRegressionScratch(
            learning_rate=0.05,
            epochs=3000,
            l2=0.01,
            class_weight=None,
        ),
        "balanced": LogisticRegressionScratch(
            learning_rate=0.05,
            epochs=3000,
            l2=0.01,
            class_weight="balanced",
        ),
    }

    validation_results = {}
    threshold_results = {}
    best_choices = {}
    original_loss_history = {}

    for name, model in models.items():
        model.fit(X_train, y_train)

        probabilities = model.predict_proba(X_val)
        standard_predictions = (probabilities >= 0.5).astype(int)
        standard_metrics = calculate_metrics(y_val, standard_predictions)

        all_thresholds, best = evaluate_thresholds(y_val, probabilities)

        validation_results[name] = {
            "threshold_0.5": standard_metrics,
            "best_threshold": best["threshold"],
            "best_threshold_metrics": {
                key: value
                for key, value in best.items()
                if key != "threshold"
            },
        }

        threshold_results[name] = all_thresholds
        best_choices[name] = {
            "model": model,
            "threshold": best["threshold"],
            "metrics": best,
        }

        original_loss_history[name] = list(model.loss_history)

        print(f"\n--- {name.upper()} MODEL ---")
        print("Metrics at threshold 0.50:")
        print(json.dumps(standard_metrics, indent=4))
        print(f"Best validation threshold: {best['threshold']:.2f}")
        print(json.dumps(best, indent=4))

    selected_name = max(
        best_choices,
        key=lambda name: (
            best_choices[name]["metrics"]["f1_score"],
            best_choices[name]["metrics"]["recall"],
            best_choices[name]["metrics"]["precision"],
        ),
    )

    selected = best_choices[selected_name]

    print("\n--- SELECTED CONFIGURATION ---")
    print(f"Model: {selected_name}")
    print(f"Threshold: {selected['threshold']:.2f}")
    print("Selection uses validation F1, then recall, then precision.")

    # Save original validation results.
    with open(
        ARTIFACTS_DIR / "validation_results.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump({
            "validation_results": validation_results,
            "threshold_results": threshold_results,
            "selected_model": selected_name,
            "selected_threshold": selected["threshold"],
        }, file, indent=4)

    # Original training-loss plot, retained.
    plt.figure(figsize=(9, 5))

    for name, losses in original_loss_history.items():
        epochs = np.arange(len(losses)) * 10
        plt.plot(epochs, losses, label=name)

    plt.xlabel("Epoch")
    plt.ylabel("Training loss")
    plt.title("Logistic Regression Training Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "training_loss.png", dpi=180)
    plt.close()

    # Original validation F1 vs threshold plot, retained.
    plt.figure(figsize=(9, 5))

    for name, results in threshold_results.items():
        thresholds = [item["threshold"] for item in results]
        f1_scores = [item["f1_score"] for item in results]
        plt.plot(thresholds, f1_scores, marker="o", label=name)

    plt.xlabel("Classification threshold")
    plt.ylabel("Validation F1-score")
    plt.title("Threshold Tuning on Validation Data")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "validation_f1.png", dpi=180)
    plt.close()

    # ---------------------------------------------------------
    # EXPERIMENT 2: Training vs validation loss
    # ---------------------------------------------------------
    # Use the selected class-weighting approach and the current L2.
    # The plotted BCE is unweighted for easier train/validation comparison.
    curve_model = LogisticRegressionScratch(
        learning_rate=0.05,
        epochs=3000,
        l2=0.01,
        class_weight=(
            "balanced" if selected_name == "balanced" else None
        ),
    )

    train_bce_history = []
    val_bce_history = []

    curve_model.fit(X_train, y_train)

    # Refit with recorded snapshots so both curves correspond to the
    # same training trajectory. The model class stores parameters only
    # at the end, so this explicit loop tracks the trajectory directly.
    curve_model.weights = np.zeros(X_train.shape[1])
    curve_model.bias = 0.0

    if selected_name == "balanced":
        counts = np.bincount(y_train, minlength=2)
        class_weights = len(y_train) / (2.0 * counts)
        sample_weights = class_weights[y_train]
    else:
        sample_weights = np.ones(len(y_train))

    for epoch in range(3000):
        train_probs = curve_model.sigmoid(
            X_train @ curve_model.weights + curve_model.bias
        )
        errors = sample_weights * (train_probs - y_train)

        dw = (X_train.T @ errors) / len(y_train)
        dw += 0.01 * curve_model.weights
        db = np.mean(errors)

        curve_model.weights -= 0.05 * dw
        curve_model.bias -= 0.05 * db

        if epoch % 10 == 0 or epoch == 2999:
            train_probs = curve_model.predict_proba(X_train)
            val_probs = curve_model.predict_proba(X_val)

            train_bce_history.append(
                binary_cross_entropy(y_train, train_probs)
            )
            val_bce_history.append(
                binary_cross_entropy(y_val, val_probs)
            )

    save_training_validation_loss_plot(
        {
            "Training BCE": train_bce_history,
            "Validation BCE": val_bce_history,
        },
        "train_vs_validation_loss.png",
        "Training vs Validation Loss (L2 = 0.01)",
    )

    train_predictions = (
        curve_model.predict_proba(X_train) >= 0.5
    ).astype(int)
    val_predictions = (
        curve_model.predict_proba(X_val) >= 0.5
    ).astype(int)

    generalization_results = {
        "l2": 0.01,
        "threshold": 0.5,
        "train_metrics": calculate_metrics(y_train, train_predictions),
        "validation_metrics": calculate_metrics(y_val, val_predictions),
        "final_train_bce": round(train_bce_history[-1], 6),
        "final_validation_bce": round(val_bce_history[-1], 6),
        "note": (
            "Training and validation metrics use the same threshold of 0.5. "
            "BCE curves are unweighted; class weights affect model fitting only."
        ),
    }

    # ---------------------------------------------------------
    # EXPERIMENT 3: L2 regularization strength comparison
    # ---------------------------------------------------------
    l2_values = [0.0, 0.001, 0.01, 0.1, 1.0]
    l2_results = []
    l2_curve_history = {}

    for l2_value in l2_values:
        model = LogisticRegressionScratch(
            learning_rate=0.05,
            epochs=3000,
            l2=l2_value,
            class_weight=(
                "balanced" if selected_name == "balanced" else None
            ),
        )
        model.fit(X_train, y_train)

        train_probabilities = model.predict_proba(X_train)
        val_probabilities = model.predict_proba(X_val)

        train_predictions = (train_probabilities >= 0.5).astype(int)
        val_predictions = (val_probabilities >= 0.5).astype(int)

        result = {
            "l2": l2_value,
            "train_metrics": calculate_metrics(
                y_train, train_predictions
            ),
            "validation_metrics": calculate_metrics(
                y_val, val_predictions
            ),
            "train_bce": round(
                binary_cross_entropy(y_train, train_probabilities), 6
            ),
            "validation_bce": round(
                binary_cross_entropy(y_val, val_probabilities), 6
            ),
            "weight_l2_norm": round(
                float(np.linalg.norm(model.weights)), 6
            ),
        }

        l2_results.append(result)
        l2_curve_history[str(l2_value)] = list(model.loss_history)

        print(f"\n--- L2 = {l2_value} ---")
        print(json.dumps(result, indent=4))

    # Plot L2 against train/validation BCE.
    plt.figure(figsize=(8, 5))
    plt.plot(
        [r["l2"] for r in l2_results],
        [r["train_bce"] for r in l2_results],
        marker="o",
        label="Training BCE",
    )
    plt.plot(
        [r["l2"] for r in l2_results],
        [r["validation_bce"] for r in l2_results],
        marker="o",
        label="Validation BCE",
    )
    plt.xscale("symlog", linthresh=0.001)
    plt.xlabel("L2 regularization strength (lambda)")
    plt.ylabel("Binary cross-entropy")
    plt.title("Effect of L2 Regularization")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        PLOTS_DIR / "l2_regularization_loss.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close()

    # Compare train and validation F1 as L2 changes.
    plt.figure(figsize=(8, 5))
    plt.plot(
        [r["l2"] for r in l2_results],
        [r["train_metrics"]["f1_score"] for r in l2_results],
        marker="o",
        label="Training F1",
    )
    plt.plot(
        [r["l2"] for r in l2_results],
        [r["validation_metrics"]["f1_score"] for r in l2_results],
        marker="o",
        label="Validation F1",
    )
    plt.xscale("symlog", linthresh=0.001)
    plt.xlabel("L2 regularization strength (lambda)")
    plt.ylabel("F1-score at threshold 0.50")
    plt.title("Training vs Validation F1 Across L2 Values")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        PLOTS_DIR / "l2_regularization_f1.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close()

    # Save all new experiment results.
    experiment_results = {
        "selected_class_weighting": selected_name,
        "generalization_check": generalization_results,
        "l2_experiments": l2_results,
        "interpretation_guide": {
            "possible_overfitting": (
                "Training loss is much lower than validation loss, "
                "or training metrics are substantially better than validation."
            ),
            "possible_underfitting": (
                "Both training and validation performance are poor."
            ),
            "regularization": (
                "Increasing L2 penalizes large coefficients. Excessively "
                "large L2 can underfit; the best value should be chosen "
                "using validation performance, not the test set."
            ),
        },
    }

    experiment_path = ARTIFACTS_DIR / "generalization_l2_results.json"
    with open(experiment_path, "w", encoding="utf-8") as file:
        json.dump(experiment_results, file, indent=4)

    print("\n--- GENERALIZATION CHECK ---")
    print(json.dumps(generalization_results, indent=4))
    print(f"\nValidation results: {ARTIFACTS_DIR / 'validation_results.json'}")
    print(f"New experiment results: {experiment_path}")
    print(f"New plots saved in: {PLOTS_DIR}")
    print("Existing model artifacts were not overwritten.")


if __name__ == "__main__":
    main()
