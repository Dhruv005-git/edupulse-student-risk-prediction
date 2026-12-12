import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
PLOTS_DIR = ARTIFACTS_DIR / "visualizations"


def main():
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load saved model and preprocessing configuration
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

    features = preprocessing["features"]
    weights = np.asarray(model["weights"], dtype=float)

    if len(features) != len(weights):
        raise ValueError(
            "The number of features does not match the number of model weights."
        )

    # Positive coefficients increase predicted risk odds;
    # negative coefficients decrease predicted risk odds,
    # holding other features constant.
    odds_ratios = np.exp(np.clip(weights, -50, 50))

    results = pd.DataFrame({
        "feature": features,
        "coefficient": weights,
        "odds_ratio_per_scaled_unit": odds_ratios,
        "direction": [
            "Higher predicted risk" if weight > 0
            else "Lower predicted risk" if weight < 0
            else "No linear effect"
            for weight in weights
        ],
        "absolute_coefficient": np.abs(weights),
    })

    results = results.sort_values(
        "absolute_coefficient",
        ascending=False,
    )

    output_csv = ARTIFACTS_DIR / "feature_insights.csv"
    results.to_csv(output_csv, index=False)

    print("\n--- FEATURE INSIGHTS ---")
    print(results.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # Plot coefficient values, including positive and negative effects.
    plot_data = results.sort_values("coefficient")

    plt.figure(figsize=(10, 7))
    plt.barh(
        plot_data["feature"],
        plot_data["coefficient"],
    )
    plt.axvline(0, linewidth=1)
    plt.xlabel("Logistic regression coefficient")
    plt.ylabel("Feature")
    plt.title("Feature Coefficients — Student Risk Prediction")
    plt.grid(axis="x", alpha=0.25)
    plt.tight_layout()

    plot_path = PLOTS_DIR / "feature_coefficients.png"
    plt.savefig(plot_path, dpi=180, bbox_inches="tight")
    plt.close()

    print(f"\nFeature table saved to: {output_csv}")
    print(f"Coefficient plot saved to: {plot_path}")

    print(
        "\nInterpretation reminder: coefficients describe associations "
        "learned by this model, not proof of causation. Because inputs were "
        "standardized, each coefficient corresponds to a one-standard-"
        "deviation change in that feature, holding other inputs constant."
    )


if __name__ == "__main__":
    main()