
import json
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, request
from flask_cors import CORS


BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR.parent / "ml" / "artifacts"

app = Flask(__name__)
CORS(app)

# Load trained model parameters and preprocessing settings
with open(
    ARTIFACTS_DIR / "model_parameters.json",
    encoding="utf-8",
) as file:
    model_parameters = json.load(file)

with open(
    ARTIFACTS_DIR / "preprocessing_parameters.json",
    encoding="utf-8",
) as file:
    preprocessing_parameters = json.load(file)

FEATURES = model_parameters["features"]
BINARY_COLUMNS = preprocessing_parameters["binary_columns"]
MEAN = np.array(preprocessing_parameters["mean"], dtype=float)
STD = np.array(preprocessing_parameters["std"], dtype=float)
WEIGHTS = np.array(model_parameters["weights"], dtype=float)
BIAS = float(model_parameters["bias"])
THRESHOLD = float(model_parameters["threshold"])


def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


@app.get("/")
def home():
    return jsonify({
        "message": "Student Academic Risk Prediction API is running",
        "endpoints": ["/", "/health", "/predict"],
    })


@app.get("/health")
def health():
    return jsonify({"status": "healthy"})


@app.post("/predict")
def predict():
    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify({
            "error": "Send a JSON object containing student features."
        }), 400

    missing = [feature for feature in FEATURES if feature not in data]
    if missing:
        return jsonify({
            "error": "Missing required features.",
            "missing_features": missing,
        }), 400

    values = []

    for feature in FEATURES:
        value = data[feature]

        if feature in BINARY_COLUMNS:
            # Accept either yes/no or 1/0 for binary features
            if isinstance(value, str):
                value = value.strip().lower()

                if value == "yes":
                    value = 1
                elif value == "no":
                    value = 0

            if value not in (0, 1) or isinstance(value, bool):
                return jsonify({
                    "error": f"{feature} must be yes/no or 1/0."
                }), 400

        try:
            numeric_value = float(value)
        except (TypeError, ValueError):
            return jsonify({
                "error": f"{feature} must be numeric or a valid yes/no value."
            }), 400

        if not np.isfinite(numeric_value):
            return jsonify({
                "error": f"{feature} must be a finite number."
            }), 400

        values.append(numeric_value)

    X = np.array(values, dtype=float).reshape(1, -1)

    # Apply the same standardization used during model training
    X_scaled = (X - MEAN) / STD

    # Predict probability using the scratch-trained model parameters
    linear_output = X_scaled @ WEIGHTS + BIAS
    risk_probability = float(sigmoid(linear_output)[0])

    prediction = int(risk_probability >= THRESHOLD)

    return jsonify({
        "prediction": prediction,
        "risk_label": "At Risk" if prediction == 1 else "Not at Risk",
        "risk_probability": round(risk_probability, 4),
        "threshold": THRESHOLD,
        "message": (
            "The model flags this student for further review."
            if prediction == 1
            else "The model does not flag this student at the selected threshold."
        ),
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)
