import math
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

MODEL_PATH = (
    Path(__file__).resolve().parent
    / "ml"
    / "models"
    / "weather_prediction_gradient_boosting_regressor.joblib"
)

FEATURE_RANGES = {
    "Temperature (C)": (-100.0, 100.0),
    "Apparent Temperature (C)": (-100.0, 100.0),
    "Humidity": (0.0, 1.0),
    "Wind Speed (km/h)": (0.0, 300.0),
    "Wind Bearing (degrees)": (0.0, 360.0),
    "Visibility (km)": (0.0, 500.0),
    "Pressure (millibars)": (500.0, 1100.0),
}
FIXED_FEATURE_VALUES = {
    "Loud Cover": 0.0,
}


def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Weather model not found: {MODEL_PATH}. Run src/ml/train.py first."
        )
    return joblib.load(MODEL_PATH)


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/api/ai/predict', methods=['POST'])
def predict_weather():
    if not request.is_json:
        return jsonify({
            "error": "Content-Type must be application/json."
        }), 415

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({
            "error": "Request body must be a JSON object."
        }), 400

    required_fields = set(FEATURE_RANGES)
    missing_fields = sorted(required_fields - set(payload))
    if missing_fields:
        return jsonify({
            "error": "Missing required fields.",
            "missing_fields": missing_fields,
        }), 400

    allowed_fields = set(FEATURE_RANGES) | set(FIXED_FEATURE_VALUES)
    unknown_fields = sorted(set(payload) - allowed_fields)
    if unknown_fields:
        return jsonify({
            "error": "Unknown fields.",
            "unknown_fields": unknown_fields,
        }), 400

    values = FIXED_FEATURE_VALUES.copy()
    validation_errors = {}
    for field, (minimum, maximum) in FEATURE_RANGES.items():
        value = payload[field]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            validation_errors[field] = "Must be a JSON number."
            continue

        value = float(value)
        if not math.isfinite(value):
            validation_errors[field] = "Must be a finite number."
        elif value < minimum or value > maximum:
            validation_errors[field] = (
                f"Must be between {minimum:g} and {maximum:g}."
            )
        else:
            values[field] = value

    if validation_errors:
        return jsonify({
            "error": "Invalid weather values.",
            "validation_errors": validation_errors,
        }), 400

    try:
        artifact = load_model()
        model = artifact["model"]
        feature_columns = artifact["feature_columns"]
        target_columns = artifact["target_columns"]
        features = pd.DataFrame(
            [[values[column] for column in feature_columns]],
            columns=feature_columns,
        )
        prediction = model.predict(features)[0]
    except FileNotFoundError as error:
        return jsonify({"error": str(error)}), 503
    except Exception:
        app.logger.exception("Weather prediction failed")
        return jsonify({"error": "Unable to generate a weather prediction."}), 500

    return jsonify({
        "prediction": {
            column: float(value)
            for column, value in zip(target_columns, prediction)
        }
    })