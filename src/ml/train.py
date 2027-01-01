from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.multioutput import MultiOutputRegressor


ML_DIR = Path(__file__).resolve().parent
DATASET_PATH = ML_DIR / "datasets" / "dataset.csv"
MODELS_DIR = ML_DIR / "models"

NUMERIC_TARGET_COLUMNS = [
    "Temperature (C)",
    "Apparent Temperature (C)",
    "Humidity",
    "Wind Speed (km/h)",
    "Wind Bearing (degrees)",
    "Visibility (km)",
    "Loud Cover",
    "Pressure (millibars)",
]


def load_daily_dataset():
    data = pd.read_csv(DATASET_PATH)
    data["Date"] = pd.to_datetime(data["Formatted Date"], format="mixed", utc=True)
    data["Day"] = data["Date"].dt.tz_localize(None).dt.normalize()

    available_targets = [
        column for column in NUMERIC_TARGET_COLUMNS if column in data.columns
    ]
    if not available_targets:
        raise ValueError("The dataset has none of the expected weather columns.")

    daily = (
        data.groupby("Day", sort=True)[available_targets]
        .mean()
        .dropna()
    )
    if len(daily) < 10:
        raise ValueError("Not enough daily observations to train the weather models.")

    return daily


def chronological_split(features, targets, test_size=0.2):
    split_index = int(len(features) * (1 - test_size))
    if split_index <= 0 or split_index >= len(features):
        raise ValueError("Dataset is too small for a chronological train/test split.")

    return (
        features.iloc[:split_index],
        features.iloc[split_index:],
        targets.iloc[:split_index],
        targets.iloc[split_index:],
    )


def build_model():
    return MultiOutputRegressor(
        GradientBoostingRegressor(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=3,
            random_state=42,
        ),
        n_jobs=-1,
    )


def evaluate_model(model, features, targets):
    predictions = model.predict(features)
    return {
        "MAE": float(mean_absolute_error(targets, predictions)),
        "RMSE": float(mean_squared_error(targets, predictions) ** 0.5),
        "R2": float(r2_score(targets, predictions, multioutput="uniform_average")),
    }


def main():
    daily = load_daily_dataset()
    target_columns = list(daily.columns)

    features = daily.iloc[:-1].copy()
    targets = daily.iloc[1:].copy()
    features = features.iloc[: len(targets)]
    targets.index = features.index

    feature_columns = list(features.columns)
    x_train, x_test, y_train, y_test = chronological_split(features, targets)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model = build_model()
    model.fit(x_train, y_train)

    metrics = evaluate_model(model, x_test, y_test)
    artifact = {
        "model": model,
        "feature_columns": feature_columns,
        "target_columns": target_columns,
        "metrics": metrics,
        "training_rows": len(x_train),
        "test_rows": len(x_test),
    }
    model_path = MODELS_DIR / "weather_prediction_gradient_boosting_regressor.joblib"
    joblib.dump(artifact, model_path)

    print("gradient_boosting_regressor:")
    for metric_name, value in metrics.items():
        print(f"  {metric_name}: {value:.6f}")
    print(f"  saved: {model_path}")


if __name__ == "__main__":
    main()