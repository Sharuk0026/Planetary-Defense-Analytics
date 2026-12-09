
import numpy as np
import pandas as pd
import joblib
from pathlib import Path

# Load the saved classification model
MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "bestmodel"
    / "random_forest_classifier.pkl"
)

saved_artifact = joblib.load(MODEL_PATH)

loaded_model = saved_artifact["model"]
THRESHOLD = saved_artifact["threshold"]
FEATURE_NAMES = saved_artifact["features"]


def predict_asteroid_classification(raw_data):

    data = raw_data.copy()

    required_columns = ["H", "e", "a", "i", "n", "om", "w", "ma"]

    missing_columns = [
        col for col in required_columns if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    # Keep rows with valid semi-major axis values
    valid_rows = (
        data["a"].notna()
        & (data["a"] > 0)
    )

    data = data.loc[valid_rows].copy()

    if data.empty:
        raise ValueError("No valid asteroid records available.")

    # Create model features
    features = pd.DataFrame(index=data.index)

    features["H"] = data["H"]
    features["e"] = data["e"]

    # Apply the same log transformations used during training
    features["a"] = np.log1p(data["a"])
    features["i"] = data["i"]
    features["n"] = np.log1p(data["n"])

    # Convert orbital angles into sine and cosine features
    features["om_sin"] = np.sin(np.deg2rad(data["om"]))
    features["om_cos"] = np.cos(np.deg2rad(data["om"]))

    features["w_sin"] = np.sin(np.deg2rad(data["w"]))
    features["w_cos"] = np.cos(np.deg2rad(data["w"]))

    features["ma_sin"] = np.sin(np.deg2rad(data["ma"]))
    features["ma_cos"] = np.cos(np.deg2rad(data["ma"]))

    # Maintain the exact feature order used during training
    features = features[FEATURE_NAMES]

    # Generate predictions
    probabilities = loaded_model.predict_proba(features)[:, 1]

    predictions = (probabilities >= THRESHOLD).astype(int)

    # Prepare prediction results
    results = pd.DataFrame({
        "PHA_Probability": probabilities,
        "PHA_Prediction": predictions,
        "Classification": [
            "Potentially Hazardous" if p == 1
            else "Not Potentially Hazardous"
            for p in predictions
        ]
    }, index=data.index)

    return results

