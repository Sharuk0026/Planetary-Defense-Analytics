
import numpy as np
import pandas as pd
import joblib

from huggingface_hub import hf_hub_download


# Download and load the hybrid regression model from Hugging Face
MODEL_PATH = hf_hub_download(
    repo_id="Sharuk0026/planetary-defense-regression",
    filename="hybrid_random_forest_regressor.pkl"
)

saved_artifact = joblib.load(MODEL_PATH)

loaded_model = saved_artifact["model"]
FEATURE_NAMES = saved_artifact["feature_names"]


def predict_asteroid_diameter(raw_data):

    data = raw_data.copy()

    required_columns = [
        "H", "albedo", "e", "a", "i", "n", "om", "w", "ma"
    ]

    missing_columns = [
        col for col in required_columns if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Validate inputs required for the physical formula
    valid_rows = (
        data["H"].notna()
        & data["albedo"].notna()
        & (data["albedo"] > 0)
    )

    data = data.loc[valid_rows].copy()

    if data.empty:
        raise ValueError("No valid rows available for prediction.")

    # Calculate physics-based diameter
    data["Physical_Diameter"] = (
        1329 / np.sqrt(data["albedo"])
    ) * (10 ** (-data["H"] / 5))

    # Feature engineering
    features = pd.DataFrame(index=data.index)

    features["H"] = data["H"]
    features["albedo"] = data["albedo"]
    features["e"] = data["e"]
    features["a"] = data["a"]
    features["i"] = data["i"]
    features["n"] = data["n"]

    features["om_sin"] = np.sin(np.deg2rad(data["om"]))
    features["om_cos"] = np.cos(np.deg2rad(data["om"]))

    features["w_sin"] = np.sin(np.deg2rad(data["w"]))
    features["w_cos"] = np.cos(np.deg2rad(data["w"]))

    features["ma_sin"] = np.sin(np.deg2rad(data["ma"]))
    features["ma_cos"] = np.cos(np.deg2rad(data["ma"]))

    features["Physical_Diameter"] = data["Physical_Diameter"]

    # Maintain the original training feature order
    features = features[FEATURE_NAMES]

    # Predict residual corrections
    predicted_residual = loaded_model.predict(features)

    # Calculate final diameter
    final_diameter = (
        data["Physical_Diameter"].values
        + predicted_residual
    )

    # Return predictions
    results = pd.DataFrame({
        "Physical_Diameter": data["Physical_Diameter"],
        "Predicted_Residual": predicted_residual,
        "Predicted_Diameter": final_diameter
    }, index=data.index)

    return results
