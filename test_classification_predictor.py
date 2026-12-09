
import pandas as pd

from models.classification_predictor import predict_asteroid_classification

# Load the complete dataset
dataset = pd.read_csv(
    "dataset/pha_dataset.csv",
    low_memory=False
)

# Select 10 asteroids actually labelled as PHA
asteroid_data = dataset[
    dataset["pha"].astype(str).str.upper() == "Y"
].head(10)

print("Actual PHA Labels:")
print(asteroid_data["pha"].tolist())

# Generate predictions
predictions = predict_asteroid_classification(asteroid_data)

print("\nPHA Classification Test")
print("-----------------------")
print(predictions)

# Inspect probability values
print("\nProbability Details:")
print("Minimum:", predictions["PHA_Probability"].min())
print("Maximum:", predictions["PHA_Probability"].max())
print("Unique probabilities:", predictions["PHA_Probability"].unique())

# Compare actual labels with predicted labels
print("\nActual vs Predicted:")
print(pd.DataFrame({
    "Actual": asteroid_data["pha"],
    "Predicted": predictions["Classification"],
    "Probability": predictions["PHA_Probability"]
}))
