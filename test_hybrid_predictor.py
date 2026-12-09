
import pandas as pd

from models.hybrid_predictor import predict_asteroid_diameter

asteroid_data = pd.DataFrame([
    {
        "H": 10.0,
        "albedo": 0.15,
        "e": 0.2,
        "a": 2.5,
        "i": 10.0,
        "n": 0.25,
        "om": 80.0,
        "w": 150.0,
        "ma": 45.0
    }
])

predictions = predict_asteroid_diameter(asteroid_data)

print("Custom Asteroid Prediction")
print("--------------------------")
print(predictions.round(4))
