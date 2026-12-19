
import joblib
import pandas as pd

# Load trained model
model = joblib.load("outputs/heart_disease_model.pkl")

# Load scaler
scaler = joblib.load("outputs/scaler.pkl")

# Sample demonstration input
patient = pd.DataFrame(
    [[50, 1, 10, 200, 130, 85]],
    columns=[
        "age",
        "Sex_male",
        "cigsPerDay",
        "totChol",
        "sysBP",
        "glucose"
    ]
)

# Scale input
patient_scaled = scaler.transform(patient)

# Predict


prediction = model.predict(patient_scaled)

probability = model.predict_proba(patient_scaled)[0][1]
print("\nPrediction:", prediction[0])
print("Estimated model probability:", round(probability, 4))
if prediction[0] == 1:
    print("Predicted class: 1")
else:
    print("Predicted class: 0")
