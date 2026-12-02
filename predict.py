import joblib
import pandas as pd

# Load saved model
artifact = joblib.load("models/churn_model.pkl")

model = artifact["model"]
threshold = artifact["threshold"]
features = artifact["features"]

print("Model loaded successfully!")

# Sample customer details
customer = {
    "gender": "Male",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 3,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 95.0,
    "TotalCharges": 285.0
}

# Convert customer details into DataFrame
customer_df = pd.DataFrame([customer])

# Arrange columns in correct order
customer_df = customer_df[features]

# Predict churn probability
probability = model.predict_proba(customer_df)[0, 1]

# Predict churn using saved threshold
prediction = int(probability >= threshold)

# Determine risk category
if probability < threshold:
    risk = "Low Risk"
elif probability < 0.60:
    risk = "Medium Risk"
else:
    risk = "High Risk"

# Display results
print("\nCUSTOMER CHURN PREDICTION")
print("Churn Probability:", round(probability * 100, 2), "%")
print("Prediction:", "Likely to Churn" if prediction == 1 else "Unlikely to Churn")
print("Risk Category:", risk)