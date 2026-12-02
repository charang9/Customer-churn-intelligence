
# ==========================================
# IMPORT LIBRARIES
# ==========================================

import pandas as pd
import shap
import matplotlib.pyplot as plt

from sqlalchemy import text
from db_connection import engine

from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)


# ==========================================
# STEP 1: LOAD DATA FROM MYSQL
# ==========================================

with engine.connect() as connection:
    df = pd.read_sql(
        text("SELECT * FROM telco_customers"),
        connection
    )

print("Total customers:", len(df))


# ==========================================
# STEP 2: DATA CLEANING
# ==========================================

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

# Customers with zero tenure have no total charges
df.loc[
    (df["tenure"] == 0) & df["TotalCharges"].isna(),
    "TotalCharges"
] = 0

# Remove rows with missing target values
df = df.dropna(subset=["Churn"])

# Convert target into binary values
# Yes = 1, No = 0
y = df["Churn"].map({"Yes": 1, "No": 0})

if y.isna().any():
    raise ValueError("Unexpected values in Churn column")

y = y.astype(int)

# Remove customer ID and target from features
X = df.drop(columns=["customerID", "Churn"])

print("Features:", X.shape[1])


# ==========================================
# STEP 3: TRAIN / VALIDATION / TEST SPLIT
# ==========================================

# First split: 80% development, 20% testing
X_dev, X_test, y_dev, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Second split: training and validation
X_train, X_val, y_train, y_val = train_test_split(
    X_dev,
    y_dev,
    test_size=0.25,
    random_state=42,
    stratify=y_dev
)

print("\nDataset sizes:")
print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)


# ==========================================
# STEP 4: DATA PREPROCESSING
# ==========================================

categorical_columns = X_train.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()

numerical_columns = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

# Numerical preprocessing
numeric_transformer = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler()
)

# Categorical preprocessing
categorical_transformer = make_pipeline(
    SimpleImputer(strategy="most_frequent"),
    OneHotEncoder(handle_unknown="ignore")
)

# Combine numerical and categorical preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            numeric_transformer,
            numerical_columns
        ),
        (
            "cat",
            categorical_transformer,
            categorical_columns
        )
    ]
)


# ==========================================
# STEP 5: CREATE MACHINE LEARNING MODELS
# ==========================================

models = {

    "Logistic Regression": make_pipeline(
        clone(preprocessor),
        LogisticRegression(
            max_iter=2000
        )
    ),

    "Random Forest": make_pipeline(
        clone(preprocessor),
        RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=42
        )
    ),

    "XGBoost": make_pipeline(
        clone(preprocessor),
        XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            random_state=42,
            eval_metric="logloss"
        )
    )
}


# ==========================================
# STEP 6: TRAIN AND VALIDATE MODELS
# ==========================================

validation_results = []

for name, model in models.items():

    print("\nTraining:", name)

    # Train the model
    model.fit(X_train, y_train)

    # Predict on validation data
    val_pred = model.predict(X_val)

    val_prob = model.predict_proba(
        X_val
    )[:, 1]

    # Calculate evaluation metrics
    validation_results.append({

        "Model": name,

        "Accuracy": accuracy_score(
            y_val, val_pred
        ),

        "Precision": precision_score(
            y_val, val_pred, zero_division=0
        ),

        "Recall": recall_score(
            y_val, val_pred, zero_division=0
        ),

        "F1": f1_score(
            y_val, val_pred, zero_division=0
        ),

        "ROC-AUC": roc_auc_score(
            y_val, val_prob
        )
    })


results_df = pd.DataFrame(validation_results)

print("\nMODEL VALIDATION COMPARISON:")
print(results_df.round(4).to_string(index=False))


# ==========================================
# STEP 7: XGBOOST THRESHOLD OPTIMIZATION
# ==========================================

xgb_model = models["XGBoost"]

# Predict probabilities on validation data
xgb_val_prob = xgb_model.predict_proba(
    X_val
)[:, 1]

threshold_results = []

for threshold in [0.3, 0.4, 0.5, 0.6]:

    predictions = (
        xgb_val_prob >= threshold
    ).astype(int)

    threshold_results.append({

        "Threshold": threshold,

        "Precision": precision_score(
            y_val,
            predictions,
            zero_division=0
        ),

        "Recall": recall_score(
            y_val,
            predictions,
            zero_division=0
        ),

        "F1": f1_score(
            y_val,
            predictions,
            zero_division=0
        )
    })


threshold_df = pd.DataFrame(threshold_results)

print("\nXGBOOST VALIDATION THRESHOLDS:")
print(threshold_df.round(4).to_string(index=False))


# ==========================================
# STEP 8: SELECT BEST THRESHOLD
# ==========================================

# Select threshold with highest F1-score
best_row = threshold_df.loc[
    threshold_df["F1"].idxmax()
]

best_threshold = float(best_row["Threshold"])

print(
    "\nSelected XGBoost threshold:",
    best_threshold
)


# ==========================================
# STEP 9: FINAL MODEL TRAINING
# ==========================================

# Combine training and validation data
# Refit XGBoost using all development data

xgb_model.fit(X_dev, y_dev)


# ==========================================
# STEP 10: FINAL TEST EVALUATION
# ==========================================

test_prob = xgb_model.predict_proba(
    X_test
)[:, 1]

test_pred = (
    test_prob >= best_threshold
).astype(int)

print("\nFINAL XGBOOST TEST RESULTS:")

print(
    "Accuracy:",
    round(accuracy_score(y_test, test_pred), 4)
)

print(
    "Precision:",
    round(
        precision_score(
            y_test, test_pred, zero_division=0
        ), 4
    )
)

print(
    "Recall:",
    round(
        recall_score(
            y_test, test_pred, zero_division=0
        ), 4
    )
)

print(
    "F1-score:",
    round(
        f1_score(
            y_test, test_pred, zero_division=0
        ), 4
    )
)

print(
    "ROC-AUC:",
    round(roc_auc_score(y_test, test_prob), 4)
)

print("\nClassification Report:")
print(
    classification_report(
        y_test, test_pred, zero_division=0
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, test_pred))


# ==========================================
# STEP 11: SHAP PREPARATION
# ==========================================

print("\nGenerating SHAP explanations...")

# Extract trained XGBoost classifier
xgb_classifier = xgb_model.named_steps[
    "xgbclassifier"
]

# Extract fitted preprocessing pipeline
preprocessing = xgb_model.named_steps[
    "columntransformer"
]

# Transform test data
X_test_transformed = preprocessing.transform(
    X_test
)

# Convert sparse matrix to dense array if required
if hasattr(X_test_transformed, "toarray"):
    X_test_transformed = (
        X_test_transformed.toarray()
    )

# Get transformed feature names
feature_names = preprocessing.get_feature_names_out()

# Create DataFrame with proper feature names
X_test_shap = pd.DataFrame(
    X_test_transformed,
    columns=feature_names,
    index=X_test.index
)

# Create SHAP explainer
explainer = shap.TreeExplainer(xgb_classifier)

# Calculate SHAP values
shap_values = explainer(X_test_shap)


# ==========================================
# STEP 12: GLOBAL SHAP EXPLAINABILITY
# ==========================================

print("\nDisplaying SHAP Summary Plot...")

shap.summary_plot(
    shap_values.values,
    X_test_shap,
    show=False
)

plt.tight_layout()
plt.show()


# ==========================================
# STEP 13: INDIVIDUAL CUSTOMER PREDICTION
# ==========================================

# Select the first customer from test data
customer_index = 0

customer = X_test.iloc[[customer_index]]

# Retrieve original customer ID
customer_id = df.loc[
    customer.index[0],
    "customerID"
]

# Calculate churn probability
customer_probability = xgb_model.predict_proba(
    customer
)[0, 1]

# Classify customer using selected threshold
customer_prediction = int(
    customer_probability >= best_threshold
)

print("\n==========================================")
print("INDIVIDUAL CUSTOMER CHURN PREDICTION")
print("==========================================")

print("\nCustomer ID:", customer_id)

print("\nCustomer Details:")
print(customer.iloc[0])

print(
    "\nChurn Probability:",
    round(customer_probability * 100, 2),
    "%"
)

print("Classification Threshold:", best_threshold)

if customer_prediction == 1:
    print("Prediction: Likely to Churn")
else:
    print("Prediction: Unlikely to Churn")

print(
    "Actual Churn:",
    "Yes" if y_test.iloc[customer_index] == 1 else "No"
)


# ==========================================
# STEP 14: INDIVIDUAL SHAP WATERFALL PLOT
# ==========================================

print("\nDisplaying Customer SHAP Waterfall Plot...")

shap.plots.waterfall(
    shap_values[customer_index],
    max_display=12,
    show=False
)

plt.tight_layout()
plt.show()

print("\nSHAP explanation completed successfully.")


# ==========================================
# STEP 15: CUSTOMER RISK SEGMENTATION
# ==========================================

def classify_risk(probability):

    if probability < 0.30:
        return "Low Risk"

    elif probability < 0.60:
        return "Medium Risk"

    else:
        return "High Risk"


# Create customer risk DataFrame
risk_df = pd.DataFrame({

    "CustomerID": df.loc[
        X_test.index, "customerID"
    ].values,

    "Churn_Probability": test_prob,

    "Actual_Churn": y_test.values,

    "Predicted_Churn": test_pred
})

# Assign risk categories
risk_df["Risk_Category"] = (
    risk_df["Churn_Probability"].apply(classify_risk)
)

# Sort customers by highest risk
risk_df = risk_df.sort_values(
    by="Churn_Probability",
    ascending=False
)

print("\nCUSTOMER RISK DISTRIBUTION:")
print(risk_df["Risk_Category"].value_counts())

print("\nTOP 10 HIGH-RISK CUSTOMERS:")
print(
    risk_df[
        risk_df["Risk_Category"] == "High Risk"
    ].head(10).to_string(index=False)
)

# ==========================================
# STEP 16: TOP 30% CHURN CAPTURE
# ==========================================

import math

# Total number of test customers
total_customers = len(risk_df)

# Calculate top 30% customer count
top_30_count = math.ceil(total_customers * 0.30)

# Select highest-risk customers
top_30_customers = risk_df.head(top_30_count)

# Total actual churners
total_churners = risk_df["Actual_Churn"].sum()

# Actual churners captured in top 30%
captured_churners = top_30_customers["Actual_Churn"].sum()

# Calculate churn capture percentage
capture_rate = (captured_churners / total_churners) * 100

print("\nRETENTION INTELLIGENCE RESULTS:")

print("Total Customers:", total_customers)
print("Top 30% Customers:", top_30_count)
print("Total Actual Churners:", total_churners)
print("Captured Churners:", captured_churners)
print("Churn Capture Rate:", round(capture_rate, 2), "%")

# ==========================================
# STEP 17: SAVE TRAINED MODEL
# ==========================================

import joblib
import os

# Create models folder
os.makedirs("models", exist_ok=True)

# Store model and prediction settings
model_artifact = {
    "model": xgb_model,
    "threshold": best_threshold,
    "features": X.columns.tolist()
}

# Save model artifact
joblib.dump(
    model_artifact,
    "models/churn_model.pkl"
)

print("\nModel saved successfully!")
print("Location: models/churn_model.pkl")