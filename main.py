from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from typing import Literal
from pathlib import Path
from sqlalchemy.exc import SQLAlchemyError

import joblib
import pandas as pd
import shap
import requests

from genai import generate_recommendations

from history import (
    save_prediction,
    save_recommendations,
    get_prediction_history,
    get_prediction_by_id,
    get_prediction_count
)


# ==========================================
# FASTAPI CONFIGURATION
# ==========================================

app = FastAPI(
    title="Customer Churn Intelligence API",
    description="Machine Learning, SHAP, GenAI and MySQL",
    version="4.0"
)


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

artifact = joblib.load(
    BASE_DIR / "models" / "churn_model.pkl"
)

model = artifact["model"]

threshold = artifact["threshold"]

features = artifact["features"]


# ==========================================
# SHAP CONFIGURATION
# ==========================================

preprocessing = model.named_steps["columntransformer"]

xgb_classifier = model.named_steps["xgbclassifier"]

explainer = shap.TreeExplainer(xgb_classifier)


# ==========================================
# CUSTOMER INPUT SCHEMA
# ==========================================

YesNo = Literal["Yes", "No"]

InternetAddon = Literal[
    "Yes",
    "No",
    "No internet service"
]


class Customer(BaseModel):

    gender: Literal["Male", "Female"]

    SeniorCitizen: Literal[0, 1]

    Partner: YesNo

    Dependents: YesNo

    tenure: int = Field(ge=0, le=72)

    PhoneService: YesNo

    MultipleLines: Literal[
        "Yes",
        "No",
        "No phone service"
    ]

    InternetService: Literal[
        "DSL",
        "Fiber optic",
        "No"
    ]

    OnlineSecurity: InternetAddon

    OnlineBackup: InternetAddon

    DeviceProtection: InternetAddon

    TechSupport: InternetAddon

    StreamingTV: InternetAddon

    StreamingMovies: InternetAddon

    Contract: Literal[
        "Month-to-month",
        "One year",
        "Two year"
    ]

    PaperlessBilling: YesNo

    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]

    MonthlyCharges: float = Field(
        ge=0,
        allow_inf_nan=False
    )

    TotalCharges: float = Field(
        ge=0,
        allow_inf_nan=False
    )


# ==========================================
# RECOMMENDATION INPUT SCHEMA
# ==========================================

class RecommendationRequest(BaseModel):

    prediction_id: int = Field(gt=0)


# ==========================================
# INPUT CONSISTENCY VALIDATION
# ==========================================

def validate_customer(customer):

    if (
        customer.PhoneService == "No"
        and customer.MultipleLines != "No phone service"
    ):

        raise HTTPException(
            status_code=422,
            detail="MultipleLines must be No phone service."
        )

    if (
        customer.PhoneService == "Yes"
        and customer.MultipleLines == "No phone service"
    ):

        raise HTTPException(
            status_code=422,
            detail="Select Yes or No for MultipleLines."
        )

    internet_features = [
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies"
    ]

    for feature in internet_features:

        value = getattr(customer, feature)

        if (
            customer.InternetService == "No"
            and value != "No internet service"
        ):

            raise HTTPException(
                status_code=422,
                detail=f"{feature} must be No internet service."
            )

        if (
            customer.InternetService != "No"
            and value == "No internet service"
        ):

            raise HTTPException(
                status_code=422,
                detail=f"Select Yes or No for {feature}."
            )


# ==========================================
# HOME ENDPOINT
# ==========================================

@app.get("/")
def home():

    return {
        "message": "Customer Churn Intelligence API is running",
        "genai": "Ollama - Qwen2.5 1.5B",
        "database": "MySQL"
    }


# ==========================================
# MODEL INFORMATION
# ==========================================

@app.get("/model-info")
def model_info():

    return {
        "model": "XGBoost",
        "threshold": float(threshold),
        "total_features": len(features),
        "llm": "Qwen2.5 1.5B",
        "llm_provider": "Ollama"
    }


# ==========================================
# PREDICTION AND SHAP FUNCTION
# ==========================================

def calculate_prediction(customer):

    validate_customer(customer)

    customer_df = pd.DataFrame(
        [customer.model_dump()]
    )[features]

    probability = float(
        model.predict_proba(customer_df)[0, 1]
    )

    prediction = int(
        probability >= threshold
    )


    # Risk classification

    if probability < threshold:

        risk = "Low Risk"

    elif probability < 0.60:

        risk = "Medium Risk"

    else:

        risk = "High Risk"


    # Transform customer data

    transformed_data = preprocessing.transform(
        customer_df
    )

    if hasattr(transformed_data, "toarray"):

        transformed_data = transformed_data.toarray()


    # SHAP explanations

    feature_names = preprocessing.get_feature_names_out()

    shap_values = explainer(transformed_data)

    explanation_df = pd.DataFrame({
        "feature": feature_names,
        "shap_value": shap_values.values[0]
    })

    explanation_df["importance"] = (
        explanation_df["shap_value"].abs()
    )

    top_features = explanation_df.sort_values(
        "importance",
        ascending=False
    ).head(5)

    explanations = []

    for _, row in top_features.iterrows():

        shap_value = float(row["shap_value"])

        if shap_value > 0:

            impact = "Increases churn risk"

        elif shap_value < 0:

            impact = "Decreases churn risk"

        else:

            impact = "No impact"

        explanations.append({
            "feature": row["feature"],
            "shap_value": round(shap_value, 4),
            "impact": impact
        })

    return {
        "churn_probability": round(
            probability * 100, 2
        ),

        "prediction": (
            "Likely to Churn"
            if prediction
            else "Not Likely to Churn"
        ),

        "risk_level": risk,

        "top_factors": explanations
    }


# ==========================================
# PREDICT AND SAVE TO MYSQL
# ==========================================

@app.post("/predict")
def predict(customer: Customer):

    prediction_result = calculate_prediction(customer)

    try:

        prediction_id = save_prediction(
            customer.model_dump(),
            prediction_result
        )

    except SQLAlchemyError:

        raise HTTPException(
            status_code=503,
            detail="Unable to save prediction to MySQL."
        )

    return {
        **prediction_result,
        "prediction_id": prediction_id
    }


# ==========================================
# GENERATE AND SAVE AI RECOMMENDATIONS
# ==========================================

@app.post("/recommend")
def recommend(request: RecommendationRequest):

    try:

        record = get_prediction_by_id(
            request.prediction_id
        )

        if record is None:

            raise HTTPException(
                status_code=404,
                detail="Prediction record not found."
            )

        customer = record["customer_details"]

        prediction_result = {
            "churn_probability":
                record["churn_probability"],

            "prediction":
                record["prediction"],

            "risk_level":
                record["risk_level"],

            "top_factors":
                record["shap_factors"]
        }


        # Reuse existing AI recommendations

        recommendations = record["ai_recommendations"]

        if not recommendations:

            recommendations = generate_recommendations(
                customer,
                prediction_result
            )

            updated = save_recommendations(
                request.prediction_id,
                recommendations
            )

            if updated == 0:

                raise HTTPException(
                    status_code=404,
                    detail="Prediction record no longer exists."
                )

        return {
            **prediction_result,

            "prediction_id": request.prediction_id,

            "ai_recommendations": recommendations,

            "llm_model": "Qwen2.5 1.5B",

            "provider": "Ollama",

            "disclaimer": (
                "AI-generated suggestions require "
                "business review before implementation."
            )
        }

    except requests.exceptions.Timeout:

        raise HTTPException(
            status_code=504,
            detail="AI generation timed out."
        )

    except requests.exceptions.ConnectionError:

        raise HTTPException(
            status_code=503,
            detail="Ollama is not running."
        )

    except requests.exceptions.RequestException:

        raise HTTPException(
            status_code=502,
            detail="Ollama could not generate recommendations."
        )

    except SQLAlchemyError:

        raise HTTPException(
            status_code=503,
            detail="Unable to access prediction history."
        )

    except (ValueError, KeyError):

        raise HTTPException(
            status_code=502,
            detail="Invalid data or AI response."
        )


# ==========================================
# RETRIEVE PREDICTION HISTORY
# ==========================================

@app.get("/history")
def history(
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0)
):

    try:

        records = get_prediction_history(
            limit=limit,
            offset=offset
        )

        return {
            "total_records": get_prediction_count(),
            "returned_records": len(records),
            "limit": limit,
            "offset": offset,
            "records": records
        }

    except SQLAlchemyError:

        raise HTTPException(
            status_code=503,
            detail="Unable to retrieve prediction history."
        )


# ==========================================
# RETRIEVE INDIVIDUAL PREDICTION
# ==========================================

@app.get("/history/{prediction_id}")
def individual_history(prediction_id: int):

    try:

        record = get_prediction_by_id(prediction_id)

        if record is None:

            raise HTTPException(
                status_code=404,
                detail="Prediction record not found."
            )

        return record

    except SQLAlchemyError:

        raise HTTPException(
            status_code=503,
            detail="Unable to retrieve prediction record."
        )

# ==========================================
# BULK PREDICTION (PREVIEW, NO DATABASE WRITES)
# ==========================================

class BulkPredictionRequest(BaseModel):
    customers: list[Customer] = Field(min_length=1, max_length=1000)


@app.post("/bulk-predict")
def bulk_predict(request: BulkPredictionRequest):
    # Validate all records before running the model.
    for index, customer in enumerate(request.customers, start=1):
        try:
            validate_customer(customer)
        except HTTPException as exc:
            raise HTTPException(
                status_code=422,
                detail={"row": index, "message": exc.detail}
            ) from exc

    customer_df = pd.DataFrame(
        [customer.model_dump() for customer in request.customers]
    )[features]

    # One batch inference call instead of one call per customer.
    probabilities = model.predict_proba(customer_df)[:, 1]
    results = []
    counts = {"High Risk": 0, "Medium Risk": 0, "Low Risk": 0}

    for index, probability in enumerate(probabilities, start=1):
        probability = float(probability)
        if probability < threshold:
            risk = "Low Risk"
        elif probability < 0.60:
            risk = "Medium Risk"
        else:
            risk = "High Risk"

        counts[risk] += 1
        results.append({
            "row_number": index,
            "churn_probability": round(probability * 100, 2),
            "prediction": ("Likely to Churn" if probability >= threshold
                           else "Not Likely to Churn"),
            "risk_level": risk
        })

    return {
        "total_predictions": len(results),
        "average_churn_probability": round(float(probabilities.mean()) * 100, 2),
        "risk_counts": counts,
        "saved_to_database": False,
        "results": results
    }
