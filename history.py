import json
from sqlalchemy import text
from db_connection import engine


# ==========================================
# SAVE NEW PREDICTION
# ==========================================

def save_prediction(customer, prediction):

    query = text("""
        INSERT INTO prediction_history (
            customer_details,
            churn_probability,
            prediction,
            risk_level,
            shap_factors
        )
        VALUES (
            :customer_details,
            :churn_probability,
            :prediction,
            :risk_level,
            :shap_factors
        )
    """)

    with engine.begin() as connection:

        result = connection.execute(
            query,
            {
                "customer_details": json.dumps(customer),
                "churn_probability":
                    prediction["churn_probability"],
                "prediction":
                    prediction["prediction"],
                "risk_level":
                    prediction["risk_level"],
                "shap_factors":
                    json.dumps(prediction["top_factors"])
            }
        )

        prediction_id = int(result.lastrowid)

    return prediction_id


# ==========================================
# CONVERT DATABASE RECORD
# ==========================================

def format_record(row):

    record = dict(row)

    for field in ["customer_details", "shap_factors"]:

        if isinstance(record[field], str):

            record[field] = json.loads(record[field])

    record["churn_probability"] = float(
        record["churn_probability"]
    )

    return record


# ==========================================
# GET INDIVIDUAL PREDICTION
# ==========================================

def get_prediction_by_id(prediction_id):

    query = text("""
        SELECT *
        FROM prediction_history
        WHERE prediction_id = :prediction_id
    """)

    with engine.connect() as connection:

        result = connection.execute(
            query,
            {"prediction_id": prediction_id}
        )

        row = result.mappings().first()

        if row is None:

            return None

        return format_record(row)


# ==========================================
# UPDATE AI RECOMMENDATIONS
# ==========================================

def save_recommendations(prediction_id, recommendations):

    query = text("""
        UPDATE prediction_history
        SET ai_recommendations = :recommendations
        WHERE prediction_id = :prediction_id
    """)

    with engine.begin() as connection:

        result = connection.execute(
            query,
            {
                "recommendations": recommendations,
                "prediction_id": prediction_id
            }
        )

        return result.rowcount


# ==========================================
# RETRIEVE PREDICTION HISTORY
# ==========================================

def get_prediction_history(limit=100, offset=0):

    query = text("""
        SELECT *
        FROM prediction_history
        ORDER BY prediction_id DESC
        LIMIT :limit OFFSET :offset
    """)

    with engine.connect() as connection:

        result = connection.execute(
            query,
            {
                "limit": limit,
                "offset": offset
            }
        )

        return [
            format_record(row)
            for row in result.mappings()
        ]


# ==========================================
# COUNT PREDICTIONS
# ==========================================

def get_prediction_count():

    with engine.connect() as connection:

        result = connection.execute(
            text("SELECT COUNT(*) FROM prediction_history")
        )

        return int(result.scalar_one())


# ==========================================
# TEST DATABASE CONNECTION
# ==========================================

if __name__ == "__main__":

    print(
        "Total prediction records:",
        get_prediction_count()
    )

    print("Database connection successful!")