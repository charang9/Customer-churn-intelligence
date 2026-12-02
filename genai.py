import requests
import json
import os

OLLAMA_URL = os.getenv(
    "OLLAMA_URL",
    "http://localhost:11434/api/generate"
)

MODEL_NAME = "qwen2.5:1.5b"


def generate_recommendations(customer, prediction):

    # Exclude demographic attributes from the LLM prompt
    excluded = {"gender", "seniorcitizen"}

    customer_context = {
        key: value
        for key, value in customer.items()
        if key.lower() not in excluded
    }

    top_factors = [
        factor
        for factor in prediction["top_factors"]
        if not any(
            name in factor["feature"].lower()
            for name in excluded
        )
    ]

    prompt = f"""
    You are a telecom customer retention specialist.

    Customer information:
    {json.dumps(customer_context, indent=2)}

    Machine learning prediction:
    Churn probability: {prediction["churn_probability"]}%
    Risk level: {prediction["risk_level"]}

    SHAP explanation:
    {json.dumps(top_factors, indent=2)}

    Generate exactly 3 personalized customer
    retention recommendations.

    Instructions:
    - Use simple and professional English.
    - Base recommendations on supplied information.
    - Treat SHAP factors as model explanations, not causes.
    - Do not invent prices, discounts or available plans.
    - Do not discriminate based on gender or age.
    - Do not guarantee that the customer will stay.
    - Keep recommendations concise and actionable.
    - Give each recommendation a short heading.
    """

    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "keep_alive": 0,
        "options": {
            "temperature": 0.3,
            "num_predict": 300,
            "num_ctx": 2048
        }
    }

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=180
    )

    response.raise_for_status()

    result = response.json()

    recommendations = result["response"].strip()

    if not recommendations:
        raise ValueError("The LLM returned an empty response.")

    return recommendations