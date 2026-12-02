# AI-Powered Customer Churn & Retention Intelligence System

**Predict · Explain · Retain**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![MySQL](https://img.shields.io/badge/MySQL-4479A1?logo=mysql&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E) ![XGBoost](https://img.shields.io/badge/XGBoost-ML-orange) ![SHAP](https://img.shields.io/badge/SHAP-Explainable_AI-purple) ![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white) ![Ollama](https://img.shields.io/badge/Ollama-Local_GenAI-black) ![Pytest](https://img.shields.io/badge/Testing-pytest-blue)

An end-to-end machine learning and generative AI application that estimates telecom customer churn risk, explains individual predictions and suggests customer retention actions through an interactive dashboard.

**Status:** Local application implemented; public deployment pending.

## Project overview

Customer churn occurs when customers discontinue a service. Identifying customers with elevated predicted risk can help retention teams prioritize outreach. This project combines historical customer data, supervised classification, explainable AI, a REST API, persistent prediction history and local LLM-generated recommendations.

| Dataset customers | Test ROC-AUC | Churn recall | Top 30% churn capture |
|---:|---:|---:|---:|
| 7,043 | 0.8438 | 75.67% | 65.51% |

## Key features

- Single-customer churn prediction using 19 input features.
- Low, medium and high risk segmentation with an interactive probability gauge.
- SHAP-based individual explanations and global feature analysis.
- On-demand retention recommendations using Ollama and Qwen2.5:1.5b.
- MySQL persistence of single predictions, explanations and generated recommendations.
- Prediction history, analytics, customer details and CSV export.
- Bulk CSV prediction for up to 1,000 customers per request, with downloadable results. Bulk predictions are preview-only and do not enter saved history.
- Input validation, service-consistency checks and automated regression tests.

## Application screenshots

Screenshots from the locally running application using sample customer data.

### 1. Main dashboard

![Customer retention intelligence dashboard](screenshots/01_dashboard.png)

### 2. Customer input

Enter 19 features manually or load one of five editable sample profiles.

![Customer input form](screenshots/02_customer_input.png)

### 3. Churn prediction and SHAP explainability

This example produces a 2.84% estimated churn probability and a low-risk classification. The SHAP chart shows contributions to model log-odds, not causal effects or percentage-point changes. Encoded categorical indicators may be present or absent.

![Customer risk analysis](screenshots/03_churn_prediction.png)

<details>
<summary>View detailed SHAP analysis</summary>

![Detailed SHAP contributions](screenshots/04_shap_explanation.png)

</details>

### 4. Prediction analytics and history

The example shows three saved prediction records retrieved from MySQL via FastAPI. These records are not necessarily unique customers.

![Prediction analytics](screenshots/05_prediction_analytics.png)

### 5. Bulk CSV prediction

A demonstration with 100 sample customers returned an average estimated churn probability of 20.83%, with 6 high-risk, 19 medium-risk and 75 low-risk predictions. These are batch outputs, not model evaluation metrics. Bulk results are not persisted to MySQL.

![Bulk prediction summary](screenshots/07_bulk_summary.png)

<details>
<summary>View CSV upload and filterable prediction results</summary>

![CSV upload and preview](screenshots/06_bulk_upload.png)

![Filterable bulk results and download](screenshots/08_bulk_results.png)

</details>

## System architecture

```mermaid
flowchart TD
    CSV[Historical Telco CSV] --> DB[(MySQL)]
    DB --> TRAIN[Training and validation pipeline]
    TRAIN --> MODEL[Saved XGBoost pipeline and threshold]
    TRAIN --> SHAP[Global and individual SHAP analysis]
    USER[User] --> UI[Streamlit dashboard]
    UI <-->|HTTP / JSON| API[FastAPI]
    MODEL --> API
    API --> EXPLAIN[Individual SHAP explanations]
    API <-->|Single prediction history| DB
    API <-->|On-demand recommendations| LLM[Ollama / Qwen2.5]
    API --> BULK[Bulk prediction preview]
    BULK --> UI
```

## Dataset

IBM Telco Customer Churn sample dataset: a fictional telecom provider's historical customer records.

- 7,043 records; 21 original columns.
- 1,869 churned customers and 5,174 non-churned customers.
- `customerID` is excluded from model inputs; `Churn` is the binary target (Yes = 1, No = 0).
- 19 input features covering demographics, tenure, subscribed services, contract, billing and charges.

| Feature group | Fields |
|---|---|
| Demographics | gender, SeniorCitizen, Partner, Dependents |
| Account | tenure, Contract, PaperlessBilling, PaymentMethod |
| Phone | PhoneService, MultipleLines |
| Internet and add-ons | InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies |
| Charges | MonthlyCharges, TotalCharges |

## Machine learning methodology

1. Load historical data from MySQL using Pandas and SQLAlchemy.
2. Convert `TotalCharges` to numeric; replace missing charges for zero-tenure customers with zero.
3. Stratify data into training (4,225), validation (1,409) and test (1,409) records using random state 42.
4. Fit preprocessing within each model pipeline: median imputation and standard scaling for numeric features; most-frequent imputation and one-hot encoding for categorical features.
5. Benchmark Logistic Regression, Random Forest and XGBoost on validation data.
6. Compare XGBoost classification thresholds of 0.30, 0.40, 0.50 and 0.60; select 0.30 by validation F1-score.
7. Refit XGBoost on combined training and validation data, then evaluate on the test partition.
8. Generate SHAP explanations, risk segments and top-risk churn capture analysis.
9. Save the fitted pipeline, threshold and feature names with Joblib.

### Validation model comparison

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8027 | 0.6579 | 0.5348 | 0.5900 | 0.8360 |
| Random Forest | 0.7544 | 0.5324 | 0.6150 | 0.5707 | 0.8104 |
| XGBoost | 0.8006 | 0.6587 | 0.5160 | 0.5787 | 0.8367 |

These recorded validation results use the default classification threshold. XGBoost was selected for the final pipeline and subsequently threshold-tuned.

### Final test performance

| Metric | Recorded result | Original target |
|---|---:|---:|
| ROC-AUC | 0.8438 | 0.89 |
| Churn recall | 75.67% | 82% |
| Accuracy | 75.37% | — |
| Churn precision | 52.50% | — |
| Churn F1-score | 0.620 | — |
| Top 30% churn capture | 65.51% | 78% |

The original targets were not achieved. Results are recorded from local development, not newly reproduced for this README.

### Confusion matrix

| Actual / predicted | Non-churn | Churn |
|---|---:|---:|
| Non-churn | 779 | 256 |
| Churn | 91 | 283 |

### Retention intelligence

Ranking the 1,409 test customers by predicted churn probability and selecting the highest-risk 423 customers captures 245 of 374 actual churners (65.51%), approximately 2.18 times the expected capture from random selection of 30% of customers. This is a retrospective ranking result, not evidence of actual retention improvement.

| Risk segment | Predicted churn probability |
|---|---|
| Low | Below 30% |
| Medium | 30% to below 60% |
| High | 60% and above |

The 30% classification threshold was selected on validation data; the 60% high-risk boundary is a provisional business rule.

## Explainable AI and GenAI

SHAP TreeExplainer provides global feature importance and individual feature contributions. Factors such as month-to-month contracts, tenure and monthly charges help explain model predictions. SHAP values describe model contributions (log-odds for the tree model), not causal effects or direct percentage-point changes.

The local Qwen2.5:1.5b model receives selected customer context, risk information and SHAP factors to generate three actionable retention suggestions. Recommendations are advisory, not guaranteed outcomes; they should be reviewed before use.

## Technology stack

| Technology | Purpose |
|---|---|
| Python, Pandas, NumPy | Data processing and application logic |
| MySQL, SQLAlchemy, PyMySQL | Database and data access |
| scikit-learn, XGBoost | Preprocessing, training and evaluation |
| SHAP, Matplotlib | Model explainability and training plots |
| Joblib | Model persistence |
| FastAPI, Pydantic, Uvicorn | REST API, validation and serving |
| Streamlit, Plotly | Dashboard and interactive visualization |
| Ollama, Qwen2.5:1.5b | Local generative AI |
| Requests | HTTP communication |
| pytest, TestClient | Automated testing |

## Project structure

```text
customer-churn-intelligence/
├── data/
│   └── telco_customer_churn.csv
├── models/
│   └── churn_model.pkl
├── screenshots/
├── app.py                     # Streamlit dashboard
├── main.py                    # FastAPI backend
├── db_connection.py           # MySQL connection
├── import_data.py             # Historical dataset import
├── trained_model.py  # Final training pipeline
├── predict.py                 # Local prediction example
├── genai.py                   # Retention recommendations
├── history.py                 # Prediction persistence
├── test_data.py               # Data connection checks
├── test_api.py                # Automated tests
├── .env.example               # Configuration template
├── .gitignore
├── requirements.txt
└── README.md
```

## Local installation

Prerequisites: Python compatible with the pinned dependencies (developed using Python 3.14), MySQL Server, Git and optionally Ollama for AI recommendations.

### 1. Clone and install

Clone this repository using its GitHub **Code** menu, then open its root directory in VS Code. In Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

### 2. Configure MySQL

Create the database in MySQL Workbench:

```sql
CREATE DATABASE IF NOT EXISTS churn_intelligence;
USE churn_intelligence;
```

Set your own credentials in `.env`:

```dotenv
MYSQL_USER=root
MYSQL_PASSWORD=your_mysql_password
MYSQL_HOST=localhost
MYSQL_DATABASE=churn_intelligence
OLLAMA_URL=http://localhost:11434/api/generate
CHURN_API_URL=http://127.0.0.1:8000
```

Never commit the actual `.env` file. `CHURN_API_URL` is optional for local use.

Import the historical dataset:

```powershell
python import_data.py
```

The application also requires the `prediction_history` table. The following is a compatible proposed schema based on the application fields; verify against the original database schema before using it for an existing installation.

```sql
CREATE TABLE IF NOT EXISTS prediction_history (
    prediction_id BIGINT AUTO_INCREMENT PRIMARY KEY,
    customer_details JSON NOT NULL,
    churn_probability DECIMAL(5,2) NOT NULL,
    prediction VARCHAR(50) NOT NULL,
    risk_level VARCHAR(30) NOT NULL,
    shap_factors JSON NOT NULL,
    ai_recommendations TEXT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

### 3. Prepare the model

If the trusted, compatible `models/churn_model.pkl` is already available, retraining is optional. Otherwise run:

```powershell
python trained_model.py
```

Close the SHAP plot windows when prompted so the script can finish and save the model. Only load trusted Joblib artifacts.

### 4. Start local GenAI (optional)

Install Ollama from https://ollama.com and run:

```powershell
ollama pull qwen2.5:1.5b
```

Ensure the Ollama service is running (use `ollama serve` if it is not already running). Predictions can run without generating recommendations.

### 5. Start the backend and frontend

Terminal 1 (activated virtual environment):

```powershell
python -m uvicorn main:app --port 8000
```

Terminal 2 (activated virtual environment):

```powershell
python -m streamlit run app.py
```

- Dashboard: http://localhost:8501
- Interactive API documentation: http://localhost:8000/docs

Keep both terminals and MySQL running.

## API documentation

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API information |
| GET | `/model-info` | Model and threshold information |
| POST | `/predict` | Validate, predict, explain and save one customer |
| POST | `/bulk-predict` | Predict 1–1,000 customers without saving history |
| POST | `/recommend` | Generate or retrieve recommendations using `prediction_id` |
| GET | `/history` | Paginated saved prediction records |
| GET | `/history/{prediction_id}` | Retrieve an individual saved prediction |

Use Swagger UI (`/docs`) to inspect request schemas and try the endpoints. Bulk requests use `{"customers": [...]}` and recommendation requests use `{"prediction_id": 1}` (replace 1 with an existing record ID).

## Automated testing

```powershell
python -m pytest test_api.py -v
```

The test suite covers prediction responses, input validation, risk boundaries, bulk predictions, history, database failure handling and GenAI behavior. External services are mocked in relevant unit/API tests. Local integration testing is still needed for a new deployment.

## Limitations and future work

- Historical churn classification does not establish a validated future prediction horizon.
- The test partition was inspected during earlier experimentation; independent evaluation is desirable.
- Predicted probabilities have not been independently calibrated, and fairness across demographic groups has not been established.
- Bulk predictions are preview-only. History analytics summarize retrieved saved records, not necessarily all database records or unique customers.
- Public deployment, authentication, authorization, rate limiting and production privacy safeguards remain future work. Do not expose real customer records through the current public-facing API.
- Generated retention recommendations can misinterpret encoded features and SHAP log-odds; outputs require human review and must not be treated as causal or quantified intervention effects.
- Cloud hosting of MySQL and GenAI, independent model monitoring and retention campaign evaluation are planned enhancements.

## Author

**Gorijala Chandra Charan**

AI/ML engineering portfolio project.

## Acknowledgements

IBM Telco Customer Churn sample dataset and the open-source libraries used in this project. Verify the dataset's redistribution terms before publishing the CSV. A repository license has not yet been selected.
