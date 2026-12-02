import pytest
from fastapi.testclient import TestClient
from unittest.mock import MagicMock

import main

client = TestClient(main.app)


# ==========================================
# SAMPLE VALID CUSTOMER
# ==========================================

@pytest.fixture
def customer():
    return {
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


# ==========================================
# PREVENT DATABASE WRITES DURING TESTING
# ==========================================

@pytest.fixture(autouse=True)
def mock_database(monkeypatch):
    if hasattr(main, "save_prediction"):
        monkeypatch.setattr(
            main,
            "save_prediction",
            MagicMock(return_value=999)
        )


# ==========================================
# TEST 1: HOME ENDPOINT
# ==========================================

def test_home():
    response = client.get("/")
    assert response.status_code == 200


# ==========================================
# TEST 2: MODEL INFORMATION
# ==========================================

def test_model_info():
    response = client.get("/model-info")

    assert response.status_code == 200

    data = response.json()

    assert data["model"] == "XGBoost"
    assert data["threshold"] == pytest.approx(0.30)
    assert data["total_features"] == 19


# ==========================================
# TEST 3: VALID CUSTOMER PREDICTION
# ==========================================

def test_valid_prediction(customer):
    response = client.post(
        "/predict",
        json=customer
    )

    assert response.status_code == 200

    data = response.json()

    assert 0 <= data["churn_probability"] <= 100

    assert data["prediction"] in [
        "Likely to Churn",
        "Not Likely to Churn"
    ]

    assert data["risk_level"] in [
        "Low Risk",
        "Medium Risk",
        "High Risk"
    ]

    assert "top_factors" in data


# ==========================================
# TEST 4: EXPECTED HIGH RISK CUSTOMER
# ==========================================

def test_high_risk_customer(customer):
    response = client.post(
        "/predict",
        json=customer
    )

    assert response.status_code == 200

    data = response.json()

    assert data["risk_level"] == "High Risk"
    assert data["prediction"] == "Likely to Churn"
    assert data["churn_probability"] >= 60


# ==========================================
# TEST 5: SHAP EXPLANATIONS
# ==========================================

def test_shap_explanations(customer):
    response = client.post(
        "/predict",
        json=customer
    )

    assert response.status_code == 200

    factors = response.json()["top_factors"]

    assert len(factors) == 5

    for factor in factors:
        assert "feature" in factor
        assert "shap_value" in factor
        assert "impact" in factor


# ==========================================
# TEST 6: INVALID GENDER
# ==========================================

def test_invalid_gender(customer):
    customer["gender"] = "Invalid"

    response = client.post(
        "/predict",
        json=customer
    )

    assert response.status_code == 422


# ==========================================
# TEST 7: INVALID SENIOR CITIZEN VALUE
# ==========================================

def test_invalid_senior_citizen(customer):
    customer["SeniorCitizen"] = 5

    response = client.post(
        "/predict",
        json=customer
    )

    assert response.status_code == 422


# ==========================================
# TEST 8: NEGATIVE TENURE
# ==========================================

def test_negative_tenure(customer):
    customer["tenure"] = -3

    response = client.post(
        "/predict",
        json=customer
    )

    assert response.status_code == 422


# ==========================================
# TEST 9: NEGATIVE MONTHLY CHARGES
# ==========================================

def test_negative_monthly_charges(customer):
    customer["MonthlyCharges"] = -95

    response = client.post(
        "/predict",
        json=customer
    )

    assert response.status_code == 422


# ==========================================
# TEST 10: NEGATIVE TOTAL CHARGES
# ==========================================

def test_negative_total_charges(customer):
    customer["TotalCharges"] = -285

    response = client.post(
        "/predict",
        json=customer
    )

    assert response.status_code == 422


# ==========================================
# TEST 11: MISSING REQUIRED FIELD
# ==========================================

def test_missing_field(customer):
    del customer["InternetService"]

    response = client.post(
        "/predict",
        json=customer
    )

    assert response.status_code == 422


# ==========================================
# TEST 12: INCONSISTENT PHONE SERVICE
# ==========================================

def test_invalid_phone_service(customer):
    customer["PhoneService"] = "No"
    customer["MultipleLines"] = "Yes"

    response = client.post(
        "/predict",
        json=customer
    )

    assert response.status_code == 422


# ==========================================
# TEST 13: INCONSISTENT INTERNET SERVICE
# ==========================================

def test_invalid_internet_service(customer):
    customer["InternetService"] = "No"
    customer["OnlineSecurity"] = "Yes"

    response = client.post(
        "/predict",
        json=customer
    )

    assert response.status_code == 422


# ==========================================
# TEST 14: EMPTY REQUEST
# ==========================================

def test_empty_request():
    response = client.post(
        "/predict",
        json={}
    )

    assert response.status_code == 422


# ==========================================
# TEST 15: INVALID CONTRACT
# ==========================================

def test_invalid_contract(customer):
    customer["Contract"] = "Weekly"

    response = client.post(
        "/predict",
        json=customer
    )

    assert response.status_code == 422


# ==========================================
# TEST 16: UNKNOWN API ENDPOINT
# ==========================================

def test_unknown_endpoint():
    response = client.get("/unknown-endpoint")

    assert response.status_code == 404
# Extended regression suite
import json
from decimal import Decimal
import requests
import genai
import history
from sqlalchemy.exc import SQLAlchemyError

@pytest.fixture(autouse=True)
def isolate_services(monkeypatch):
    mocks = {}
    for name, value in [('get_prediction_by_id', None), ('get_prediction_history', []), ('get_prediction_count', 0), ('save_recommendations', 1), ('generate_recommendations', 'Review the current plan.')]:
        mocks[name] = MagicMock(return_value=value)
        monkeypatch.setattr(main, name, mocks[name])
    monkeypatch.setattr(history, 'engine', MagicMock())
    monkeypatch.setattr(genai.requests, 'post', MagicMock(side_effect=AssertionError('Unexpected external request')))
    return mocks

@pytest.fixture
def record(customer):
    return dict(prediction_id=999, customer_details=customer, churn_probability=73.47, prediction='Likely to Churn', risk_level='High Risk', shap_factors=[dict(feature='num__tenure', shap_value=0.5, impact='Increases churn risk')], ai_recommendations=None)

@pytest.mark.parametrize('field,value', [('tenure',73), ('tenure',1.5), ('MonthlyCharges','NaN'), ('TotalCharges','Infinity'), ('PaymentMethod','Cash'), ('Partner','Maybe'), ('MultipleLines','No phone service'), ('OnlineSecurity','No internet service')])
def test_additional_invalid_inputs(customer, field, value):
    customer[field] = value
    assert client.post('/predict', json=customer).status_code == 422
    main.save_prediction.assert_not_called()

@pytest.mark.parametrize('tenure', [0,72])
def test_tenure_boundaries(customer, tenure):
    customer['tenure'] = tenure
    assert client.post('/predict', json=customer).status_code == 200

@pytest.mark.parametrize('probability,risk', [(0,'Low Risk'),(.299,'Low Risk'),(.30,'Medium Risk'),(.599,'Medium Risk'),(.60,'High Risk'),(1,'High Risk')])
def test_risk_boundaries(customer, monkeypatch, probability, risk):
    import numpy as np
    monkeypatch.setattr(main.model, 'predict_proba', MagicMock(return_value=np.array([[1-probability,probability]])))
    result = client.post('/predict', json=customer)
    assert result.status_code == 200
    assert result.json()['risk_level'] == risk
    assert result.json()['prediction'] == ('Likely to Churn' if probability >= .30 else 'Not Likely to Churn')

def test_prediction_saved(customer):
    response = client.post('/predict', json=customer)
    assert response.status_code == 200
    data = response.json()
    assert data.pop('prediction_id') == 999
    main.save_prediction.assert_called_once_with(customer, data)

def test_prediction_database_failure(customer):
    main.save_prediction.side_effect = SQLAlchemyError('test failure')
    assert client.post('/predict', json=customer).status_code == 503

def test_bulk_success(customer):
    single = client.post('/predict', json=customer).json()
    main.save_prediction.reset_mock()
    response = client.post('/bulk-predict', json={'customers':[customer,customer]})
    assert response.status_code == 200
    data = response.json()
    assert data['total_predictions'] == 2
    assert data['average_churn_probability'] == pytest.approx(single['churn_probability'])
    assert data['risk_counts']['High Risk'] == 2
    assert data['saved_to_database'] is False
    assert [r['row_number'] for r in data['results']] == [1,2]
    assert all(r['churn_probability'] == single['churn_probability'] for r in data['results'])
    main.save_prediction.assert_not_called()

@pytest.mark.parametrize('size',[0,1001])
def test_bulk_size(customer,size):
    assert client.post('/bulk-predict',json={'customers':[customer]*size}).status_code == 422
    main.save_prediction.assert_not_called()

def test_bulk_invalid_row(customer):
    invalid = dict(customer,PhoneService='No',MultipleLines='Yes')
    response = client.post('/bulk-predict',json={'customers':[customer,invalid]})
    assert response.status_code == 422
    assert response.json()['detail']['row'] == 2
    main.save_prediction.assert_not_called()

def test_bulk_missing_field(customer):
    del customer['tenure']
    assert client.post('/bulk-predict',json={'customers':[customer]}).status_code == 422

def test_history_pagination(record,isolate_services):
    isolate_services['get_prediction_history'].return_value=[record]
    isolate_services['get_prediction_count'].return_value=10
    response=client.get('/history?limit=2&offset=3')
    assert response.status_code == 200
    assert response.json() == dict(total_records=10,returned_records=1,limit=2,offset=3,records=[record])
    isolate_services['get_prediction_history'].assert_called_once_with(limit=2,offset=3)

@pytest.mark.parametrize('query',['limit=0','limit=501','offset=-1'])
def test_history_invalid_pagination(query):
    assert client.get('/history?'+query).status_code == 422

def test_history_empty():
    response=client.get('/history')
    assert response.status_code == 200
    assert response.json()['records'] == []
    assert response.json()['total_records'] == 0

def test_individual_history(record,isolate_services):
    isolate_services['get_prediction_by_id'].return_value=record
    response=client.get('/history/999')
    assert response.status_code == 200
    assert response.json() == record

def test_history_not_found():
    assert client.get('/history/999').status_code == 404

@pytest.mark.parametrize('path,method',[('/history','get_prediction_history'),('/history/999','get_prediction_by_id'),('/history','get_prediction_count')])
def test_history_database_failure(path,method,isolate_services):
    isolate_services[method].side_effect=SQLAlchemyError('test failure')
    assert client.get(path).status_code == 503

def test_recommendation_generated(record,isolate_services):
    isolate_services['get_prediction_by_id'].return_value=record
    response=client.post('/recommend',json={'prediction_id':999})
    assert response.status_code == 200
    assert response.json()['ai_recommendations'] == 'Review the current plan.'
    isolate_services['generate_recommendations'].assert_called_once_with(record['customer_details'],dict(churn_probability=73.47,prediction='Likely to Churn',risk_level='High Risk',top_factors=record['shap_factors']))
    isolate_services['save_recommendations'].assert_called_once_with(999,'Review the current plan.')

def test_recommendation_cached(record,isolate_services):
    record['ai_recommendations']='Existing recommendation'
    isolate_services['get_prediction_by_id'].return_value=record
    response=client.post('/recommend',json={'prediction_id':999})
    assert response.status_code == 200
    assert response.json()['ai_recommendations'] == 'Existing recommendation'
    isolate_services['generate_recommendations'].assert_not_called()
    isolate_services['save_recommendations'].assert_not_called()

@pytest.mark.parametrize('payload',[{}, {'prediction_id':0},{'prediction_id':-1}])
def test_recommendation_invalid_id(payload):
    assert client.post('/recommend',json=payload).status_code == 422

def test_recommendation_not_found():
    assert client.post('/recommend',json={'prediction_id':999}).status_code == 404

def test_recommendation_deleted(record,isolate_services):
    isolate_services['get_prediction_by_id'].return_value=record
    isolate_services['save_recommendations'].return_value=0
    assert client.post('/recommend',json={'prediction_id':999}).status_code == 404

@pytest.mark.parametrize('error,status',[(requests.exceptions.Timeout,504),(requests.exceptions.ConnectionError,503),(requests.exceptions.HTTPError,502),(ValueError,502),(KeyError,502)])
def test_ollama_failure(record,isolate_services,error,status):
    isolate_services['get_prediction_by_id'].return_value=record
    isolate_services['generate_recommendations'].side_effect=error('test failure')
    assert client.post('/recommend',json={'prediction_id':999}).status_code == status
    isolate_services['save_recommendations'].assert_not_called()

@pytest.mark.parametrize('method',['get_prediction_by_id','save_recommendations'])
def test_recommendation_database_failure(record,isolate_services,method):
    isolate_services['get_prediction_by_id'].return_value=record
    isolate_services[method].side_effect=SQLAlchemyError('test failure')
    assert client.post('/recommend',json={'prediction_id':999}).status_code == 503

def test_genai_prompt(customer,record,monkeypatch):
    response=MagicMock()
    response.json.return_value={'response':'  Review plan.  '}
    post=MagicMock(return_value=response)
    monkeypatch.setattr(genai.requests,'post',post)
    factors=record['shap_factors']+[{'feature':'cat__gender_Male'},{'feature':'num__SeniorCitizen'}]
    assert genai.generate_recommendations(customer,dict(churn_probability=73.47,risk_level='High Risk',top_factors=factors)) == 'Review plan.'
    payload=post.call_args.kwargs['json']
    assert payload['model']=='qwen2.5:1.5b'
    assert payload['stream'] is False
    assert '"gender"' not in payload['prompt']
    assert '"SeniorCitizen"' not in payload['prompt']
    assert 'cat__gender_Male' not in payload['prompt']
    assert 'num__SeniorCitizen' not in payload['prompt']
    assert '73.47%' in payload['prompt']
    response.raise_for_status.assert_called_once()

def test_genai_empty_response(customer,monkeypatch):
    response=MagicMock()
    response.json.return_value={'response':'  '}
    monkeypatch.setattr(genai.requests,'post',MagicMock(return_value=response))
    with pytest.raises(ValueError):
        genai.generate_recommendations(customer,dict(churn_probability=73.47,risk_level='High Risk',top_factors=[]))

def test_history_format(record):
    raw=dict(record,customer_details=json.dumps(record['customer_details']),shap_factors=json.dumps(record['shap_factors']),churn_probability=Decimal('73.47'))
    assert history.format_record(raw)==record

def test_history_insert(customer,record):
    connection=history.engine.begin.return_value.__enter__.return_value
    connection.execute.return_value.lastrowid=999
    prediction=dict(churn_probability=73.47,prediction=record['prediction'],risk_level=record['risk_level'],top_factors=record['shap_factors'])
    assert history.save_prediction(customer,prediction)==999
    query,params=connection.execute.call_args.args
    assert 'INSERT INTO prediction_history' in str(query)
    assert json.loads(params['customer_details'])==customer
    assert json.loads(params['shap_factors'])==record['shap_factors']

def test_history_update():
    connection=history.engine.begin.return_value.__enter__.return_value
    connection.execute.return_value.rowcount=1
    assert history.save_recommendations(999,'Review plan')==1
    query,params=connection.execute.call_args.args
    assert 'UPDATE prediction_history' in str(query)
    assert params==dict(prediction_id=999,recommendations='Review plan')

def test_history_read_and_count(record):
    connection=history.engine.connect.return_value.__enter__.return_value
    result=connection.execute.return_value
    result.mappings.return_value.first.return_value=record
    assert history.get_prediction_by_id(999)==record
    result.mappings.return_value.__iter__.return_value=iter([record])
    assert history.get_prediction_history(2,3)==[record]
    result.scalar_one.return_value=1
    assert history.get_prediction_count()==1

def test_malformed_json():
    assert client.post('/predict',content='{invalid',headers={'Content-Type':'application/json'}).status_code==422
    main.save_prediction.assert_not_called()
