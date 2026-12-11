# ChurnGuard API

Predicts a customer's churn probability, a Low / Medium / High risk level,
the main risk factors, and general retention recommendations.

## Project layout
| Path | Purpose |
|---|---|
| `app/main.py` | The web server and its endpoints |
| `app/schemas.py` | Input validation (allowed values and ranges) and batch limits |
| `app/service.py` | Scoring: one function used by both `/predict` and `/predict/batch` |
| `app/logic.py` | Cleaning, risk cut-offs, recommendation rules (shared with training) |
| `model/` | Saved pipeline (`churn_pipeline.joblib`) and its info file |
| `train.py` | Retrains the model and saves it to `model/` |
| `test_live.py` | Smoke test for a local or deployed server |
| `requirements.txt`, `Procfile`, `.python-version` | What Railway installs and how it starts the app |

## Run locally
```
python -m venv venv
venv\Scripts\activate          # Windows   (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
uvicorn app.main:app --reload
```
Open http://127.0.0.1:8000/docs, or run `python test_live.py` in a second terminal.

## Endpoints
- `GET /health` - is the server up and the model loaded?
- `GET /model/info` - version, metrics, risk cut-offs
- `POST /predict` - one customer in, prediction out (see the example on `/docs`)
- `POST /predict/batch` - up to 100 customers in, one prediction each (see below)

## Batch prediction: `POST /predict/batch`

Send up to **100 customers** in one request. Each customer uses exactly the same
fields and validation rules as `/predict`, and each result has the same shape
as a `/predict` response. Results come back **in the same order** as the request,
and a batch result is identical to what `/predict` gives for the same customer.

**Request**
```json
{
  "customers": [
    { "customerID": "A-1", "gender": "Female", "SeniorCitizen": 0, "Partner": "No",
      "Dependents": "No", "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
      "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
      "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
      "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
      "PaymentMethod": "Electronic check", "MonthlyCharges": 85.5, "TotalCharges": 171.0 },
    { "customerID": "A-2", "...": "same 19 fields as above" }
  ]
}
```

**Response**
```json
{
  "count": 2,
  "risk_summary": { "Low": 1, "Medium": 0, "High": 1 },
  "predictions": [
    { "customerID": "A-1", "churn_probability": 0.6889, "risk_level": "High",
      "risk_factors": ["Short tenure (12 months or less)", "Month-to-month contract"],
      "recommendations": ["Run an early-life check-in call and offer onboarding support."],
      "model_version": "rf-2026-12-11" },
    { "customerID": "A-2", "churn_probability": 0.0194, "risk_level": "Low",
      "risk_factors": [],
      "recommendations": ["Low risk: keep the relationship healthy with regular service."],
      "model_version": "rf-2026-12-11" }
  ]
}
```
(Lists shortened here for readability.) `customerID` is optional, so use it to match
results to your records, or rely on the order.

**Limits and errors**
| Case | Result |
|---|---|
| 1 to 100 valid customers | `200` |
| Empty list | `422` ("The customers list is empty...") |
| More than 100 customers | `422` ("Too many customers: 101 sent, maximum is 100...") |
| Any customer is invalid | `422` for the **whole** batch. The error `loc` shows which one, e.g. `["body","customers",1,"Contract"]` means the second customer (counting from 0) |
| Model not loaded | `503` |

The batch is all-or-nothing on purpose: you never get a partial result that
silently skips a customer. To change the limit, edit `MAX_BATCH_SIZE` in `app/schemas.py`.

**Try it**
```
curl -X POST http://127.0.0.1:8000/predict/batch -H "Content-Type: application/json" -d @batch.json
```
or open `/docs` and use the pre-filled example. `python test_live.py <URL>` also tests it.

## Retrain (optional)
Install from `requirements.txt` first, then run `python train.py` (about 2 minutes).
The server refuses to load a model trained with a different scikit-learn version,
so always retrain in an environment installed from `requirements.txt`.

## Risk levels
Low < 30% <= Medium < 60% <= High. Change them in `app/logic.py`, then retrain
so the info file and sanity check are refreshed.

## Limits
Academic prototype. No authentication, no database. The dataset is a public
telecom benchmark, so do not send real customer data.
