# ChurnGuard API

Predicts a customer's churn probability, a Low / Medium / High risk level,
the main risk factors, and general retention recommendations.

## Project layout
| Path | Purpose |
|---|---|
| `app/main.py` | The web server and its endpoints |
| `app/schemas.py` | Input validation (allowed values and ranges) |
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
