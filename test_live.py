"""Smoke test for a running ChurnGuard server (local or on Railway).

Covers /health, /predict and /predict/batch.

Usage:
    python test_live.py http://127.0.0.1:8000
    python test_live.py https://your-app.up.railway.app
"""

import json
import sys
import time
import urllib.error
import urllib.request

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000").rstrip("/")

HIGH_RISK = {
    "customerID": "test-high", "gender": "Female", "SeniorCitizen": 0,
    "Partner": "No", "Dependents": "No", "tenure": 2, "PhoneService": "Yes",
    "MultipleLines": "No", "InternetService": "Fiber optic",
    "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No",
    "TechSupport": "No", "StreamingTV": "No", "StreamingMovies": "No",
    "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 85.5, "TotalCharges": 171.0,
}
LOW_RISK = {
    "customerID": "test-low", "gender": "Male", "SeniorCitizen": 0,
    "Partner": "Yes", "Dependents": "Yes", "tenure": 60, "PhoneService": "Yes",
    "MultipleLines": "Yes", "InternetService": "DSL",
    "OnlineSecurity": "Yes", "OnlineBackup": "Yes", "DeviceProtection": "Yes",
    "TechSupport": "Yes", "StreamingTV": "No", "StreamingMovies": "No",
    "Contract": "Two year", "PaperlessBilling": "No",
    "PaymentMethod": "Bank transfer (automatic)", "MonthlyCharges": 65.0, "TotalCharges": 3900.0,
}
BAD_REQUEST = {**HIGH_RISK, "Contract": "Weekly"}  # not an allowed value


def call(method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read())


def check(label, passed, detail=""):
    print(f"[{'PASS' if passed else 'FAIL'}] {label} {detail}")
    return passed


results = []
status, body = call("GET", "/health")
results.append(check("health", status == 200 and body["model_loaded"], f"-> {body}"))

status, high = call("POST", "/predict", HIGH_RISK)
results.append(check("high-risk customer", status == 200 and high["risk_level"] in ("Medium", "High"),
                     f"-> {high.get('churn_probability')} {high.get('risk_level')}"))
if status == 200:
    for tip in high["recommendations"]:
        print("        -", tip)

status, low = call("POST", "/predict", LOW_RISK)
results.append(check("low-risk customer", status == 200 and low["risk_level"] == "Low",
                     f"-> {low.get('churn_probability')} {low.get('risk_level')}"))

status, body = call("POST", "/predict", BAD_REQUEST)
results.append(check("bad request is rejected", status == 422, f"-> HTTP {status}"))


# ---- Batch: POST /predict/batch ----------------------------------------------
print("\n--- /predict/batch ---")
MAX_BATCH = 100

status, batch = call("POST", "/predict/batch", {"customers": [HIGH_RISK, LOW_RISK]})
ok = (status == 200 and batch["count"] == 2
      and [p["customerID"] for p in batch["predictions"]] == ["test-high", "test-low"])
results.append(check("batch keeps count and order", ok, f"-> {batch.get('risk_summary')}"))

results.append(check("batch result == single /predict result",
                     status == 200 and batch["predictions"] == [high, low]))

results.append(check("risk_summary adds up to count",
                     status == 200 and sum(batch["risk_summary"].values()) == batch["count"]))

status, body = call("POST", "/predict/batch", {"customers": []})
results.append(check("empty list is rejected", status == 422, f"-> HTTP {status}"))

too_many = [{**LOW_RISK, "customerID": f"c{i}"} for i in range(MAX_BATCH + 1)]
status, body = call("POST", "/predict/batch", {"customers": too_many})
msg = body["detail"][0]["msg"] if status == 422 else ""
results.append(check(f"{MAX_BATCH + 1} customers is rejected", status == 422 and "Too many" in msg,
                     f"-> HTTP {status}"))

status, body = call("POST", "/predict/batch", {"customers": [HIGH_RISK, BAD_REQUEST, LOW_RISK]})
points_at_row = status == 422 and 1 in body["detail"][0]["loc"]
results.append(check("one bad customer rejects the batch and names its position",
                     points_at_row, f"-> {body['detail'][0]['loc'] if status == 422 else status}"))

status, body = call("POST", "/predict/batch", {"people": [HIGH_RISK]})
results.append(check("missing 'customers' field is rejected", status == 422, f"-> HTTP {status}"))

full = [{**(HIGH_RISK if i % 2 == 0 else LOW_RISK), "customerID": f"c{i}"} for i in range(MAX_BATCH)]
start = time.time()
status, big = call("POST", "/predict/batch", {"customers": full})
elapsed = time.time() - start
ok = (status == 200 and big["count"] == MAX_BATCH
      and [p["customerID"] for p in big["predictions"]] == [c["customerID"] for c in full])
results.append(check(f"full batch of {MAX_BATCH} works", ok, f"-> {elapsed:.2f}s"))

print("\nALL TESTS PASSED" if all(results) else "\nSOME TESTS FAILED")
sys.exit(0 if all(results) else 1)
