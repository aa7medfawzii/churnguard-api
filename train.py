"""Train the ChurnGuard model and save it to model/.

Run from the project folder:   python train.py
"""

import json
import platform
import sys
from datetime import date
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.logic import (
    CATEGORICAL_COLUMNS, FEATURE_COLUMNS, HIGH_FROM, LOW_BELOW,
    NUMERIC_COLUMNS, clean_customers, risk_level,
)

RANDOM_STATE = 42
ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "model"

# 1. Load and clean (same cleaning function the API uses) ---------------------
raw = pd.read_csv(ROOT / "data" / "ChurnGuard_dataset.csv")
df = clean_customers(raw)
X = df[FEATURE_COLUMNS]
y = raw["Churn"].map({"No": 0, "Yes": 1})
print(f"Rows: {len(df)} | churn rate: {y.mean():.3f}")

# 2. Split BEFORE fitting anything (no leakage) --------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

# 3. One pipeline: raw columns in -> probability out -----------------------------
preprocessor = ColumnTransformer([
    ("num", StandardScaler(), NUMERIC_COLUMNS),
    ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLUMNS),
])
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    # No class_weight on purpose: it would inflate the probabilities.
    ("model", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)),
])

# 4. Tune with cross-validation on the TRAINING set only ---------------------------
# Scored on ROC-AUC because we care about good probabilities and ranking.
param_grid = {
    "model__n_estimators": [200, 400],
    "model__max_depth": [8, 12, None],
    "model__min_samples_leaf": [2, 5, 10],
}
grid = GridSearchCV(pipeline, param_grid, cv=5, scoring="roc_auc", n_jobs=-1, verbose=1)
grid.fit(X_train, y_train)
best = grid.best_estimator_
print("Best parameters:", grid.best_params_)
print(f"Best CV ROC-AUC: {grid.best_score_:.3f}")

# 5. Evaluate ONCE on the untouched test set ------------------------------------------
proba = best.predict_proba(X_test)[:, 1]
flagged = proba >= LOW_BELOW  # "Medium or High" counts as at-risk
metrics = {
    "roc_auc": round(roc_auc_score(y_test, proba), 3),
    "at_risk_cutoff": LOW_BELOW,
    "recall_at_cutoff": round(recall_score(y_test, flagged), 3),
    "precision_at_cutoff": round(precision_score(y_test, flagged), 3),
    "f1_at_cutoff": round(f1_score(y_test, flagged), 3),
}
print("Test metrics:", metrics)

levels = pd.Series([risk_level(p) for p in proba])
actual = y_test.reset_index(drop=True)
print("\nSanity check: do the risk levels match real churn?")
for name in ["Low", "Medium", "High"]:
    mask = levels == name
    print(f"  {name:6s} customers: {mask.sum():4d} | actual churn rate: "
          f"{actual[mask].mean():.1%}" if mask.sum() else f"  {name}: none")

# 6. Save the pipeline + a small info file ------------------------------------------------
MODEL_DIR.mkdir(exist_ok=True)
joblib.dump(best, MODEL_DIR / "churn_pipeline.joblib", compress=3)
info = {
    "model_version": f"rf-{date.today().isoformat()}",
    "algorithm": "RandomForestClassifier",
    "sklearn_version": sklearn.__version__,
    "python_version": platform.python_version(),
    "best_params": {k.replace("model__", ""): v for k, v in grid.best_params_.items()},
    "cv_roc_auc": round(grid.best_score_, 3),
    "test_metrics": metrics,
    "risk_cutoffs": {"low_below": LOW_BELOW, "high_from": HIGH_FROM},
    "features": FEATURE_COLUMNS,
}
(MODEL_DIR / "model_info.json").write_text(json.dumps(info, indent=2))
size_mb = (MODEL_DIR / "churn_pipeline.joblib").stat().st_size / 1e6
print(f"\nSaved model/churn_pipeline.joblib ({size_mb:.1f} MB) and model/model_info.json")
