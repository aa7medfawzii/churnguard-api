"""Shared business logic for ChurnGuard.

Used by BOTH train.py and the API, so training and serving always
clean the data in exactly the same way.
"""

import pandas as pd

# --- The 19 columns the model expects, in this order -----------------------
FEATURE_COLUMNS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges",
]
NUMERIC_COLUMNS = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_COLUMNS = [c for c in FEATURE_COLUMNS if c not in NUMERIC_COLUMNS]
ADDON_COLUMNS = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]

# --- Risk level cut-offs (change them here, nowhere else) -------------------
LOW_BELOW = 0.30    # probability < 30%  -> Low
HIGH_FROM = 0.60    # probability >= 60% -> High, in between -> Medium


def clean_customers(df: pd.DataFrame) -> pd.DataFrame:
    """Return a clean copy of raw customer data, ready for the model."""
    df = df.copy()
    df = df.drop(columns=["customerID"], errors="ignore")

    # TotalCharges is text in the CSV and blank for brand-new customers.
    # Blank -> tenure x MonthlyCharges (which is 0 when tenure is 0).
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    missing = df["TotalCharges"].isna()
    df.loc[missing, "TotalCharges"] = (
        df.loc[missing, "tenure"] * df.loc[missing, "MonthlyCharges"]
    )

    # Keep related columns consistent with each other.
    df.loc[df["InternetService"] == "No", ADDON_COLUMNS] = "No internet service"
    df.loc[df["PhoneService"] == "No", "MultipleLines"] = "No phone service"
    return df


def risk_level(probability: float) -> str:
    """Turn a churn probability into Low / Medium / High."""
    if probability < LOW_BELOW:
        return "Low"
    if probability < HIGH_FROM:
        return "Medium"
    return "High"


# --- Retention rules ---------------------------------------------------------
# Each rule: (risk factor, suggested action, test on a cleaned customer).
# Listed in priority order. On the training data every one of these groups
# churns 1.4x-1.8x more than the average customer.
RULES = [
    (
        "Short tenure (12 months or less)",
        "Run an early-life check-in call and offer onboarding support.",
        lambda c: c["tenure"] <= 12,
    ),
    (
        "Month-to-month contract",
        "Offer a discount for moving to a 1-year or 2-year contract.",
        lambda c: c["Contract"] == "Month-to-month",
    ),
    (
        "Pays by electronic check",
        "Offer a small incentive to switch to automatic payment.",
        lambda c: c["PaymentMethod"] == "Electronic check",
    ),
    (
        "No tech support",
        "Offer a free trial of the tech support add-on.",
        lambda c: c["InternetService"] != "No" and c["TechSupport"] == "No",
    ),
    (
        "No online security",
        "Offer a free trial or bundle of the online security add-on.",
        lambda c: c["InternetService"] != "No" and c["OnlineSecurity"] == "No",
    ),
    (
        "High bill on fiber optic plan",
        "Review the plan fit and consider a loyalty discount.",
        lambda c: c["InternetService"] == "Fiber optic" and c["MonthlyCharges"] >= 80,
    ),
]
MAX_RECOMMENDATIONS = 4


def explain(customer: dict, level: str) -> tuple[list[str], list[str]]:
    """Return (risk_factors, recommendations) for one cleaned customer."""
    factors = [factor for factor, _, test in RULES if test(customer)]
    actions = [action for _, action, test in RULES if test(customer)]

    if level == "Low":
        return factors, ["Low risk: keep the relationship healthy with regular service."]
    return factors, actions[:MAX_RECOMMENDATIONS]
