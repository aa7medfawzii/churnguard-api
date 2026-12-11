"""Scoring service: turns validated customers into predictions.

Both /predict and /predict/batch call score_customers(), so a single
customer and a batch always go through exactly the same code.
"""

import pandas as pd

from app.logic import FEATURE_COLUMNS, clean_customers, explain, risk_level
from app.schemas import Customer, Prediction


def score_customers(pipeline, model_version: str, customers: list[Customer]) -> list[Prediction]:
    """Score one or many customers. Results keep the order of the input list."""
    # 1. Clean all customers at once, exactly like in training.
    raw = pd.DataFrame([c.model_dump() for c in customers])
    data = clean_customers(raw)

    # 2. One model call for the whole batch (each row is scored independently).
    probabilities = pipeline.predict_proba(data[FEATURE_COLUMNS])[:, 1]

    # 3. Risk level + recommendations per customer.
    cleaned_rows = data.to_dict("records")
    predictions = []
    for customer, row, probability in zip(customers, cleaned_rows, probabilities):
        probability = float(probability)
        level = risk_level(probability)
        factors, recommendations = explain(row, level)
        predictions.append(
            Prediction(
                customerID=customer.customerID,
                churn_probability=round(probability, 4),
                risk_level=level,
                risk_factors=factors,
                recommendations=recommendations,
                model_version=model_version,
            )
        )
    return predictions
