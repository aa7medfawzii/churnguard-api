"""Request and response shapes. FastAPI uses these to validate every call."""

from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator

YesNo = Literal["Yes", "No"]
AddOn = Literal["Yes", "No", "No internet service"]


class Customer(BaseModel):
    """One customer, using the same column names as the dataset."""

    customerID: Optional[str] = Field(default=None, description="Optional, echoed back")
    gender: Literal["Male", "Female"]
    SeniorCitizen: Literal[0, 1]
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0, le=120, description="Months with the company")
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: AddOn
    OnlineBackup: AddOn
    DeviceProtection: AddOn
    TechSupport: AddOn
    StreamingTV: AddOn
    StreamingMovies: AddOn
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    MonthlyCharges: float = Field(ge=0, le=500)
    TotalCharges: Optional[float] = Field(
        default=None, ge=0, description="Optional. Estimated if left out."
    )

    @model_validator(mode="after")
    def check_consistency(self):
        # "No internet service" only makes sense when there is no internet.
        addons = [
            self.OnlineSecurity, self.OnlineBackup, self.DeviceProtection,
            self.TechSupport, self.StreamingTV, self.StreamingMovies,
        ]
        if self.InternetService != "No" and "No internet service" in addons:
            raise ValueError(
                "An add-on is 'No internet service' but InternetService is not 'No'."
            )
        if self.PhoneService == "Yes" and self.MultipleLines == "No phone service":
            raise ValueError(
                "MultipleLines is 'No phone service' but PhoneService is 'Yes'."
            )
        return self

    model_config = {
        "json_schema_extra": {
            "example": {
                "customerID": "demo-001",
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "No",
                "Dependents": "No",
                "tenure": 2,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 85.5,
                "TotalCharges": 171.0,
            }
        }
    }


class Prediction(BaseModel):
    customerID: Optional[str]
    churn_probability: float
    risk_level: Literal["Low", "Medium", "High"]
    risk_factors: list[str]
    recommendations: list[str]
    model_version: str
