
from pathlib import Path
import sys

import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# Make the project's src folder available
PROJECT_ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = PROJECT_ROOT / "app" / "static"
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from features import add_features

MODEL_PATH = PROJECT_ROOT / "models" / "best_random_forest.pkl"

model = joblib.load(MODEL_PATH)
EXPECTED_COLUMNS = list(model.feature_names_in_)

app = FastAPI(
    title="Kestrel Warranty Claim Risk API",
    description="Experimental fraud-risk scoring for warranty claims.",
    version="1.0.0",
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class ClaimInput(BaseModel):
    claim_id: str
    submitted_at: str
    partner_id: str
    sku: str
    product_serial: str = ""
    days_since_purchase: int = Field(ge=0)
    claim_amount_inr: float = Field(gt=0)
    photo_attached: str
    partner_inspected: str
    claim_description: str = ""
    inspector_note: str = ""
    customer_prior_claims: int = Field(default=0, ge=0)
    source: str
    city: str
    onboarded_date: str
    partner_type: str
    family: str
    list_price_inr: float = Field(gt=0)
    warranty_months: int = Field(gt=0)


@app.get("/")
def home():
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/predict")
def predict_claim(claim: ClaimInput):
    # Convert the incoming claim into a DataFrame
    claim_data = pd.DataFrame([claim.model_dump()])

    # Generate the same features used during model training
    features = add_features(claim_data)

    # Keep exactly the columns and order expected by the model
    X = features[EXPECTED_COLUMNS]

    # Predict fraud probability
    score = float(model.predict_proba(X)[0][1])

    # Use the experimental 0.30 review threshold
    if score >= 0.30:
        risk = "High"
        recommendation = "Send for manual investigation before payout"
    elif score >= 0.15:
        risk = "Medium"
        recommendation = "Consider additional verification"
    else:
        risk = "Low"
        recommendation = "No additional review suggested by this model"

    # Plain-English risk indicators (rules, not exact model explanations)
    reasons = []

    price_ratio = float(features["claim_price_ratio"].iloc[0])
    if price_ratio >= 1:
        reasons.append("Claim amount is at least as high as the product list price.")

    if claim.customer_prior_claims >= 2:
        reasons.append("Customer has submitted multiple previous claims.")

    tenure = features["partner_tenure_days"].iloc[0]
    if pd.notna(tenure) and tenure <= 90:
        reasons.append("The partner has been onboarded for 90 days or less.")

    if claim.partner_inspected.strip().upper() != "Y":
        reasons.append("The claim has not been marked as partner-inspected.")

    if not reasons:
        reasons.append("No specific rule-based warning indicator was triggered.")

    return {
        "claim_id": claim.claim_id,
        "fraud_risk_score": round(score, 4),
        "risk_category": risk,
        "recommendation": recommendation,
        "reasons": reasons,
        "threshold_note": (
            "The 0.30 threshold is experimental and must be validated "
            "before operational use."
        ),
    }
