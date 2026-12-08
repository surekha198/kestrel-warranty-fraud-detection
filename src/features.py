
import pandas as pd
import numpy as np


def add_features(df):
    """
    Create additional useful features from warranty claim data
    for machine learning-based fraud detection.
    """

    df = df.copy()

    # 1. Convert date columns
    df["submitted_at"] = pd.to_datetime(
        df["submitted_at"],
        errors="coerce"
    )

    df["onboarded_date"] = pd.to_datetime(
        df["onboarded_date"],
        errors="coerce"
    )

    # 2. Extract claim date features
    df["claim_month"] = df["submitted_at"].dt.month
    df["claim_year"] = df["submitted_at"].dt.year
    df["claim_day"] = df["submitted_at"].dt.day
    df["claim_weekday"] = df["submitted_at"].dt.dayofweek

    # 3. Convert yes/no columns into numeric values
    df["photo_attached_num"] = (
        df["photo_attached"]
        .astype(str)
        .str.upper()
        .eq("Y")
        .astype(int)
    )

    df["partner_inspected_num"] = (
        df["partner_inspected"]
        .astype(str)
        .str.upper()
        .eq("Y")
        .astype(int)
    )

    # 4. Claim amount compared with product price
    df["claim_price_ratio"] = (
        df["claim_amount_inr"] /
        df["list_price_inr"].replace(0, np.nan)
    )

    df["claim_amount_difference"] = (
        df["claim_amount_inr"] -
        df["list_price_inr"]
    )

    # 5. Warranty-related features
    df["warranty_days"] = (
        df["warranty_months"] * 30
    )

    df["warranty_remaining_days"] = (
        df["warranty_days"] -
        df["days_since_purchase"]
    )

    df["outside_warranty"] = (
        df["days_since_purchase"] >
        df["warranty_days"]
    ).astype(int)

    # 6. Customer previous claim features
    df["has_previous_claims"] = (
        df["customer_prior_claims"] > 0
    ).astype(int)

    # 7. Partner experience features
    df["partner_tenure_days"] = (
        df["submitted_at"] -
        df["onboarded_date"]
    ).dt.days

    # 8. Clean claim descriptions
    df["claim_description"] = (
        df["claim_description"]
        .fillna("")
        .astype(str)
        .str.lower()
    )

    # Count words in claim description
    df["description_word_count"] = (
        df["claim_description"]
        .str.split()
        .str.len()
    )

    # Count characters in claim description
    df["description_character_count"] = (
        df["claim_description"]
        .str.len()
    )

    # 9. Clean inspector notes
    df["inspector_note"] = (
        df["inspector_note"]
        .fillna("")
        .astype(str)
        .str.lower()
    )

    # Count inspector note words
    df["inspector_note_word_count"] = (
        df["inspector_note"]
        .str.split()
        .str.len()
    )

    # Check whether inspector note exists
    df["has_inspector_note"] = (
        df["inspector_note"]
        .str.strip()
        .ne("")
        .astype(int)
    )

    # 10. Handle infinite values
    df.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True
    )

    return df
