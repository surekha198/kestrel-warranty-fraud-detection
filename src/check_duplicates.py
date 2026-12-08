import pandas as pd

train = pd.read_csv("data/train.csv")

# Keep only rows whose claim ID appears more than once
duplicates = train[
    train["claim_id"].duplicated(keep=False)
].copy()

print("\n========== DUPLICATE ANALYSIS ==========")

# Number of unique claim IDs that appear more than once
print(
    "Unique duplicated claim IDs:",
    duplicates["claim_id"].nunique()
)

# Number of extra rows beyond the first occurrence
print(
    "Extra duplicate rows:",
    train["claim_id"].duplicated().sum()
)

# Number of completely identical rows
print(
    "Completely identical duplicate rows:",
    train.duplicated().sum()
)

# Summarise repeated claim IDs without displaying claim IDs
summary = duplicates.groupby("claim_id").agg(
    records=("claim_id", "size"),
    different_partners=("partner_id", "nunique"),
    different_serials=("product_serial", "nunique"),
    different_amounts=("claim_amount_inr", "nunique"),
    different_dates=("submitted_at", "nunique"),
    known_fraud_labels=("is_fraud", "nunique")
)

print("\n========== REPEATED CLAIM PATTERNS ==========")
print("Repeated claim IDs with 2 records:",
      (summary["records"] == 2).sum())
print("Repeated claim IDs with 3 or more records:",
      (summary["records"] >= 3).sum())

print("\nClaim IDs with changed partner:", 
      (summary["different_partners"] > 1).sum())
print("Claim IDs with changed serial:",
      (summary["different_serials"] > 1).sum())
print("Claim IDs with changed amount:",
      (summary["different_amounts"] > 1).sum())
print("Claim IDs with changed date:",
      (summary["different_dates"] > 1).sum())
print("Claim IDs with conflicting fraud labels:",
      (summary["known_fraud_labels"] > 1).sum())

print("\n========== DUPLICATE ANALYSIS COMPLETED ==========")