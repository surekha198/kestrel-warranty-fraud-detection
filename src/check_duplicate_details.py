import pandas as pd

train = pd.read_csv("data/train.csv")

# Select only repeated claim IDs
duplicates = train[
    train["claim_id"].duplicated(keep=False)
].copy()

duplicates["submitted_at"] = pd.to_datetime(
    duplicates["submitted_at"],
    errors="coerce"
)

# Check every column except claim_id and submitted_at
print("\n========== CHANGED FIELDS ==========")

compare_columns = [
    col for col in train.columns
    if col not in ["claim_id", "submitted_at"]
]

for col in compare_columns:
    changed = duplicates.groupby("claim_id")[col].nunique(
        dropna=False
    )
    print(f"{col}: {(changed > 1).sum()} claim IDs changed")

# Calculate time between the two submissions
print("\n========== TIME BETWEEN RESUBMISSIONS ==========")

dates = duplicates.groupby("claim_id")["submitted_at"].agg(
    ["min", "max"]
)

dates["gap_days"] = (
    dates["max"] - dates["min"]
).dt.total_seconds() / 86400

print("Minimum gap (days):", round(dates["gap_days"].min(), 2))
print("Median gap (days):", round(dates["gap_days"].median(), 2))
print("Maximum gap (days):", round(dates["gap_days"].max(), 2))

# Check the fraud-label combinations in each pair
print("\n========== FRAUD LABEL COMBINATIONS ==========")

def label_pair(values):
    labels = [
        "blank" if pd.isna(x) else str(int(x))
        for x in values
    ]
    return "/".join(sorted(labels))

label_combinations = (
    duplicates.groupby("claim_id")["is_fraud"]
    .apply(label_pair)
    .value_counts()
)

print(label_combinations)

print("\n========== DETAILED CHECK COMPLETED ==========")