
import os
import pandas as pd
import matplotlib.pyplot as plt

# 1. Load prepared training data
df = pd.read_csv("data/train_prepared.csv")

os.makedirs("reports/eda", exist_ok=True)

print("\n========== EDA STARTED ==========")

# 2. Basic dataset information
print("\nDataset shape:", df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nMissing values:")
print(df.isnull().sum())

# 3. Fraud distribution
print("\n========== FRAUD DISTRIBUTION ==========")

fraud_counts = df["is_fraud"].value_counts()
fraud_percent = df["is_fraud"].value_counts(normalize=True) * 100

print(fraud_counts)
print("\nPercentage:")
print(fraud_percent)

# 4. Numerical analysis
numeric_columns = [
    "days_since_purchase",
    "claim_amount_inr"
]

print("\n========== NUMERICAL ANALYSIS ==========")

for col in numeric_columns:
    if col in df.columns:
        print(f"\n{col} statistics:")
        print(df.groupby("is_fraud")[col].describe())

# 5. Fraud rate by categorical columns
categorical_columns = [
    "photo_attached",
    "partner_inspected",
    "family",
    "city"
]

print("\n========== CATEGORICAL ANALYSIS ==========")

for col in categorical_columns:
    if col in df.columns:
        print(f"\nFraud rate by {col}:")

        result = df.groupby(col, dropna=False).agg(
            total_claims=("is_fraud", "size"),
            fraud_cases=("is_fraud", "sum"),
            fraud_rate=("is_fraud", "mean")
        )

        result["fraud_rate"] *= 100

        print(result.sort_values(
            "fraud_rate",
            ascending=False
        ))

# 6. Fraud distribution chart
plt.figure(figsize=(7, 5))

fraud_counts.plot(
    kind="bar",
    color=["green", "red"]
)

plt.title("Fraud vs Non-Fraud Claims")
plt.xlabel("Fraud Label (0 = Genuine, 1 = Fraud)")
plt.ylabel("Number of Claims")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig("reports/eda/fraud_distribution.png")
plt.close()

# 7. Claim amount analysis
if "claim_amount_inr" in df.columns:

    plt.figure(figsize=(8, 5))

    df.boxplot(
        column="claim_amount_inr",
        by="is_fraud"
    )

    plt.title("Claim Amount by Fraud Status")
    plt.suptitle("")
    plt.xlabel("Fraud Label")
    plt.ylabel("Claim Amount (INR)")
    plt.tight_layout()

    plt.savefig("reports/eda/claim_amount.png")
    plt.close()

# 8. Purchase age analysis
if "days_since_purchase" in df.columns:

    plt.figure(figsize=(8, 5))

    df.boxplot(
        column="days_since_purchase",
        by="is_fraud"
    )

    plt.title("Days Since Purchase by Fraud Status")
    plt.suptitle("")
    plt.xlabel("Fraud Label")
    plt.ylabel("Days Since Purchase")
    plt.tight_layout()

    plt.savefig("reports/eda/purchase_days.png")
    plt.close()

# 9. Save numerical summary
df.describe(include="all").to_csv(
    "reports/eda/data_summary.csv"
)

print("\nEDA completed successfully!")
print("Charts and reports saved in reports/eda/")
