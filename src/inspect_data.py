
import pandas as pd

# Load the datasets
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test_unlabelled.csv")
partners = pd.read_csv("data/partners.csv")
products = pd.read_csv("data/products.csv")

print("\n========== DATASET OVERVIEW ==========")

print("\n1. TRAIN DATA")
print("Total rows:", len(train))
print("Total columns:", len(train.columns))
print("Columns:", train.columns.tolist())

print("\n2. TEST DATA")
print("Total rows:", len(test))
print("Total columns:", len(test.columns))

print("\n3. PARTNERS")
print("Total partners:", len(partners))

print("\n4. PRODUCTS")
print("Total products:", len(products))


print("\n========== FRAUD DISTRIBUTION ==========")

print(train["is_fraud"].value_counts(dropna=False))


print("\n========== FRAUD BY SOURCE ==========")

print(
    pd.crosstab(
        train["source"],
        train["is_fraud"],
        dropna=False
    )
)


print("\n========== DUPLICATE CLAIMS ==========")

print(
    "Duplicate claim IDs:",
    train["claim_id"].duplicated().sum()
)

print(
    "Duplicate test claim IDs:",
    test["claim_id"].duplicated().sum()
)


print("\n========== MISSING VALUES ==========")

print(train.isnull().sum())


print("\n========== CLAIM AMOUNT ==========")

print(train["claim_amount_inr"].describe())


print("\n========== DATA INSPECTION COMPLETED ==========")
