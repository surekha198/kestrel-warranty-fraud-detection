
import pandas as pd

# 1. Load all datasets
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test_unlabelled.csv")
partners = pd.read_csv("data/partners.csv")
products = pd.read_csv("data/products.csv")

print("Original training rows:", len(train))

# 2. Convert submission dates
train["submitted_at"] = pd.to_datetime(
    train["submitted_at"], errors="coerce"
)

test["submitted_at"] = pd.to_datetime(
    test["submitted_at"], errors="coerce"
)

# 3. Sort by date and keep the earliest record per claim
train = train.sort_values("submitted_at")

train = train.drop_duplicates(
    subset="claim_id",
    keep="first"
).copy()

print("Rows after removing duplicate claims:", len(train))

# 4. Remove claims with undecided fraud labels
train = train.dropna(subset=["is_fraud"]).copy()

train["is_fraud"] = train["is_fraud"].astype(int)

print("Rows after removing undecided labels:", len(train))

# 5. Check that partner and product IDs are unique
print(
    "Duplicate partner IDs:",
    partners["partner_id"].duplicated().sum()
)

print(
    "Duplicate product SKUs:",
    products["sku"].duplicated().sum()
)

# 6. Add partner information
train = train.merge(
    partners,
    on="partner_id",
    how="left",
    validate="many_to_one",
    suffixes=("", "_partner")
)

test = test.merge(
    partners,
    on="partner_id",
    how="left",
    validate="many_to_one",
    suffixes=("", "_partner")
)

# 7. Add product information
train = train.merge(
    products,
    on="sku",
    how="left",
    validate="many_to_one",
    suffixes=("", "_product")
)

test = test.merge(
    products,
    on="sku",
    how="left",
    validate="many_to_one",
    suffixes=("", "_product")
)

# 8. Check missing partner/product matches
print("\n========== MERGE CHECK ==========")

print(
    "Training missing partner information:",
    train["city"].isna().sum()
)

print(
    "Test missing partner information:",
    test["city"].isna().sum()
)

print(
    "Training missing product information:",
    train["family"].isna().sum()
)

print(
    "Test missing product information:",
    test["family"].isna().sum()
)

# 9. Save prepared datasets locally
train.to_csv("data/train_prepared.csv", index=False)
test.to_csv("data/test_prepared.csv", index=False)

# 10. Final summary
print("\n========== PREPARATION SUMMARY ==========")
print("Prepared training rows:", len(train))
print("Prepared test rows:", len(test))
print("\nFraud distribution:")
print(train["is_fraud"].value_counts())

print("\nFiles saved successfully!")
