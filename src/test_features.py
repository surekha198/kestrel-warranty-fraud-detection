
import pandas as pd
from features import add_features

# Load prepared dataset
df = pd.read_csv("data/train_prepared.csv")

# Generate new features
df_features = add_features(df)

print("\n========== FEATURE ENGINEERING RESULTS ==========")

print("Original columns:", len(df.columns))
print("New columns:", len(df_features.columns))

print("\nNew feature columns:")

new_columns = [
    col for col in df_features.columns
    if col not in df.columns
]

print(new_columns)

print("\nFeature sample:")

print(
    df_features[
        [
            "claim_price_ratio",
            "warranty_remaining_days",
            "outside_warranty",
            "has_previous_claims",
            "partner_tenure_days",
            "description_word_count",
            "inspector_note_word_count",
            "has_inspector_note"
        ]
    ].head(10).to_string(index=False)
)

print("\nMissing values in new features:")
print(df_features[new_columns].isnull().sum())

print("\nFeature engineering completed!")
