
import os
import pandas as pd

print("=" * 65)
print("ORVIANS TECHNOLOGIES - WEEK 3")
print("DATE-BASED CHRONOLOGICAL SPLITTING")
print("=" * 65)

INPUT_FILE = "Week-3/outputs/week3_feature_engineered.csv"
OUTPUT_DIR = "Week-3/outputs/splits"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("\n[1] Loading dataset...")

df = pd.read_csv(
    INPUT_FILE,
    parse_dates=["invoice_date"]
)

print("Dataset shape:", df.shape)

print("\n[2] Validating data...")

if df["invoice_date"].isna().any():
    raise ValueError("Missing invoice dates found.")

if df["invoice_id"].duplicated().any():
    raise ValueError("Duplicate invoice IDs found.")

print("\n[3] Sorting chronologically...")

df = df.sort_values(
    ["invoice_date", "invoice_id"]
).reset_index(drop=True)

print("\n[4] Calculating date boundaries...")

unique_dates = sorted(df["invoice_date"].unique())

total_dates = len(unique_dates)

train_date_end = unique_dates[
    int(total_dates * 0.70) - 1
]

validation_date_end = unique_dates[
    int(total_dates * 0.85) - 1
]

train_df = df[
    df["invoice_date"] <= train_date_end
].copy()

validation_df = df[
    (df["invoice_date"] > train_date_end) &
    (df["invoice_date"] <= validation_date_end)
].copy()

test_df = df[
    df["invoice_date"] > validation_date_end
].copy()

print("\n[5] Validating chronological order...")

assert train_df["invoice_date"].max() < validation_df["invoice_date"].min()
assert validation_df["invoice_date"].max() < test_df["invoice_date"].min()

assert len(train_df) + len(validation_df) + len(test_df) == len(df)

print("\n[6] Saving datasets...")

train_df.to_csv(
    f"{OUTPUT_DIR}/train.csv",
    index=False
)

validation_df.to_csv(
    f"{OUTPUT_DIR}/validation.csv",
    index=False
)

test_df.to_csv(
    f"{OUTPUT_DIR}/test.csv",
    index=False
)

print("\n" + "=" * 65)
print("DATE-BASED SPLITTING COMPLETED")
print("=" * 65)

for name, data in [
    ("TRAIN", train_df),
    ("VALIDATION", validation_df),
    ("TEST", test_df)
]:
    print(f"\n{name}")
    print("Records:", len(data))
    print("Start:", data["invoice_date"].min())
    print("End:", data["invoice_date"].max())
    print("Percentage:", round(len(data) / len(df) * 100, 2))

print("\nAll invoices sharing a date remain in the same split.")
print("=" * 65)
