import os
import pandas as pd
import numpy as np

print("=" * 65)
print("ORVIANS TECHNOLOGIES - WEEK 3")
print("INVOICE PAYMENT DELAY & CASH-FLOW INTELLIGENCE")
print("FEATURE ENGINEERING")
print("=" * 65)

# --------------------------------------------------
# 1. PATH CONFIGURATION
# --------------------------------------------------

INPUT_FILE = "Week-1/train_invoices_processed.csv"

OUTPUT_DIR = "Week-3/outputs"
DOC_DIR = "Week-3/documentation"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(DOC_DIR, exist_ok=True)

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("\n[1] Loading dataset...")

df = pd.read_csv(INPUT_FILE)

print("Dataset shape:", df.shape)

# --------------------------------------------------
# 3. DATE CONVERSION
# --------------------------------------------------

print("\n[2] Converting date columns...")

date_columns = [
    "invoice_date",
    "due_date",
    "payment_date"
]

for col in date_columns:
    df[col] = pd.to_datetime(df[col], errors="coerce")

# Sort chronologically
df = df.sort_values(
    ["invoice_date", "invoice_id"]
).reset_index(drop=True)

# --------------------------------------------------
# 4. TIME FEATURES
# --------------------------------------------------

print("\n[3] Creating time features...")

df["invoice_year"] = df["invoice_date"].dt.year

df["invoice_month"] = df["invoice_date"].dt.month

df["invoice_quarter"] = df["invoice_date"].dt.quarter

df["invoice_weekday"] = df["invoice_date"].dt.weekday

# Last five calendar days of the month
df["month_end_flag"] = (
    df["invoice_date"].dt.days_in_month
    - df["invoice_date"].dt.day <= 4
).astype("int8")

df["payment_terms_days"] = (
    df["due_date"] - df["invoice_date"]
).dt.days

df["days_until_due"] = df["payment_terms_days"]

# --------------------------------------------------
# 5. LEAKAGE-SAFE CUSTOMER HISTORICAL FEATURES
# --------------------------------------------------

print("\n[4] Creating leakage-safe customer history features...")

# A. Count previous invoices
df["previous_invoice_count"] = (
    df.groupby("customer_id").cumcount()
)

# B. Calculate actual payment delay for paid invoices
df["calculated_delay_days"] = np.where(
    df["payment_status"].eq("Paid"),
    (df["payment_date"] - df["due_date"]).dt.days,
    np.nan
)

# C. Calculate historical invoice value
df["previous_average_invoice_value"] = (
    df.groupby("customer_id")["total_amount"]
    .transform(
        lambda x: x.shift(1).expanding().mean()
    )
)

# D. Calculate amount relative to customer history
df["amount_relative_to_customer_average"] = (
    df["total_amount"]
    / df["previous_average_invoice_value"].replace(0, np.nan)
)

# E. Collect ALL completed payment events.
# Do not filter using payment_date < invoice_date
# on the same invoice.

payment_history = df.loc[
    df["payment_status"].eq("Paid"),
    [
        "customer_id",
        "payment_date",
        "calculated_delay_days"
    ]
].copy()

# F. Historical late-payment indicator
payment_history["historical_late"] = (
    payment_history["calculated_delay_days"] > 0
).astype(int)

# G. Sort payment events chronologically
payment_history = payment_history.sort_values(
    ["payment_date", "customer_id"]
).reset_index(drop=True)

# H. Calculate cumulative historical statistics
payment_history["history_count"] = (
    payment_history.groupby("customer_id").cumcount() + 1
)

payment_history["history_delay_sum"] = (
    payment_history.groupby("customer_id")[
        "calculated_delay_days"
    ].cumsum()
)

payment_history["history_late_sum"] = (
    payment_history.groupby("customer_id")[
        "historical_late"
    ].cumsum()
)

# I. Prepare invoice prediction records
prediction_records = df[
    ["customer_id", "invoice_date"]
].copy()

prediction_records["_original_index"] = np.arange(len(df))

prediction_records = prediction_records.sort_values(
    ["invoice_date", "customer_id"]
).reset_index(drop=True)

# J. Prepare historical payment events
history_events = payment_history.rename(
    columns={"payment_date": "history_date"}
)

# K. Match payments completed before invoice creation
matched_history = pd.merge_asof(
    prediction_records,
    history_events[
        [
            "customer_id",
            "history_date",
            "history_count",
            "history_delay_sum",
            "history_late_sum"
        ]
    ].sort_values(["history_date", "customer_id"]),
    left_on="invoice_date",
    right_on="history_date",
    by="customer_id",
    direction="backward",
    allow_exact_matches=False
)

# L. Calculate historical averages
matched_history["previous_average_delay"] = (
    matched_history["history_delay_sum"]
    / matched_history["history_count"]
)

matched_history["previous_late_payment_rate"] = (
    matched_history["history_late_sum"]
    / matched_history["history_count"]
)

# M. Restore original row order
matched_history = matched_history.sort_values(
    "_original_index"
)

df["previous_average_delay"] = (
    matched_history["previous_average_delay"].to_numpy()
)

df["previous_late_payment_rate"] = (
    matched_history["previous_late_payment_rate"].to_numpy()
)

# N. Display validation results
print("\nCustomer history features created.")

print("Historical payment events:", len(payment_history))

print(
    "Invoices with previous payment history:",
    df["previous_average_delay"].notna().sum()
)

print(
    "Invoices without previous payment history:",
    df["previous_average_delay"].isna().sum()
)

print("\nHistorical features use only completed")
print("payments available before invoice creation.")

# --------------------------------------------------
# 6. INVOICE AMOUNT FEATURES
# --------------------------------------------------

print("\n[5] Creating invoice amount features...")

df["log_total_amount"] = np.log1p(
    df["total_amount"].clip(lower=0)
)

df["amount_bucket"] = pd.cut(
    df["total_amount"],
    bins=[
        -np.inf,
        1000,
        10000,
        50000,
        100000,
        np.inf
    ],
    labels=[
        "Very Low",
        "Low",
        "Medium",
        "High",
        "Very High"
    ]
)

# --------------------------------------------------
# 7. TARGET VALIDATION
# --------------------------------------------------

print("\n[6] Validating prediction targets...")

# Only actual Paid records have usable payment outcomes.
# Non-paid payment dates are placeholders in this dataset.

df["paid_late"] = np.where(
    df["payment_status"].eq("Paid"),
    (df["calculated_delay_days"] > 0).astype(float),
    np.nan
)

df["delay_days"] = df["calculated_delay_days"]

# Cancelled invoices are not valid payment prediction targets.
# Unpaid invoices are retained for feature engineering,
# but excluded from supervised target training.

print("\nTarget distribution:")

print(df["paid_late"].value_counts(dropna=False))

print("\nDelay summary:")

print(df["delay_days"].describe())

# --------------------------------------------------
# 8. DATA QUALITY CHECKS
# --------------------------------------------------

print("\n[7] Performing quality checks...")

print("Duplicate invoice IDs:",
      df["invoice_id"].duplicated().sum())

print("Missing invoice dates:",
      df["invoice_date"].isna().sum())

print("Missing due dates:",
      df["due_date"].isna().sum())

print("Missing customer IDs:",
      df["customer_id"].isna().sum())

# --------------------------------------------------
# 9. FEATURE CATALOGUE
# --------------------------------------------------

print("\n[8] Creating feature catalogue...")

catalogue = pd.DataFrame([
    ["invoice_year", "invoice_date", "Calendar year", "Numeric"],
    ["invoice_month", "invoice_date", "Calendar month", "Numeric"],
    ["invoice_quarter", "invoice_date", "Calendar quarter", "Numeric"],
    ["invoice_weekday", "invoice_date", "Day of week", "Numeric"],
    ["month_end_flag", "invoice_date", "Last five days of month", "Binary"],
    ["payment_terms_days", "invoice_date, due_date", "Due date minus invoice date", "Numeric"],
    ["days_until_due", "invoice_date, due_date", "Payment term length at invoice date", "Numeric"],
    ["previous_invoice_count", "customer_id", "Number of earlier invoices", "Numeric"],
    ["previous_average_invoice_value", "customer_id, total_amount", "Historical customer average", "Numeric"],
    ["previous_average_delay", "customer_id, payment_date, due_date", "Previous paid invoice delay average", "Numeric"],
    ["previous_late_payment_rate", "customer_id, payment_date, due_date", "Historical late-payment proportion", "Numeric"],
    ["amount_relative_to_customer_average", "total_amount, customer history", "Current amount divided by historical average", "Numeric"],
    ["log_total_amount", "total_amount", "Logarithmic transformation", "Numeric"],
    ["amount_bucket", "total_amount", "Invoice amount category", "Categorical"]
], columns=[
    "feature_name",
    "source_columns",
    "calculation",
    "data_type"
])

catalogue.to_csv(
    f"{DOC_DIR}/feature_catalogue.csv",
    index=False
)

# --------------------------------------------------
# 10. SAVE ENGINEERED DATASET
# --------------------------------------------------

print("\n[9] Saving engineered dataset...")

df.to_csv(
    f"{OUTPUT_DIR}/week3_feature_engineered.csv",
    index=False
)

# --------------------------------------------------
# 11. LEAKAGE CHECK DOCUMENTATION
# --------------------------------------------------

leakage_note = """
WEEK 3 - DATA LEAKAGE CHECK

Prediction point:
Invoice creation date.

Historical customer features:
Calculated using earlier invoices only.
Current invoice is excluded through shift(1).

Excluded from model inputs:
- invoice_id
- invoice_number
- customer_name
- customer_email
- payment_date
- payment_status
- paid_flag
- open_flag
- cancelled_flag
- is_overdue
- paid_late
- delay_days
- calculated_delay_days
- calculated_paid_late

Important data-quality limitation:
Non-paid invoice payment dates equal due dates.
These dates are treated as placeholders and are not
used as actual payment outcomes.

Only Paid invoices are eligible for supervised
payment outcome calculations.

The dataset currently contains no positive
late-payment labels among paid invoices.
A valid binary classification model cannot
be trained until reliable late-payment examples
are available.

Preprocessing and encoding must be fitted on
training data only.
"""

with open(
    f"{DOC_DIR}/leakage_check.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(leakage_note)

# --------------------------------------------------
# 12. FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 65)

print("WEEK 3 FEATURE ENGINEERING COMPLETED")

print("=" * 65)

print("Original records:", len(df))

print("Engineered columns:", len(df.columns))

print("\nOutput files:")
print("1. week3_feature_engineered.csv")
print("2. feature_catalogue.csv")
print("3. leakage_check.txt")

print("\nIMPORTANT:")
print("Check target distribution before model training.")
print("Do not train a classifier without positive examples.")

print("\nWEEK 3 PROCESS FINISHED!")