import pandas as pd
import numpy as np

print("=" * 65)
print("INVOICEIQ - WEEK 6 INVOICE RISK SCORING")
print("=" * 65)

# 1. Load dataset
df = pd.read_csv(
    "../Week-4/train_invoices_processed.csv"
)

print("\nDataset loaded:", df.shape)

# 2. Convert date columns
df["invoice_date"] = pd.to_datetime(
    df["invoice_date"], errors="coerce"
)

df["due_date"] = pd.to_datetime(
    df["due_date"], errors="coerce"
)

# 3. Identify outstanding invoices
unpaid = df[
    df["payment_status"].isin(["Pending", "Overdue"])
].copy()

print("\nOutstanding invoices:", len(unpaid))

# 4. Calculate customer historical overdue rate
customer_history = (
    df.groupby("customer_id")
    .agg(
        total_invoices=("invoice_id", "count"),
        overdue_invoices=("is_overdue", "sum")
    )
    .reset_index()
)

customer_history["historical_overdue_rate"] = (
    customer_history["overdue_invoices"]
    / customer_history["total_invoices"]
)

# 5. Merge customer history
unpaid = unpaid.merge(
    customer_history[
        ["customer_id", "historical_overdue_rate"]
    ],
    on="customer_id",
    how="left"
)

# 6. Calculate overdue aging
# Use the latest invoice date as the dataset reference date.
reference_date = df["invoice_date"].max()

unpaid["days_past_due"] = (
    reference_date - unpaid["due_date"]
).dt.days.clip(lower=0)

unpaid["days_past_due"] = (
    unpaid["days_past_due"].fillna(0)
)

# 7. Calculate transparent heuristic risk score
history_score = (
    unpaid["historical_overdue_rate"] * 60
)

aging_score = (
    unpaid["days_past_due"].clip(0, 90) / 90 * 40
)

unpaid["risk_score"] = (
    history_score + aging_score
).clip(0, 100).round(2)

# 8. Assign risk categories
def assign_risk(score):
    if score >= 60:
        return "HIGH"
    elif score >= 30:
        return "MEDIUM"
    else:
        return "LOW"

unpaid["risk_category"] = (
    unpaid["risk_score"].apply(assign_risk)
)

# 9. Select output columns
output_columns = [
    "invoice_id",
    "invoice_number",
    "customer_id",
    "customer_name",
    "invoice_date",
    "due_date",
    "payment_status",
    "total_amount",
    "historical_overdue_rate",
    "days_past_due",
    "risk_score",
    "risk_category"
]

result = unpaid[output_columns].copy()

# 10. Save results
result.to_csv(
    "week6_invoice_risk_scores.csv",
    index=False
)

# 11. Display summary
print("\n===== RISK CATEGORY DISTRIBUTION =====")

print(
    result["risk_category"].value_counts()
)

print("\n===== RISK SCORE SUMMARY =====")

print(
    result["risk_score"].describe()
)

print("\n===== OUTSTANDING AMOUNT BY RISK =====")

print(
    result.groupby("risk_category")["total_amount"]
    .agg(["count", "sum", "mean"])
)

print("\n===== SAMPLE INVOICE RISK SCORES =====")

print(
    result[
        [
            "customer_name",
            "payment_status",
            "risk_score",
            "risk_category"
        ]
    ].head(15).to_string(index=False)
)

print("\nSaved: week6_invoice_risk_scores.csv")

print("\nINVOICE RISK SCORING COMPLETED!")