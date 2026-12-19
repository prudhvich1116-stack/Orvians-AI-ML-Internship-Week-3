import pandas as pd
import numpy as np

print("=" * 65)
print("INVOICEIQ - WEEK 6 CUSTOMER RISK SCORING")
print("=" * 65)

# 1. Load original dataset
df = pd.read_csv(
    "../Week-4/train_invoices_processed.csv"
)

# 2. Load invoice risk scores
risk = pd.read_csv(
    "week6_invoice_risk_scores.csv"
)

print("\nOriginal dataset:", df.shape)
print("Outstanding invoices:", risk.shape)

# 3. Calculate customer historical performance
customer_history = (
    df.groupby(["customer_id", "customer_name"])
    .agg(
        total_invoices=("invoice_id", "count"),
        paid_invoices=("paid_flag", "sum"),
        overdue_invoices=("is_overdue", "sum"),
        average_days_to_pay=("days_to_pay", "mean")
    )
    .reset_index()
)

customer_history["late_payment_percentage"] = (
    customer_history["overdue_invoices"]
    / customer_history["total_invoices"] * 100
)

# 4. Calculate outstanding amount
outstanding = (
    risk.groupby("customer_id")
    .agg(
        outstanding_amount=("total_amount", "sum"),
        average_invoice_risk=("risk_score", "mean"),
        high_risk_invoices=(
            "risk_category",
            lambda x: (x == "HIGH").sum()
        ),
        outstanding_invoices=("invoice_id", "count")
    )
    .reset_index()
)

# 5. Merge customer information
customer_risk = customer_history.merge(
    outstanding,
    on="customer_id",
    how="inner"
)

# 6. Calculate customer risk score
customer_risk["risk_score"] = (
    customer_risk["late_payment_percentage"] * 0.60
    + customer_risk["average_invoice_risk"] * 0.40
).clip(0, 100).round(2)

# 7. Assign risk categories
def classify_risk(score):

    if score >= 30:
        return "HIGH"

    elif score >= 20:
        return "MEDIUM"

    return "LOW"

customer_risk["risk_category"] = (
    customer_risk["risk_score"].apply(classify_risk)
)

# 8. Round values
customer_risk["outstanding_amount"] = (
    customer_risk["outstanding_amount"].round(2)
)

customer_risk["average_days_to_pay"] = (
    customer_risk["average_days_to_pay"].round(2)
)

customer_risk["late_payment_percentage"] = (
    customer_risk["late_payment_percentage"].round(2)
)

# 9. Save customer risk table
customer_risk.to_csv(
    "week6_customer_risk_table.csv",
    index=False
)

# 10. Display results
print("\n===== CUSTOMER RISK DISTRIBUTION =====")

print(
    customer_risk["risk_category"].value_counts()
)

print("\n===== CUSTOMER RISK SUMMARY =====")

print(
    customer_risk[
        [
            "risk_score",
            "outstanding_amount",
            "average_days_to_pay",
            "late_payment_percentage"
        ]
    ].describe()
)

print("\n===== TOP 15 HIGH-RISK CUSTOMERS =====")

print(
    customer_risk.sort_values(
        "risk_score",
        ascending=False
    )[
        [
            "customer_name",
            "risk_score",
            "outstanding_amount",
            "average_days_to_pay",
            "late_payment_percentage",
            "risk_category"
        ]
    ].head(15).to_string(index=False)
)

print("\n===== CUSTOMER RISK KPI =====")

print(
    "Total customers:",
    len(customer_risk)
)

print(
    "High-risk customers:",
    (customer_risk["risk_category"] == "HIGH").sum()
)

print(
    "Total outstanding amount:",
    round(customer_risk["outstanding_amount"].sum(), 2)
)

print("\nSaved: week6_customer_risk_table.csv")

print("\nCUSTOMER RISK SCORING COMPLETED!")