import pandas as pd
import numpy as np

print("=" * 65)
print("INVOICEIQ - WEEK 6 FULL DATA ANALYSIS")
print("=" * 65)

df = pd.read_csv("../Week-4/train_invoices_processed.csv")

print("\n1. DATASET INFORMATION")
print("Shape:", df.shape)

print("\n2. PAYMENT STATUS DISTRIBUTION")

print(df["payment_status"].value_counts())

print("\nPayment percentages:")

print(
    df["payment_status"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

print("\n3. OUTSTANDING AMOUNT ANALYSIS")

df["outstanding_amount"] = np.where(
    df["payment_status"].isin(["Pending", "Overdue"]),
    df["total_amount"],
    0
)

print("Total outstanding:")
print(df["outstanding_amount"].sum())

print("\nOutstanding by payment status:")

print(
    df.groupby("payment_status")["outstanding_amount"]
    .agg(["count", "sum", "mean"])
)

print("\n4. CUSTOMER PAYMENT HISTORY")

customer_history = df.groupby("customer_id").agg(
    customer_name=("customer_name", "first"),
    total_invoices=("invoice_id", "count"),
    paid_invoices=("paid_flag", "sum"),
    overdue_invoices=("is_overdue", "sum"),
    total_amount=("total_amount", "sum"),
    outstanding_amount=("outstanding_amount", "sum"),
    average_days_to_pay=("days_to_pay", "mean")
)

customer_history["overdue_percentage"] = (
    customer_history["overdue_invoices"]
    / customer_history["total_invoices"]
    * 100
)

print(customer_history.head(10))

print("\n5. CUSTOMER SUMMARY")

print("Total customers:", len(customer_history))

print(
    "Customers with outstanding:",
    (customer_history["outstanding_amount"] > 0).sum()
)

print(
    "Customers with overdue invoices:",
    (customer_history["overdue_invoices"] > 0).sum()
)

print("\n6. DATE ANALYSIS")

df["invoice_date"] = pd.to_datetime(
    df["invoice_date"], errors="coerce"
)

df["due_date"] = pd.to_datetime(
    df["due_date"], errors="coerce"
)

print("Invoice date range:")
print(df["invoice_date"].min(), "to", df["invoice_date"].max())

print("\nDue date range:")
print(df["due_date"].min(), "to", df["due_date"].max())

print("\n7. SAVE CUSTOMER HISTORY")

customer_history.to_csv(
    "week6_customer_history.csv"
)

print("Saved: week6_customer_history.csv")

print("\nFULL DATA ANALYSIS COMPLETED!")