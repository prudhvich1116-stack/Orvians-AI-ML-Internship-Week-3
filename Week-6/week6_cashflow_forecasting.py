import pandas as pd
import numpy as np

print("=" * 65)
print("INVOICEIQ - WEEK 6 CASH FLOW FORECASTING")
print("=" * 65)

# 1. Load invoice data
df = pd.read_csv(
    "../Week-4/train_invoices_processed.csv"
)

df["due_date"] = pd.to_datetime(
    df["due_date"], errors="coerce"
)

# 2. Select unpaid invoices
unpaid = df[
    df["payment_status"].isin(["Pending", "Overdue"])
].copy()

# 3. Define reference date
reference_date = pd.to_datetime(
    df["invoice_date"]
).max()

print("\nReference date:", reference_date.date())

# 4. Calculate expected payment date
unpaid["expected_payment_date"] = unpaid["due_date"]

# Already overdue invoices are assumed to require
# an additional 15 days for expected collection.
overdue_mask = unpaid["payment_status"] == "Overdue"

unpaid.loc[
    overdue_mask,
    "expected_payment_date"
] = (
    unpaid.loc[overdue_mask, "due_date"]
    + pd.Timedelta(days=15)
)

# 5. Calculate payment probability
unpaid["payment_probability"] = np.where(
    unpaid["payment_status"] == "Overdue",
    0.65,
    0.85
)

# 6. Expected collection amount
unpaid["expected_collection"] = (
    unpaid["total_amount"]
    * unpaid["payment_probability"]
)

# 7. Calculate forecast windows
periods = [30, 60, 90]

results = []

for days in periods:

    future_date = (
        reference_date + pd.Timedelta(days=days)
    )

    eligible = unpaid[
        unpaid["expected_payment_date"] <= future_date
    ]

    expected = eligible["expected_collection"].sum()

    best_case = eligible["total_amount"].sum()

    worst_case = eligible["total_amount"].sum() * 0.40

    results.append({
        "Forecast_Days": days,
        "Expected_Collection": round(expected, 2),
        "Best_Case": round(best_case, 2),
        "Worst_Case": round(worst_case, 2),
        "Eligible_Invoices": len(eligible)
    })

forecast = pd.DataFrame(results)

# 8. Save forecast
forecast.to_csv(
    "week6_cashflow_forecast.csv",
    index=False
)

# 9. Display results
print("\n===== CASH FLOW FORECAST =====")

print(forecast.to_string(index=False))

print("\n===== TOTAL OUTSTANDING =====")

print(round(unpaid["total_amount"].sum(), 2))

print("\n===== EXPECTED COLLECTIONS =====")

for _, row in forecast.iterrows():

    print(
        f"{int(row['Forecast_Days'])} Days: "
        f"{row['Expected_Collection']:,.2f}"
    )

print("\nSaved: week6_cashflow_forecast.csv")

print("\nCASH FLOW FORECASTING COMPLETED!")