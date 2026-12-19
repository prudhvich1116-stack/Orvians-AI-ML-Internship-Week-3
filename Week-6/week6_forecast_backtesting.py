import pandas as pd
import numpy as np

from sklearn.metrics import mean_absolute_error, mean_squared_error

print("=" * 70)
print("INVOICEIQ - WEEK 6 FORECAST BACK-TESTING")
print("=" * 70)

# 1. Load historical invoice dataset
df = pd.read_csv("../Week-4/train_invoices_processed.csv")

# 2. Convert date columns
for col in ["invoice_date", "due_date", "payment_date"]:
    df[col] = pd.to_datetime(df[col], errors="coerce")

# 3. Define historical reference date
reference_date = pd.Timestamp("2023-06-30")

print("\nHistorical Reference Date:", reference_date.date())

# 4. Select invoices created on or before reference date
historical = df[
    (df["invoice_date"] <= reference_date)
    & (df["payment_status"] != "Cancelled")
].copy()

# 5. Identify invoices unpaid at reference date
unpaid = historical[
    historical["payment_date"].isna()
    | (historical["payment_date"] > reference_date)
].copy()

unpaid = unpaid.dropna(subset=["due_date", "total_amount"])

print("\nHistorical invoices:", len(historical))
print("Unpaid invoices at reference date:", len(unpaid))

# 6. Estimate expected payment dates
unpaid["expected_payment_date"] = unpaid["due_date"]

overdue_mask = unpaid["due_date"] < reference_date

unpaid.loc[
    overdue_mask, "expected_payment_date"
] = (
    unpaid.loc[overdue_mask, "due_date"]
    + pd.Timedelta(days=15)
)

# 7. Estimate payment probabilities
unpaid["payment_probability"] = np.where(
    overdue_mask,
    0.65,
    0.85
)

# 8. Calculate predicted collections
unpaid["predicted_collection"] = (
    unpaid["total_amount"]
    * unpaid["payment_probability"]
)

# 9. Calculate actual collections and forecast
periods = [30, 60, 90]
results = []

for days in periods:

    future_date = reference_date + pd.Timedelta(days=days)

    # Predicted collections within forecast window
    eligible = unpaid[
        (unpaid["expected_payment_date"] > reference_date)
        & (unpaid["expected_payment_date"] <= future_date)
    ]

    predicted = eligible["predicted_collection"].sum()

    # Actual collections during the same period
    actual_invoices = unpaid[
        (unpaid["payment_date"] > reference_date)
        & (unpaid["payment_date"] <= future_date)
    ]

    actual = actual_invoices["total_amount"].sum()

    error = predicted - actual

    percentage_error = (
        abs(error) / actual * 100
        if actual > 0 else np.nan
    )

    results.append({
        "Forecast_Days": days,
        "Predicted_Collection": round(predicted, 2),
        "Actual_Collection": round(actual, 2),
        "Forecast_Error": round(error, 2),
        "Absolute_Error": round(abs(error), 2),
        "Percentage_Error": round(percentage_error, 2)
        if pd.notna(percentage_error) else np.nan,
        "Eligible_Invoices": len(eligible),
        "Actual_Paid_Invoices": len(actual_invoices)
    })

# 10. Create results DataFrame
results_df = pd.DataFrame(results)

# 11. Calculate evaluation metrics
mae = mean_absolute_error(
    results_df["Actual_Collection"],
    results_df["Predicted_Collection"]
)

rmse = np.sqrt(
    mean_squared_error(
        results_df["Actual_Collection"],
        results_df["Predicted_Collection"]
    )
)

valid_mape = results_df["Percentage_Error"].dropna()

mape = valid_mape.mean() if len(valid_mape) else np.nan

# 12. Save back-testing results
results_df.to_csv(
    "week6_forecast_backtest_results.csv",
    index=False
)

# 13. Generate report
report = f"""
INVOICEIQ - WEEK 6 FORECAST BACK-TESTING REPORT

Historical Reference Date: {reference_date.date()}

Historical Invoices: {len(historical)}
Unpaid Invoices: {len(unpaid)}

FORECAST RESULTS

{results_df.to_string(index=False)}

EVALUATION METRICS

MAE: {mae:,.2f}
RMSE: {rmse:,.2f}
MAPE: {mape:.2f}% if defined

FORMULAS

Forecast Error = Predicted Collection - Actual Collection

MAE = Mean Absolute Error

RMSE = Root Mean Squared Error

MAPE = Mean Absolute Percentage Error

ASSUMPTIONS

1. Historical reference date is 30 June 2023.
2. Only invoices available by the reference date are considered.
3. Cancelled invoices are excluded.
4. Overdue invoices are assigned a 15-day expected delay.
5. Payment probabilities are 65% for overdue invoices
   and 85% for invoices not yet overdue.
6. Actual collections are determined using payment dates.

LIMITATIONS

The probabilities and expected delays are heuristic assumptions,
not calibrated model predictions. Results should be interpreted
as exploratory back-testing.

"""

with open(
    "week6_forecast_backtest_report.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(report)

# 14. Display results
print("\n===== BACK-TESTING RESULTS =====")
print(results_df.to_string(index=False))

print("\n===== EVALUATION METRICS =====")
print(f"MAE  : {mae:,.2f}")
print(f"RMSE : {rmse:,.2f}")
print(f"MAPE : {mape:.2f}%" if pd.notna(mape) else "MAPE: Undefined")

print("\nSaved:")
print("- week6_forecast_backtest_results.csv")
print("- week6_forecast_backtest_report.txt")

print("\nFORECAST BACK-TESTING COMPLETED!")