import pandas as pd
from pathlib import Path


# ==========================================================
# INVOICEIQ - WEEK 6 REUSABLE FORECASTING MODULE
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR.parent / "Week-4" / "train_invoices_processed.csv"
INVOICE_RISK_FILE = BASE_DIR / "week6_invoice_risk_scores.csv"

CUSTOMER_OUTPUT = BASE_DIR / "week6_customer_risk_table_reusable.csv"
FORECAST_OUTPUT = BASE_DIR / "week6_cashflow_forecast_reusable.csv"


def load_data():

    print("\nLoading InvoiceIQ datasets...")

    invoices = pd.read_csv(DATA_FILE)
    invoice_risk = pd.read_csv(INVOICE_RISK_FILE)

    invoices["invoice_date"] = pd.to_datetime(
        invoices["invoice_date"], errors="coerce"
    )

    invoices["due_date"] = pd.to_datetime(
        invoices["due_date"], errors="coerce"
    )

    invoice_risk["due_date"] = pd.to_datetime(
        invoice_risk["due_date"], errors="coerce"
    )

    if "payment_date" in invoices.columns:
        invoices["payment_date"] = pd.to_datetime(
            invoices["payment_date"], errors="coerce"
        )

    print("Invoice records:", len(invoices))
    print("Risk-scored records:", len(invoice_risk))

    return invoices, invoice_risk


# ==========================================================
# CUSTOMER RISK ANALYSIS
# ==========================================================

def build_customer_risk(invoices, invoice_risk):

    print("\nGenerating customer risk table...")

    customer_history = (
        invoices.groupby(["customer_id", "customer_name"])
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

    outstanding = (
        invoice_risk.groupby("customer_id")
        .agg(
            outstanding_amount=("total_amount", "sum"),
            average_invoice_risk=("risk_score", "mean"),
            high_risk_invoices=(
                "risk_category",
                lambda values: (values == "HIGH").sum()
            ),
            outstanding_invoices=("invoice_id", "count")
        )
        .reset_index()
    )

    customer_risk = customer_history.merge(
        outstanding,
        on="customer_id",
        how="inner"
    )

    customer_risk["risk_score"] = (
        customer_risk["late_payment_percentage"] * 0.60
        + customer_risk["average_invoice_risk"] * 0.40
    ).clip(0, 100).round(2)

    def classify_risk(score):

        if score >= 40:
            return "HIGH"

        elif score >= 20:
            return "MEDIUM"

        return "LOW"

    customer_risk["risk_category"] = (
        customer_risk["risk_score"].apply(classify_risk)
    )

    customer_risk.to_csv(CUSTOMER_OUTPUT, index=False)

    print("\nCustomer risk distribution:")
    print(customer_risk["risk_category"].value_counts())

    print("\nCustomer risk report saved:", CUSTOMER_OUTPUT.name)

    return customer_risk


# ==========================================================
# CASH FLOW FORECASTING
# ==========================================================

def forecast_cashflow(invoice_risk, reference_date=None):

    print("\nGenerating cash-flow forecast...")

    if reference_date is None:
        reference_date = pd.Timestamp("2023-12-31")
    else:
        reference_date = pd.Timestamp(reference_date)

    outstanding = invoice_risk[
        invoice_risk["payment_status"].isin(
            ["Pending", "Overdue"]
        )
    ].copy()

    outstanding["due_date"] = pd.to_datetime(
        outstanding["due_date"],
        errors="coerce"
    )

    outstanding = outstanding.dropna(
        subset=["due_date", "total_amount"]
    )

    # Remove duplicate invoice records if present
    outstanding = outstanding.drop_duplicates(
        subset=["invoice_id"]
    )

    # Identify overdue invoices
    overdue_mask = (
        (outstanding["payment_status"] == "Overdue")
        | (outstanding["due_date"] <= reference_date)
    )

    # Expected payment dates
    outstanding["expected_payment_date"] = (
        outstanding["due_date"]
    )

    outstanding.loc[
        overdue_mask,
        "expected_payment_date"
    ] = reference_date + pd.Timedelta(days=15)

    # Payment probability assumptions
    outstanding["payment_probability"] = 0.85

    outstanding.loc[
        overdue_mask,
        "payment_probability"
    ] = 0.65

    # Expected collections
    outstanding["expected_collection"] = (
        outstanding["total_amount"]
        * outstanding["payment_probability"]
    )

    results = []

    # Cumulative forecast periods
    for days in [30, 60, 90]:

        forecast_end = (
            reference_date + pd.Timedelta(days=days)
        )

        eligible = outstanding[
            outstanding["expected_payment_date"]
            <= forecast_end
        ]

        # Expected scenario
        expected = eligible["expected_collection"].sum()

        # Best-case scenario: all eligible invoices collected
        best_case = eligible["total_amount"].sum()

        # Worst-case scenario: only 40% collected
        worst_case = eligible["total_amount"].sum() * 0.40

        results.append({

            "forecast_period_days": days,

            "reference_date": reference_date.date(),

            "forecast_end_date": forecast_end.date(),

            "expected_collections": round(expected, 2),

            "best_case_collections": round(best_case, 2),

            "worst_case_collections": round(worst_case, 2),

            "eligible_invoice_amount": round(
                eligible["total_amount"].sum(), 2
            ),

            "eligible_invoices": len(eligible)

        })

    forecast = pd.DataFrame(results)

    # Save forecast
    forecast.to_csv(
        FORECAST_OUTPUT,
        index=False
    )

    print("\n" + "=" * 70)
    print("INVOICEIQ - 30/60/90 DAY CASH FLOW FORECAST")
    print("=" * 70)

    print(forecast.to_string(index=False))

    print("\n===== TOTAL OUTSTANDING AMOUNT =====")

    print(
        f"{outstanding['total_amount'].sum():,.2f}"
    )

    print("\n===== FORECAST SCENARIO SUMMARY =====")

    for _, row in forecast.iterrows():

        print(f"\n{int(row['forecast_period_days'])} DAYS")

        print(
            f"Expected Collection: "
            f"{row['expected_collections']:,.2f}"
        )

        print(
            f"Best Case: "
            f"{row['best_case_collections']:,.2f}"
        )

        print(
            f"Worst Case: "
            f"{row['worst_case_collections']:,.2f}"
        )

    print("\nForecast report saved:", FORECAST_OUTPUT.name)

    return forecast


# ==========================================================
# MAIN FUNCTION
# ==========================================================

def main():

    print("=" * 70)
    print("INVOICEIQ - WEEK 6 REUSABLE FORECASTING")
    print("=" * 70)

    invoices, invoice_risk = load_data()

    customer_risk = build_customer_risk(
        invoices,
        invoice_risk
    )

    forecast = forecast_cashflow(invoice_risk)

    print("\n" + "=" * 70)
    print("WEEK 6 FORECASTING COMPLETED")
    print("=" * 70)

    print("Customer records generated:", len(customer_risk))

    print("Forecast periods generated:", len(forecast))

    print("\nAll forecast scenarios generated successfully!")


if __name__ == "__main__":
    main()