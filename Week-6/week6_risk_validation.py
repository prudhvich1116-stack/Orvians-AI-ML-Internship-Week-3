import pandas as pd
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error

print("=" * 70)
print("INVOICEIQ - WEEK 6 CUSTOMER RISK VALIDATION")
print("=" * 70)

# 1. Load dataset
df = pd.read_csv("../Week-4/train_invoices_processed.csv")

df["invoice_date"] = pd.to_datetime(
    df["invoice_date"], errors="coerce"
)

# 2. Remove cancelled invoices
df = df[
    (df["payment_status"] != "Cancelled")
    & df["invoice_date"].notna()
].copy()

# 3. Create chronological train-validation split
split_date = df["invoice_date"].quantile(0.80)

train = df[df["invoice_date"] < split_date].copy()
validation = df[df["invoice_date"] >= split_date].copy()

print("\n===== DATA SPLIT =====")
print("Split date:", split_date.date())
print("Training invoices:", len(train))
print("Validation invoices:", len(validation))

# 4. Define overdue-status target
train["overdue_target"] = (
    train["payment_status"] == "Overdue"
).astype(int)

validation["overdue_target"] = (
    validation["payment_status"] == "Overdue"
).astype(int)

print("\nTraining overdue rate:",
      round(train["overdue_target"].mean() * 100, 2), "%")

print("Validation overdue rate:",
      round(validation["overdue_target"].mean() * 100, 2), "%")

# 5. Build customer history using training data only
history = train.groupby("customer_id").agg(
    customer_name=("customer_name", "first"),
    historical_invoices=("invoice_id", "count"),
    historical_overdue=("overdue_target", "sum"),
    historical_outstanding=("total_amount", "sum")
).reset_index()

# 6. Calculate smoothed customer risk
global_rate = train["overdue_target"].mean()

smoothing = 10

history["risk_score"] = (
    (
        history["historical_overdue"]
        + smoothing * global_rate
    )
    /
    (
        history["historical_invoices"]
        + smoothing
    )
    * 100
).round(2)

# 7. Assign risk categories
def classify_risk(score):

    if score >= 15:
        return "HIGH"

    elif score >= 8:
        return "MEDIUM"

    return "LOW"


history["risk_category"] = (
    history["risk_score"].apply(classify_risk)
)

# 8. Calculate actual validation customer performance
actual = validation.groupby("customer_id").agg(
    validation_invoices=("invoice_id", "count"),
    actual_overdue=("overdue_target", "sum")
).reset_index()

actual["actual_overdue_percentage"] = (
    actual["actual_overdue"]
    / actual["validation_invoices"]
    * 100
).round(2)

# 9. Merge historical risk and validation outcomes
results = actual.merge(
    history,
    on="customer_id",
    how="left"
)

# Customers without historical records receive global risk
results["risk_score"] = (
    results["risk_score"].fillna(global_rate * 100)
)

results["risk_category"] = (
    results["risk_category"].fillna("LOW")
)

results["historical_invoices"] = (
    results["historical_invoices"].fillna(0)
)

results["customer_name"] = (
    results["customer_name"].fillna("Unknown")
)

# 10. Risk category evaluation
print("\n===== CUSTOMER RISK VALIDATION =====")

print("Customers evaluated:", len(results))

category_summary = results.groupby(
    "risk_category"
).agg(
    customers=("customer_id", "count"),
    average_risk_score=("risk_score", "mean"),
    actual_late_percentage=(
        "actual_overdue_percentage", "mean"
    )
).reset_index()

print("\n===== RISK CATEGORY RESULTS =====")
print(category_summary.to_string(index=False))

# 11. Correlation analysis
if (
    results["risk_score"].nunique() > 1
    and results["actual_overdue_percentage"].nunique() > 1
):

    correlation, p_value = spearmanr(
        results["risk_score"],
        results["actual_overdue_percentage"]
    )

    print("\n===== CORRELATION ANALYSIS =====")
    print("Spearman Correlation:", round(correlation, 4))
    print("P-value:", round(p_value, 6))

else:

    correlation = np.nan
    p_value = np.nan

    print("\nCorrelation cannot be calculated.")
    print("Insufficient variation in validation data.")

# 12. Compare predicted and actual overdue rates
results["predicted_overdue_percentage"] = (
    results["risk_score"]
)

mae = mean_absolute_error(
    results["actual_overdue_percentage"],
    results["predicted_overdue_percentage"]
)

print("\n===== VALIDATION METRICS =====")
print("Mean Absolute Error:", round(mae, 2))

# 13. Save detailed results
results.to_csv(
    "week6_risk_validation.csv",
    index=False
)

category_summary.to_csv(
    "week6_risk_validation_summary.csv",
    index=False
)

# 14. Save findings
with open(
    "week6_validation_findings.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write("INVOICEIQ - CUSTOMER RISK VALIDATION\n\n")

    file.write(f"Split date: {split_date.date()}\n")
    file.write(f"Training invoices: {len(train)}\n")
    file.write(f"Validation invoices: {len(validation)}\n")
    file.write(f"Customers evaluated: {len(results)}\n")

    file.write(
        f"\nTraining overdue rate: {global_rate * 100:.2f}%\n"
    )

    file.write(
        f"\nSpearman correlation: {correlation}\n"
    )

    file.write(f"\nMAE: {mae:.2f}\n")

    file.write("\nRISK CATEGORY RESULTS\n")
    file.write(category_summary.to_string(index=False))

    file.write(
        "\n\nIMPORTANT LIMITATION:\n"
        "This validation evaluates future overdue status, "
        "not confirmed late-payment outcomes. "
        "It does not establish calibrated late-payment "
        "probabilities. Further validation using genuine "
        "late-payment labels is required.\n"
    )

print("\nSaved:")
print("- week6_risk_validation.csv")
print("- week6_risk_validation_summary.csv")
print("- week6_validation_findings.txt")

print("\nCUSTOMER RISK VALIDATION COMPLETED!")