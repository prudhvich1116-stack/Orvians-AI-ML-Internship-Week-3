import pandas as pd
import numpy as np
from scipy.stats import spearmanr

print("=" * 70)
print("INVOICEIQ - WEEK 6 RISK DIAGNOSTICS")
print("=" * 70)

# Load validation data
d = pd.read_csv("week6_risk_validation.csv")

# 1. Check customer history
print("\n1. CUSTOMER HISTORY")

print(d[
    [
        "historical_invoices",
        "historical_outstanding",
        "risk_score"
    ]
].describe())

# 2. Check actual overdue distribution
print("\n2. FUTURE OVERDUE DISTRIBUTION")

print(
    d["actual_overdue_percentage"].describe()
)

# 3. Compare historical and future risk
print("\n3. HISTORICAL VS FUTURE RISK")

print(
    d[
        [
            "risk_score",
            "actual_overdue_percentage"
        ]
    ].corr(method="spearman")
)

# 4. Group customers by historical risk
d["risk_quartile"] = pd.qcut(
    d["risk_score"],
    q=4,
    labels=["Q1", "Q2", "Q3", "Q4"],
    duplicates="drop"
)

quartile_results = d.groupby(
    "risk_quartile",
    observed=True
).agg(
    customers=("customer_id", "count"),
    historical_risk=("risk_score", "mean"),
    future_overdue=("actual_overdue_percentage", "mean")
)

print("\n4. RISK QUARTILE ANALYSIS")
print(quartile_results.round(2))

# 5. Calculate correlation
corr, p = spearmanr(
    d["risk_score"],
    d["actual_overdue_percentage"]
)

print("\n5. CORRELATION")
print("Spearman:", round(corr, 5))
print("P-value:", round(p, 5))

# 6. Investigate actual label distribution
print("\n6. VALIDATION LABEL DISTRIBUTION")

print(
    d["actual_overdue_percentage"].value_counts().head(15)
)

# 7. Save diagnostic report
quartile_results.to_csv(
    "week6_risk_quartile_analysis.csv"
)

with open(
    "week6_risk_diagnostics_report.txt",
    "w",
    encoding="utf-8"
) as f:

    f.write("INVOICEIQ WEEK 6 RISK DIAGNOSTICS\n\n")

    f.write("RISK QUARTILE ANALYSIS\n")
    f.write(quartile_results.to_string())

    f.write(f"\n\nSpearman Correlation: {corr}")
    f.write(f"\nP-value: {p}")

    f.write(
        "\n\nInterpretation: "
        "The predictive relationship must be assessed "
        "using genuine historical and future outcomes. "
        "A weak correlation indicates limited predictive "
        "signal in the current customer risk score."
    )

print("\nDiagnostic files saved successfully!")

print("\nWEEK 6 RISK DIAGNOSTICS COMPLETED!")