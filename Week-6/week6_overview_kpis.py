import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

print("=" * 70)
print("INVOICEIQ - WEEK 6 BUSINESS KPI DASHBOARD")
print("=" * 70)

BASE_DIR = Path(__file__).resolve().parent

customer_file = BASE_DIR / "week6_customer_risk_table_reusable.csv"
forecast_file = BASE_DIR / "week6_cashflow_forecast_reusable.csv"

# 1. Load datasets
customers = pd.read_csv(customer_file)
forecast = pd.read_csv(forecast_file)

print("\nCustomer records:", len(customers))
print("Forecast records:", len(forecast))

# 2. Customer risk KPIs
risk_counts = customers["risk_category"].value_counts()

total_customers = len(customers)
high_risk = int(risk_counts.get("HIGH", 0))
medium_risk = int(risk_counts.get("MEDIUM", 0))
low_risk = int(risk_counts.get("LOW", 0))

total_outstanding = customers["outstanding_amount"].sum()

# 3. Extract forecast scenarios
forecast = forecast.sort_values("forecast_period_days")

forecast_30 = forecast[forecast["forecast_period_days"] == 30].iloc[0]
forecast_60 = forecast[forecast["forecast_period_days"] == 60].iloc[0]
forecast_90 = forecast[forecast["forecast_period_days"] == 90].iloc[0]

# 4. KPI dictionary
kpis = {
    "Total_Customers": total_customers,
    "High_Risk_Customers": high_risk,
    "Medium_Risk_Customers": medium_risk,
    "Low_Risk_Customers": low_risk,
    "Total_Outstanding_Amount": round(total_outstanding, 2),
    "Expected_30_Day_Collections": forecast_30["expected_collections"],
    "Best_Case_30_Day": forecast_30["best_case_collections"],
    "Worst_Case_30_Day": forecast_30["worst_case_collections"],
    "Expected_60_Day_Collections": forecast_60["expected_collections"],
    "Best_Case_60_Day": forecast_60["best_case_collections"],
    "Worst_Case_60_Day": forecast_60["worst_case_collections"],
    "Expected_90_Day_Collections": forecast_90["expected_collections"],
    "Best_Case_90_Day": forecast_90["best_case_collections"],
    "Worst_Case_90_Day": forecast_90["worst_case_collections"]
}

# 5. Display KPI summary
print("\n===== WEEK 6 BUSINESS KPI SUMMARY =====")

for key, value in kpis.items():
    if "Amount" in key or "Collections" in key or "Case" in key:
        print(f"{key}: Rs. {value:,.2f}")
    else:
        print(f"{key}: {value:,}")

# 6. Save KPI CSV
pd.DataFrame([kpis]).to_csv(
    BASE_DIR / "week6_overview_kpis.csv",
    index=False
)

# 7. Create dashboard
fig, axes = plt.subplots(1, 2, figsize=(16, 7))

# Customer risk distribution
labels = ["HIGH", "MEDIUM", "LOW"]
values = [high_risk, medium_risk, low_risk]

axes[0].bar(labels, values)

axes[0].set_title("Customer Risk Distribution")
axes[0].set_xlabel("Risk Category")
axes[0].set_ylabel("Number of Customers")

for i, value in enumerate(values):
    axes[0].text(i, value, str(value), ha="center", va="bottom")

# Cash flow scenarios
periods = ["30 Days", "60 Days", "90 Days"]

expected = forecast["expected_collections"] / 10000000
best = forecast["best_case_collections"] / 10000000
worst = forecast["worst_case_collections"] / 10000000

axes[1].plot(periods, expected, marker="o", label="Expected Case")
axes[1].plot(periods, best, marker="s", label="Best Case")
axes[1].plot(periods, worst, marker="^", label="Worst Case")

axes[1].set_title("30/60/90 Day Cash Flow Scenarios")
axes[1].set_xlabel("Forecast Period")
axes[1].set_ylabel("Collection Amount (Crore Rs.)")
axes[1].legend()
axes[1].grid(True)

plt.suptitle(
    "InvoiceIQ - Week 6 Business Overview",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    BASE_DIR / "week6_overview_dashboard.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# 8. Save final report
with open(
    BASE_DIR / "week6_final_summary.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write("INVOICEIQ - WEEK 6 FINAL BUSINESS REPORT\n\n")

    for key, value in kpis.items():
        file.write(f"{key}: {value}\n")

    file.write("\nFORECAST ASSUMPTIONS\n")
    file.write("Overdue collection probability: 65%\n")
    file.write("Pending collection probability: 85%\n")
    file.write("Best case: 100% of eligible invoice amount\n")
    file.write("Worst case: 40% of eligible invoice amount\n")

    file.write("\nLIMITATIONS\n")
    file.write("Forecast probabilities are heuristic assumptions.\n")
    file.write("Customer risk scores are not validated late-payment probabilities.\n")

    file.write("\nWEEK 6 BUSINESS DASHBOARD COMPLETED.\n")

print("\n===== GENERATED FILES =====")
print("week6_overview_kpis.csv")
print("week6_overview_dashboard.png")
print("week6_final_summary.txt")

print("\nWEEK 6 KPI DASHBOARD GENERATED SUCCESSFULLY!")