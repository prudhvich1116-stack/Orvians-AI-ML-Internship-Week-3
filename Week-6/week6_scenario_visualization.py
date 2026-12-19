import pandas as pd
import matplotlib.pyplot as plt

print("=" * 65)
print("INVOICEIQ - WEEK 6 SCENARIO VISUALIZATION")
print("=" * 65)

df = pd.read_csv("week6_cashflow_forecast_reusable.csv")

periods = df["forecast_period_days"].astype(str) + " Days"

plt.figure(figsize=(11, 6))

plt.plot(
    periods,
    df["expected_collections"] / 1e7,
    marker="o",
    linewidth=2,
    label="Expected Case"
)

plt.plot(
    periods,
    df["best_case_collections"] / 1e7,
    marker="s",
    linewidth=2,
    label="Best Case"
)

plt.plot(
    periods,
    df["worst_case_collections"] / 1e7,
    marker="^",
    linewidth=2,
    label="Worst Case"
)

plt.title("InvoiceIQ - 30/60/90 Day Cash Flow Scenarios")

plt.xlabel("Forecast Period")

plt.ylabel("Collection Amount (Crore Rs.)")

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(
    "week6_cashflow_scenario_analysis.png",
    dpi=300
)

plt.show()

print("\nScenario visualization saved successfully!")

print("WEEK 6 SCENARIO VISUALIZATION COMPLETED!")