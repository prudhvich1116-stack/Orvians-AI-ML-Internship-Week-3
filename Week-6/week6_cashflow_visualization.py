import pandas as pd
import matplotlib.pyplot as plt

print("=" * 60)
print("INVOICEIQ - CASH FLOW VISUALIZATION")
print("=" * 60)

df = pd.read_csv("week6_cashflow_forecast.csv")

plt.figure(figsize=(10, 6))

plt.plot(
    df["Forecast_Days"],
    df["Expected_Collection"] / 1e7,
    marker="o",
    label="Expected Collection"
)

plt.plot(
    df["Forecast_Days"],
    df["Best_Case"] / 1e7,
    marker="s",
    label="Best Case"
)

plt.plot(
    df["Forecast_Days"],
    df["Worst_Case"] / 1e7,
    marker="^",
    label="Worst Case"
)

plt.title("InvoiceIQ - 30/60/90 Day Cash Flow Forecast")

plt.xlabel("Forecast Period (Days)")

plt.ylabel("Collection Amount (Scaled Dataset Units)")

plt.xticks([30, 60, 90])

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(
    "week6_cashflow_forecast.png",
    dpi=300
)

plt.show()

print("\nSaved: week6_cashflow_forecast.png")

print("\nVISUALIZATION COMPLETED!")