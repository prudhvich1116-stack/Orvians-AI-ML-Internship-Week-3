import pandas as pd
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image,
    PageBreak
)

BASE_DIR = Path(__file__).resolve().parent

OUTPUT = BASE_DIR / "InvoiceIQ_Week6_Project_Report.pdf"

# Load actual project outputs
kpis = pd.read_csv(BASE_DIR / "week6_overview_kpis.csv")
forecast = pd.read_csv(BASE_DIR / "week6_cashflow_forecast_reusable.csv")
customers = pd.read_csv(BASE_DIR / "week6_customer_risk_table_reusable.csv")

kpi = kpis.iloc[0]

styles = getSampleStyleSheet()

title_style = ParagraphStyle(
    "ReportTitle",
    parent=styles["Title"],
    fontSize=23,
    leading=30,
    alignment=1,
    textColor=colors.HexColor("#17365D")
)

heading_style = ParagraphStyle(
    "SectionHeading",
    parent=styles["Heading2"],
    textColor=colors.HexColor("#17365D"),
    spaceBefore=15,
    spaceAfter=8
)

body_style = ParagraphStyle(
    "ReportBody",
    parent=styles["BodyText"],
    fontSize=9,
    leading=14
)

doc = SimpleDocTemplate(
    str(OUTPUT),
    pagesize=A4,
    rightMargin=45,
    leftMargin=45,
    topMargin=45,
    bottomMargin=45
)

story = []

def heading(text):
    story.append(Paragraph(text, heading_style))

def paragraph(text):
    story.append(Paragraph(text, body_style))
    story.append(Spacer(1, 8))

def add_table(data):
    table = Table(data, repeatRows=1)

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0),
         colors.HexColor("#17365D")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("PADDING", (0, 0), (-1, -1), 6),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE")
    ]))

    story.append(table)
    story.append(Spacer(1, 12))


# COVER PAGE
story.append(Spacer(1, 100))

story.append(Paragraph(
    "INVOICEIQ",
    title_style
))

story.append(Paragraph(
    "AI/ML Based Invoice Risk Analysis & Cash Flow Forecasting",
    styles["Heading2"]
))

story.append(Spacer(1, 35))

paragraph(
    "<b>Internship:</b> Orvians AI/ML Internship"
)

paragraph(
    "<b>Project:</b> InvoiceIQ – Week 6"
)

paragraph(
    "<b>Technology:</b> Python, Pandas, NumPy, "
    "Matplotlib, Scikit-learn"
)

paragraph(
    "<b>Report Type:</b> Technical and Business Analysis"
)

story.append(Spacer(1, 100))

paragraph(
    "Prepared as a project report documenting customer risk "
    "analysis, invoice forecasting, scenario evaluation "
    "and business intelligence."
)

story.append(PageBreak())


# 1. INTRODUCTION
heading("1. Project Introduction")

paragraph(
    "InvoiceIQ is an invoice analytics project developed during "
    "the Orvians AI/ML internship. It focuses on analyzing "
    "invoice payment information, evaluating customer risk, "
    "estimating outstanding collections and presenting "
    "cash-flow forecasts."
)


# 2. OBJECTIVES
heading("2. Project Objectives")

for item in [
    "Analyze historical invoice and payment information.",
    "Generate invoice-level risk scores.",
    "Evaluate customer payment and overdue patterns.",
    "Develop customer-level risk categories.",
    "Estimate expected collections over 30, 60 and 90 days.",
    "Compare expected, best-case and worst-case scenarios.",
    "Generate business KPIs and visual dashboards."
]:
    paragraph("• " + item)


# 3. DATASET
heading("3. Dataset Description")

paragraph(
    "The Week 4 processed training dataset contains "
    "2,500,000 invoice records. The invoice risk scoring "
    "output contains 675,304 outstanding invoice records."
)

paragraph(
    "Important fields include invoice ID, customer ID, "
    "invoice date, due date, payment status, total amount "
    "and risk score."
)


# 4. TECHNOLOGIES
heading("4. Technologies Used")

paragraph(
    "<b>Python:</b> Main programming language.<br/>"
    "<b>Pandas:</b> Data manipulation and aggregation.<br/>"
    "<b>NumPy:</b> Numerical operations.<br/>"
    "<b>Matplotlib:</b> Business visualizations.<br/>"
    "<b>Scikit-learn:</b> Validation metrics.<br/>"
    "<b>ReportLab:</b> PDF report generation."
)


# 5. CUSTOMER RISK ANALYSIS
heading("5. Customer Risk Analysis")

paragraph(
    "Customer risk scoring combines historical overdue "
    "performance and average invoice-level risk scores."
)

risk_data = [
    ["Risk Category", "Customers"],
    ["HIGH", str(int(kpi["High_Risk_Customers"]))],
    ["MEDIUM", str(int(kpi["Medium_Risk_Customers"]))],
    ["LOW", str(int(kpi["Low_Risk_Customers"]))],
    ["TOTAL", str(int(kpi["Total_Customers"]))]
]

add_table(risk_data)


# 6. RISK VALIDATION
heading("6. Customer Risk Validation")

paragraph(
    "Chronological validation was performed using a "
    "historical training period and a later validation period."
)

paragraph(
    "The validation produced a Spearman correlation of "
    "approximately 0.0013 and an MAE of 10.03 percentage "
    "points. This indicates that the current customer risk "
    "score has almost no demonstrated relationship with "
    "future overdue status."
)

paragraph(
    "The current risk scores should therefore be treated "
    "as exploratory indicators rather than validated "
    "late-payment probabilities."
)


# 7. CASH FLOW FORECASTING
heading("7. Cash Flow Forecasting")

paragraph(
    "InvoiceIQ estimates expected collections over three "
    "forecast horizons using outstanding invoice amounts, "
    "expected payment dates and heuristic payment probabilities."
)

forecast_data = [
    [
        "Period",
        "Expected Collections (Rs.)",
        "Eligible Invoices"
    ]
]

for _, row in forecast.iterrows():
    forecast_data.append([
        f"{int(row['forecast_period_days'])} Days",
        f"{row['expected_collections']:,.2f}",
        f"{int(row['eligible_invoices']):,}"
    ])

add_table(forecast_data)


# 8. SCENARIO ANALYSIS
heading("8. Best-Case and Worst-Case Analysis")

paragraph(
    "Three collection scenarios were generated using "
    "assumption-based collection rates."
)

scenario_data = [
    ["Period", "Expected (Rs.)", "Best (Rs.)", "Worst (Rs.)"]
]

for _, row in forecast.iterrows():
    scenario_data.append([
        f"{int(row['forecast_period_days'])} Days",
        f"{row['expected_collections']:,.0f}",
        f"{row['best_case_collections']:,.0f}",
        f"{row['worst_case_collections']:,.0f}"
    ])

add_table(scenario_data)

paragraph(
    "Best-case assumptions use 100% collection of eligible "
    "invoice amounts. Worst-case assumptions use 40%. "
    "These are illustrative scenarios, not statistical "
    "confidence intervals."
)


# 9. BUSINESS KPIs
heading("9. Business KPI Summary")

kpi_data = [["Business Metric", "Value"]]

for key, value in kpi.items():
    kpi_data.append([
        key.replace("_", " "),
        f"{value:,.2f}" if isinstance(value, float)
        else f"{value:,}"
    ])

add_table(kpi_data)


# 10. DASHBOARD
heading("10. Business Dashboard")

dashboard = BASE_DIR / "week6_overview_dashboard.png"

if dashboard.exists():
    img = Image(str(dashboard), width=7*inch, height=3.5*inch)
    story.append(img)
    story.append(Spacer(1, 12))

scenario_chart = BASE_DIR / "week6_cashflow_forecast.png"

if scenario_chart.exists():
    img = Image(str(scenario_chart), width=7*inch, height=3.5*inch)
    story.append(img)

story.append(PageBreak())


# 11. LIMITATIONS
heading("11. Project Limitations")

paragraph(
    "1. Collection probabilities are heuristic assumptions "
    "and are not calibrated model predictions."
)

paragraph(
    "2. Customer risk validation showed almost no correlation "
    "with future overdue status."
)

paragraph(
    "3. Best-case and worst-case scenarios are assumption-based."
)

paragraph(
    "4. The forecasts should be interpreted as exploratory "
    "business estimates rather than guaranteed collections."
)


# 12. CONCLUSION
heading("12. Conclusion")

paragraph(
    "InvoiceIQ Week 6 integrates customer risk analysis, "
    "invoice-level risk scoring, cash-flow forecasting, "
    "scenario analysis and business KPI visualization."
)

paragraph(
    "The project demonstrates the use of Python-based "
    "data analytics to transform invoice records into "
    "structured business insights. Further model calibration "
    "and validation are required before using the risk scores "
    "for operational financial decisions."
)


# Footer
def add_footer(canvas, document):
    canvas.saveState()

    canvas.setFont("Helvetica", 8)
    canvas.drawString(45, 25, "InvoiceIQ - Orvians AI/ML Internship")
    canvas.drawRightString(
        A4[0] - 45,
        25,
        f"Page {document.page}"
    )

    canvas.restoreState()


# BUILD PDF
doc.build(
    story,
    onFirstPage=add_footer,
    onLaterPages=add_footer
)

print("=" * 65)
print("INVOICEIQ WEEK 6 PDF REPORT GENERATED")
print("=" * 65)
print("Report:", OUTPUT.name)
print("Customers:", len(customers))
print("Forecast periods:", len(forecast))
print("PDF size:", round(OUTPUT.stat().st_size / 1024, 2), "KB")