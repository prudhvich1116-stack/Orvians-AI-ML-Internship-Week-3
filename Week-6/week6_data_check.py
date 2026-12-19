import pandas as pd

print("=" * 60)
print("INVOICEIQ - WEEK 6 DATA INVESTIGATION")
print("=" * 60)

file_path = "../Week-4/train_invoices_processed.csv"

df = pd.read_csv(file_path, nrows=1000)

print("\n1. DATASET SHAPE (SAMPLE)")
print(df.shape)

print("\n2. AVAILABLE COLUMNS")
for col in df.columns:
    print(col)

print("\n3. MISSING VALUES")
print(df.isnull().sum())

print("\n4. PAYMENT STATUS")
if "payment_status" in df.columns:
    print(df["payment_status"].value_counts())

print("\n5. IMPORTANT DATE COLUMNS")

for col in [
    "invoice_date",
    "due_date",
    "payment_date"
]:
    if col in df.columns:
        print(f"\n{col}")
        print(df[col].head(10))

print("\n6. CUSTOMER INFORMATION")

if "customer_id" in df.columns:
    print("Unique customers:", df["customer_id"].nunique())

print("\n7. AMOUNT INFORMATION")

for col in [
    "total_amount",
    "outstanding_amount",
    "days_to_pay",
    "is_overdue",
    "paid_late_flag"
]:
    if col in df.columns:
        print(f"\n{col}")
        print(df[col].describe())

print("\nDATA INVESTIGATION COMPLETED!")