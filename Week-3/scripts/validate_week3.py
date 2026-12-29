import os
import json
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import load_npz

print("=" * 65)
print("ORVIANS TECHNOLOGIES - WEEK 3")
print("FINAL DATA VALIDATION")
print("=" * 65)

BASE = "Week-3/outputs"

SPLIT_DIR = f"{BASE}/splits"
PREPROCESS_DIR = f"{BASE}/preprocessed"

DOC_DIR = "Week-3/documentation"

os.makedirs(DOC_DIR, exist_ok=True)

errors = []
warnings = []

# --------------------------------------------------
# 1. LOAD METADATA
# --------------------------------------------------

print("\n[1] Loading metadata...")

datasets = {}

for name in ["train", "validation", "test"]:

    path = f"{PREPROCESS_DIR}/{name}_metadata.csv"

    data = pd.read_csv(path)

    datasets[name] = data

    print(name, data.shape)

# --------------------------------------------------
# 2. CHRONOLOGICAL VALIDATION
# --------------------------------------------------

print("\n[2] Checking chronological splits...")

boundaries = {}

for name in ["train", "validation", "test"]:

    data = pd.read_csv(
        f"{SPLIT_DIR}/{name}.csv",
        usecols=["invoice_date"]
    )

    dates = pd.to_datetime(
        data["invoice_date"],
        errors="coerce"
    )

    start = dates.min()
    end = dates.max()

    boundaries[name] = (start, end)

    print(
        name,
        "Start:", start,
        "End:", end,
        "Records:", len(data)
    )

if not (
    boundaries["train"][1]
    < boundaries["validation"][0]
    and
    boundaries["validation"][1]
    < boundaries["test"][0]
):
    errors.append("Chronological split validation failed.")

# --------------------------------------------------
# 3. DUPLICATE CHECK
# --------------------------------------------------

print("\n[3] Checking duplicate invoice IDs...")

all_ids = []

for name, data in datasets.items():

    if "invoice_id" not in data.columns:
        errors.append(f"{name}: invoice_id missing.")
        continue

    duplicates = data["invoice_id"].duplicated().sum()

    print(name, "duplicates:", duplicates)

    if duplicates:
        errors.append(f"{name}: duplicate invoice IDs.")

    all_ids.extend(data["invoice_id"].tolist())

cross_duplicates = pd.Series(all_ids).duplicated().sum()

print("Cross-split duplicates:", cross_duplicates)

if cross_duplicates:
    errors.append("Duplicate IDs across splits.")

# --------------------------------------------------
# 4. TARGET VALIDATION
# --------------------------------------------------

print("\n[4] Checking targets...")

for name, data in datasets.items():

    print("\n", name.upper())

    for target in ["paid_late", "delay_days"]:

        if target not in data.columns:
            errors.append(
                f"{name}: missing target {target}"
            )
            continue

        print(f"{target} distribution:")
        print(data[target].value_counts(dropna=False))

# --------------------------------------------------
# 5. TRANSFORMED MATRIX VALIDATION
# --------------------------------------------------

print("\n[5] Checking transformed matrices...")

matrices = {}

for name in ["train", "validation", "test"]:

    path = f"{PREPROCESS_DIR}/X_{name}.npz"

    matrix = load_npz(path)

    matrices[name] = matrix

    print(name, matrix.shape)

    if matrix.shape[0] != len(datasets[name]):
        errors.append(
            f"{name}: matrix and metadata row counts differ."
        )

    if not np.isfinite(matrix.data).all():
        errors.append(
            f"{name}: matrix contains invalid numeric values."
        )

# --------------------------------------------------
# 6. FEATURE NAMES
# --------------------------------------------------

print("\n[6] Checking feature names...")

with open(
    f"{PREPROCESS_DIR}/feature_names.json",
    "r"
) as file:

    feature_names = json.load(file)

print("Feature count:", len(feature_names))

if matrices["train"].shape[1] != len(feature_names):
    errors.append("Feature count mismatch.")

# --------------------------------------------------
# 7. PREPROCESSING PIPELINE
# --------------------------------------------------

print("\n[7] Loading preprocessing pipeline...")

pipeline = joblib.load(
    f"{PREPROCESS_DIR}/preprocessing_pipeline.joblib"
)

print("Pipeline type:", type(pipeline).__name__)

# ColumnTransformer uses transformers_,
# not named_steps.

if hasattr(pipeline, "transformers_"):

    print("\nFitted transformations:")

    for name, transformer, columns in pipeline.transformers_:

        print(
            name,
            "->",
            type(transformer).__name__,
            "| Columns:", len(columns)
            if hasattr(columns, "__len__")
            else columns
        )

else:
    warnings.append(
        "Pipeline does not expose fitted transformers_."
    )

# --------------------------------------------------
# 8. CLASSIFICATION TARGET CHECK
# --------------------------------------------------

print("\n[8] Checking classification feasibility...")

train_targets = datasets["train"]["paid_late"]

positive = (train_targets == 1).sum()
negative = (train_targets == 0).sum()

print("Positive late-payment records:", positive)
print("Negative records:", negative)

if positive == 0:

    warnings.append(
        "No positive late-payment examples. "
        "Classification training is not currently feasible."
    )

# --------------------------------------------------
# 9. FINAL REPORT
# --------------------------------------------------

print("\n" + "=" * 65)
print("WEEK 3 VALIDATION REPORT")
print("=" * 65)

print("\nERRORS:", len(errors))

for item in errors:
    print("ERROR:", item)

print("\nWARNINGS:", len(warnings))

for item in warnings:
    print("WARNING:", item)

if not errors:

    print("\nRESULT: STRUCTURAL VALIDATION PASSED")

else:

    print("\nRESULT: VALIDATION FAILED")

report = [
    "ORVIANS TECHNOLOGIES - WEEK 3",
    "FINAL VALIDATION REPORT",
    "=" * 50,
    "",
    f"Errors: {len(errors)}",
    f"Warnings: {len(warnings)}",
    "",
    "ERROR DETAILS:"
]

report.extend(errors)

report.extend(["", "WARNING DETAILS:"])
report.extend(warnings)

report.extend([
    "",
    "Validation covers:",
    "- Chronological split boundaries",
    "- Invoice ID uniqueness",
    "- Target availability",
    "- Transformed matrix dimensions",
    "- Numeric matrix validity",
    "- Feature name consistency",
    "- Fitted preprocessing pipeline",
    "- Classification target feasibility"
])

with open(
    f"{DOC_DIR}/final_validation_report.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write("\n".join(report))

print("\nReport saved:")
print(f"{DOC_DIR}/final_validation_report.txt")

print("\n" + "=" * 65)