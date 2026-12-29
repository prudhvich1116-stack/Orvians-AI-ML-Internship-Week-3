import os
import json
import joblib
import numpy as np
import pandas as pd

from scipy import sparse

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


print("=" * 65)
print("ORVIANS TECHNOLOGIES - WEEK 3")
print("ENCODING AND SCALING")
print("=" * 65)


# --------------------------------------------------
# 1. PATH CONFIGURATION
# --------------------------------------------------

SPLIT_DIR = "Week-3/outputs/splits"
OUTPUT_DIR = "Week-3/outputs/preprocessed"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# --------------------------------------------------
# 2. DEFINE FEATURES
# --------------------------------------------------

NUMERIC_FEATURES = [
    "invoice_year",
    "invoice_month",
    "invoice_quarter",
    "invoice_weekday",
    "month_end_flag",
    "payment_terms_days",
    "days_until_due",
    "previous_invoice_count",
    "previous_average_invoice_value",
    "previous_average_delay",
    "previous_late_payment_rate",
    "total_amount",
    "log_total_amount",
    "amount_relative_to_customer_average"
]

CATEGORICAL_FEATURES = [
    "currency",
    "payment_method",
    "order_channel",
    "product_category",
    "customer_country",
    "amount_bucket"
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

TARGET_COLUMNS = [
    "paid_late",
    "delay_days"
]


# --------------------------------------------------
# 3. LOAD DATA
# --------------------------------------------------

print("\n[1] Loading datasets...")

def load_dataset(name):

    path = f"{SPLIT_DIR}/{name}.csv"

    columns = [
        "invoice_id"
    ] + FEATURES + TARGET_COLUMNS

    df = pd.read_csv(
        path,
        usecols=columns
    )

    print(name, "shape:", df.shape)

    return df


train_df = load_dataset("train")

validation_df = load_dataset("validation")

test_df = load_dataset("test")


# --------------------------------------------------
# 4. PREPARE FEATURES
# --------------------------------------------------

print("\n[2] Preparing features...")

def prepare_features(df):

    X = df[FEATURES].copy()

    for col in NUMERIC_FEATURES:

        X[col] = pd.to_numeric(
            X[col],
            errors="coerce"
        )

        X[col] = X[col].replace(
            [np.inf, -np.inf],
            np.nan
        )

    for col in CATEGORICAL_FEATURES:

        X[col] = X[col].fillna(
            "Unknown"
        ).astype(str)

    return X


X_train = prepare_features(train_df)

X_validation = prepare_features(validation_df)

X_test = prepare_features(test_df)


# --------------------------------------------------
# 5. CREATE PREPROCESSING PIPELINE
# --------------------------------------------------

print("\n[3] Creating preprocessing pipeline...")

numeric_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),

        (
            "scaler",
            StandardScaler()
        )
    ]
)


categorical_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(
                strategy="constant",
                fill_value="Unknown"
            )
        ),

        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=True
            )
        )
    ]
)


preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            numeric_pipeline,
            NUMERIC_FEATURES
        ),

        (
            "categorical",
            categorical_pipeline,
            CATEGORICAL_FEATURES
        )
    ],

    remainder="drop"
)


# --------------------------------------------------
# 6. FIT ON TRAINING DATA ONLY
# --------------------------------------------------

print("\n[4] Fitting preprocessing on training data...")

X_train_processed = preprocessor.fit_transform(
    X_train
)

print("Training transformation completed.")

print("Training matrix:", X_train_processed.shape)


# --------------------------------------------------
# 7. TRANSFORM VALIDATION AND TEST DATA
# --------------------------------------------------

print("\n[5] Transforming validation data...")

X_validation_processed = preprocessor.transform(
    X_validation
)

print("Validation matrix:", X_validation_processed.shape)


print("\n[6] Transforming test data...")

X_test_processed = preprocessor.transform(
    X_test
)

print("Test matrix:", X_test_processed.shape)


# --------------------------------------------------
# 8. SAVE TRANSFORMED DATASETS
# --------------------------------------------------

print("\n[7] Saving transformed datasets...")

sparse.save_npz(
    f"{OUTPUT_DIR}/X_train.npz",
    sparse.csr_matrix(X_train_processed)
)

sparse.save_npz(
    f"{OUTPUT_DIR}/X_validation.npz",
    sparse.csr_matrix(X_validation_processed)
)

sparse.save_npz(
    f"{OUTPUT_DIR}/X_test.npz",
    sparse.csr_matrix(X_test_processed)
)


# --------------------------------------------------
# 9. SAVE INVOICE IDS AND TARGETS
# --------------------------------------------------

print("\n[8] Saving invoice IDs and targets...")

for name, df in [
    ("train", train_df),
    ("validation", validation_df),
    ("test", test_df)
]:

    metadata = df[
        ["invoice_id"] + TARGET_COLUMNS
    ]

    metadata.to_csv(
        f"{OUTPUT_DIR}/{name}_metadata.csv",
        index=False
    )


# --------------------------------------------------
# 10. SAVE PREPROCESSING PIPELINE
# --------------------------------------------------

print("\n[9] Saving fitted preprocessing pipeline...")

joblib.dump(
    preprocessor,
    f"{OUTPUT_DIR}/preprocessing_pipeline.joblib"
)


# --------------------------------------------------
# 11. SAVE FEATURE NAMES
# --------------------------------------------------

feature_names = preprocessor.get_feature_names_out()

with open(
    f"{OUTPUT_DIR}/feature_names.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        feature_names.tolist(),
        file,
        indent=4
    )


# --------------------------------------------------
# 12. FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 65)

print("WEEK 3 ENCODING AND SCALING COMPLETED")

print("=" * 65)

print("\nTraining features:", X_train_processed.shape)

print("Validation features:", X_validation_processed.shape)

print("Testing features:", X_test_processed.shape)

print("\nEncoding method: OneHotEncoder")

print("Scaling method: StandardScaler")

print("Missing values: SimpleImputer")

print("Unknown categories: Ignored safely")

print("\nAll preprocessing transformations were fitted")
print("using training data only.")

print("\nOUTPUT FILES:")
print("1. X_train.npz")
print("2. X_validation.npz")
print("3. X_test.npz")
print("4. train_metadata.csv")
print("5. validation_metadata.csv")
print("6. test_metadata.csv")
print("7. preprocessing_pipeline.joblib")
print("8. feature_names.json")

print("\nWEEK 3 TASK D COMPLETED!")

print("=" * 65)