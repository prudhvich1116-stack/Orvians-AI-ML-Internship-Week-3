\# ORVIANS TECHNOLOGIES

\## Week 3 – Feature Engineering



\### Project

Invoice Payment Delay \& Cash-Flow Intelligence Platform



\### Objective

Transform cleaned invoice records into machine-learning-ready features for invoice payment prediction and cash-flow analysis.



\### Dataset

\- Source: Week 1 processed invoice dataset.

\- Training records: 2,500,000.

\- Invoice period: January 2019 – December 2023.

\- Unique invoice records: 2,500,000.



\### Feature Engineering

Implemented:

\- Invoice year, month, quarter and weekday.

\- Month-end indicator.

\- Payment term length.

\- Days until due.

\- Previous customer invoice count.

\- Historical average invoice value.

\- Historical average payment delay.

\- Historical late-payment rate.

\- Logarithmic invoice amount.

\- Relative invoice amount.

\- Invoice amount categories.



Customer historical features use chronological, previous-record calculations.



\### Target Definitions



\*\*paid\_late:\*\* Indicates whether a completed payment occurred after its due date.



\*\*delay\_days:\*\* Difference between actual payment date and due date.



Negative values indicate early payments, zero indicates payment on the due date, and positive values indicate late payments.



Unpaid and cancelled invoices do not have valid completed-payment targets.



\### Dataset Splitting



Chronological splitting:



| Dataset | Records | Percentage |

|---|---:|---:|

| Training | 1,749,189 | 69.97% |

| Validation | 375,588 | 15.02% |

| Testing | 375,223 | 15.01% |



\### Encoding and Scaling



\- One-hot encoding for categorical variables.

\- StandardScaler for numeric variables.

\- SimpleImputer for missing values.

\- Unknown categories handled safely.

\- Preprocessing fitted on training data only.



\### Validation



Structural validation completed successfully.



\- Zero duplicate invoice IDs.

\- Zero cross-split duplicate IDs.

\- Chronological ordering verified.

\- Feature matrix dimensions verified.

\- Preprocessing pipeline loaded successfully.

\- Zero structural errors.



\### Data Limitation



The current dataset contains no positive late-payment examples among completed paid invoices.



Therefore, supervised late-payment classification is not currently feasible with these labels.



\### Output Files



\- week3\_feature\_engineered.csv

\- feature\_catalogue.csv

\- leakage\_check.txt

\- final\_validation\_report.txt

\- train.csv

\- validation.csv

\- test.csv

\- X\_train.npz

\- X\_validation.npz

\- X\_test.npz

\- preprocessing\_pipeline.joblib

\- feature\_names.json



\### Technologies



Python, Pandas, NumPy, Scikit-learn, SciPy and Joblib.



\### Execution



Run the following scripts from the project root:



```bash

python Week-3/scripts/feature\_engineering.py

python Week-3/scripts/split\_dataset.py

python Week-3/scripts/preprocessing.py

python Week-3/scripts/validate\_week3.py

