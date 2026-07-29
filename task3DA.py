
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    classification_report
)

# 1. LOAD DATA
file_path = r"C:\Users\prati\OneDrive\Desktop\jpMorgan\Task 3 and 4_Loan_Data.csv"


df = pd.read_csv(r"C:\Users\prati\OneDrive\Desktop\jpMorgan\Task 3 and 4_Loan_Data.csv")


print("Dataset Loaded Successfully!\n")

print(df.head())
# 2. DATA INFORMATION
print("\nDataset Shape:")
print(df.shape)


print("\nColumns:")
print(df.columns)


print("\nMissing Values:")
print(df.isnull().sum())
# Remove missing values
df = df.dropna()

# 3. FEATURE AND TARGET SELECTION
X = df.drop(
    [
        "default",
        "customer_id"
    ],
    axis=1
)
y = df["default"]

# 4. TRAIN TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
# 5. FEATURE SCALING
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(
    X_train
)

X_test_scaled = scaler.transform(
    X_test
)

# 6. TRAIN LOGISTIC REGRESSION MODEL
model = LogisticRegression(
    max_iter=1000
)


model.fit(
    X_train_scaled,
    y_train
)
print("\nModel Training Completed!")

# 7. MODEL EVALUATION
prediction = model.predict(
    X_test_scaled
)


probability = model.predict_proba(
    X_test_scaled
)[:,1]


print("\nAccuracy:")
print(
    accuracy_score(
        y_test,
        prediction
    )
)

print("\nROC-AUC Score:")
print(
    roc_auc_score(
        y_test,
        probability
    )
)
print("\nClassification Report:")
print(
    classification_report(
        y_test,
        prediction
    )
)

# 8. EXPECTED LOSS FUNCTION
def calculate_expected_loss(customer_details):

    """
    Expected Loss Formula:

    EL = PD × LGD × EAD

    PD  = Probability of Default
    LGD = Loss Given Default
    EAD = Loan Amount Outstanding
    """
    # Convert customer details into dataframe

    customer_df = pd.DataFrame(
        [customer_details]
    )

    customer_scaled = scaler.transform(
        customer_df
    )

    PD = model.predict_proba(
        customer_scaled
    )[0][1]

    recovery_rate = 0.10

    LGD = 1 - recovery_rate

    EAD = customer_details[
        "loan_amt_outstanding"
    ]
    expected_loss = (
        PD *
        LGD *
        EAD
    )


    return {
         "Probability of Default": float(round(PD,4)),
         "Expected Loss": float(round(expected_loss,2))
    }

# 9. TEST THE MODEL
sample_customer = {

    "credit_lines_outstanding": 3,

    "loan_amt_outstanding": 15000,

    "total_debt_outstanding": 25000,

    "income": 60000,

    "years_employed": 5,

    "fico_score": 700

}

result = calculate_expected_loss(
    sample_customer
)

print("\nCustomer Risk Prediction:")
print(result)