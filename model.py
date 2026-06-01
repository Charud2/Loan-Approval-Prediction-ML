import pandas as pd
import numpy as np
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load data
df = pd.read_csv("data/loan.csv")

# clean column names
df.columns = df.columns.str.strip()

# Handle missing values
cat_cols = ["Gender", "Married", "Dependents", "Self_Employed"]

for col in cat_cols:
    df[col].fillna(df[col].mode()[0])

df["LoanAmount"].fillna(df["LoanAmount"].median())
df["Loan_Amount_Term"].fillna(df["Loan_Amount_Term"].median())
df["Credit_History"].fillna(df["Credit_History"].mode()[0])

# Encoding
df["Gender"] = df["Gender"].astype(str).str.strip().map({"Male": 1, "Female": 0})
df["Married"] = df["Married"].astype(str).str.strip().map({"Yes": 1, "No": 0})
df["Education"] = df["Education"].astype(str).str.strip().map({"Graduate": 1, "Not Graduate": 0})
df["Self_Employed"] = df["Self_Employed"].astype(str).str.strip().map({"Yes": 1, "No": 0})
df["Property_Area"] = df["Property_Area"].astype(str).str.strip().map({"Urban": 2, "Semiurban": 1, "Rural": 0})

# Special Case
df["Dependents"] = df["Dependents"].replace("3+", 3)
df["Dependents"] = pd.to_numeric(df["Dependents"], errors="coerce")

if "Loan_ID" in df.columns:
    df.drop("Loan_ID", axis=1, inplace=True)

# Target
df["Loan_Status"] = df["Loan_Status"].astype(str).str.strip().map({"Y": 1, "N": 0})

# Final Check
print(df.dtypes)

# Split features and target
X = df.drop("Loan_Status", axis=1)
y = df["Loan_Status"]

# Train test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

os.makedirs("models", exist_ok=True)
pickle.dump(model, open("models/model.pkl", "wb"))

print("Model trained successfully")