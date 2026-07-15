import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

data = pd.read_csv("dataset/loan_data.csv")
# Remove ID
data.drop("Loan_ID",axis=1,inplace=True)
# Fill missing values
data.fillna(method="ffill",inplace=True)
# Encode categorical columns
categorical_columns=[
    "Gender",
    "Married",
    "Dependents",
    "Education",
    "Self_Employed",
    "Property_Area",
    "Loan_Status"
]

encoders={}
for col in categorical_columns:

    le=LabelEncoder()

    data[col]=le.fit_transform(data[col])

    encoders[col]=le

X=data.drop(
    "Loan_Status",
    axis=1
)

y=data["Loan_Status"]

X_train,X_test,y_train,y_test=train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model=RandomForestClassifier(
    n_estimators=150,
    random_state=42
)

model.fit(
    X_train,
    y_train
)

joblib.dump(
    model,
    "models/loan_model.pkl"
)

joblib.dump(
    encoders,
    "models/encoders.pkl"
)

print("Model trained successfully")