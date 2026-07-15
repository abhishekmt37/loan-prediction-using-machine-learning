import joblib
import numpy as np


model=joblib.load(
    "models/loan_model.pkl"
)

def predict_loan(input_data):
    result=model.predict(
        np.array(input_data).reshape(1,-1)
    )

    if result[0]==1:
        return "Loan Approved ✅"
    else:
        return "Loan Rejected ❌"