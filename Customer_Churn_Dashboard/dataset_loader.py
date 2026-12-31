

import pandas as pd

DATASET_PATH = (
    r"C:\Users\user\Customer_Churn_Dashboard"
    r"\dashboard_artifacts\cleaned_dataset.csv"
)


def load_customer_dataset():

    df = pd.read_csv(DATASET_PATH)

    return df


def get_customer_by_id(customer_id):

    df = load_customer_dataset()

    customer = df[
        df["customerID"] == customer_id
    ]

    if customer.empty:
        return None

    return customer.iloc[0]
