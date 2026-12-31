
from pathlib import Path
import pandas as pd

# ============================================================
# Dataset path
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = (
    BASE_DIR / "dashboard_artifacts" / "cleaned_dataset.csv"
)


# ============================================================
# Load customer dataset
# ============================================================

def load_customer_dataset():

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {DATASET_PATH}"
        )

    df = pd.read_csv(DATASET_PATH)

    return df


# ============================================================
# Get customer by ID
# ============================================================

def get_customer_by_id(customer_id):

    df = load_customer_dataset()

    customer = df[
        df["customerID"] == customer_id
    ]

    if customer.empty:
        return None

    return customer.iloc[0]
