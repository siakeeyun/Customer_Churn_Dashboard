
from pathlib import Path
import joblib
import pandas as pd

# ============================================================
# Artifact paths
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR.parent / "dashboard_artifacts"

PREPROCESSOR_PATH = ARTIFACT_DIR / "preprocessor.pkl"
FEATURE_NAMES_PATH = ARTIFACT_DIR / "feature_names.pkl"
INPUT_COLUMNS_PATH = ARTIFACT_DIR / "input_columns.pkl"


# ============================================================
# Load preprocessing artifacts
# ============================================================

def load_preprocessing_artifacts():

    required_files = [
        PREPROCESSOR_PATH,
        FEATURE_NAMES_PATH,
        INPUT_COLUMNS_PATH
    ]

    for file_path in required_files:
        if not file_path.exists():
            raise FileNotFoundError(
                f"Artifact not found: {file_path}"
            )

    preprocessor = joblib.load(PREPROCESSOR_PATH)
    feature_names = joblib.load(FEATURE_NAMES_PATH)
    input_columns = joblib.load(INPUT_COLUMNS_PATH)

    return preprocessor, feature_names, input_columns


# ============================================================
# Transform raw customer input
# ============================================================

def preprocess_customer_input(raw_input):

    preprocessor, feature_names, input_columns = (
        load_preprocessing_artifacts()
    )

    input_df = pd.DataFrame([raw_input])
    input_df = input_df.reindex(columns=input_columns)

    input_df["SeniorCitizen"] = (
        input_df["SeniorCitizen"].astype(str)
    )

    processed_data = preprocessor.transform(input_df)

    processed_df = pd.DataFrame(
        processed_data,
        columns=feature_names
    )

    return processed_df
