
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

from model_loader import get_model



# ============================================================
# 1. Configuration
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

X_TRAIN_PATH = BASE_DIR / "X_train.csv"
X_TEST_PATH = BASE_DIR / "X_test.csv"

FEATURE_NAMES_PATH = (
    BASE_DIR / "dashboard_artifacts" / "feature_names.pkl"
)

CHAPTER_OUTPUT_DIR = BASE_DIR / "chapter_5_7_outputs"

FEATURE_RANKINGS_DIR = CHAPTER_OUTPUT_DIR / "feature_rankings"
GLOBAL_DIR = CHAPTER_OUTPUT_DIR / "global_explanations"
LOCAL_DIR = CHAPTER_OUTPUT_DIR / "local_explanations"
PREDICTION_DIR = CHAPTER_OUTPUT_DIR / "prediction_outputs"
SHAP_VALUES_DIR = CHAPTER_OUTPUT_DIR / "shap_values"

RANDOM_STATE = 42
BACKGROUND_SIZE = 100
MAX_DISPLAY = 20


MODEL_SLUGS = {
    "Logistic Regression": "logistic_regression",
    "Random Forest": "random_forest",
    "XGBoost": "xgboost"
}

OUTPUT_SCALES = {
    "Logistic Regression": "raw_log_odds",
    "Random Forest": "probability",
    "XGBoost": "probability"
}

# Cache
EXPLAINER_CACHE = {}
ARTIFACT_CACHE = {}


# ============================================================
# 2. Load datasets and feature names
# ============================================================

def load_shap_datasets():

    required_files = [
        X_TRAIN_PATH,
        X_TEST_PATH,
        FEATURE_NAMES_PATH
    ]

    for file_path in required_files:
        if not file_path.exists():
            raise FileNotFoundError(
                f"Required file not found: {file_path}"
            )

    X_train = pd.read_csv(X_TRAIN_PATH)
    X_test = pd.read_csv(X_TEST_PATH)

    feature_names = joblib.load(FEATURE_NAMES_PATH)

    if list(X_train.columns) != list(feature_names):
        raise ValueError(
            "X_train columns do not match feature_names.pkl"
        )

    if list(X_test.columns) != list(feature_names):
        raise ValueError(
            "X_test columns do not match feature_names.pkl"
        )

    if X_train.isna().any().any():
        raise ValueError("X_train contains missing values.")

    if X_test.isna().any().any():
        raise ValueError("X_test contains missing values.")

    return X_train, X_test, feature_names


# ============================================================
# 3. Prepare background dataset
# Match Chapter 5.7 sampling method
# ============================================================

def get_background_data():

    X_train, _, _ = load_shap_datasets()

    rng = np.random.default_rng(RANDOM_STATE)

    background_indices = rng.choice(
        len(X_train),
        size=min(BACKGROUND_SIZE, len(X_train)),
        replace=False
    )

    background_indices = np.sort(background_indices)

    background = X_train.iloc[
        background_indices
    ].copy()

    return background


# ============================================================
# 4. Get underlying classifier
# ============================================================

def get_classifier(model_name):

    model = get_model(model_name)

    if hasattr(model, "named_steps"):
        if "classifier" in model.named_steps:
            return model.named_steps["classifier"]

        return list(model.named_steps.values())[-1]

    return model


# ============================================================
# 5. SHAP Explainer Cache
# Match Chapter 5.7 explainer configuration
# ============================================================

def get_shap_explainer(model_name):

    if model_name not in MODEL_SLUGS:
        raise ValueError(
            f"Unknown model: {model_name}"
        )

    if model_name in EXPLAINER_CACHE:
        return EXPLAINER_CACHE[model_name]

    background = get_background_data()

    classifier = get_classifier(model_name)

    if model_name == "Logistic Regression":

        explainer = shap.LinearExplainer(
            classifier,
            background
        )

    elif model_name in ["Random Forest", "XGBoost"]:

        explainer = shap.TreeExplainer(
            classifier,
            data=background,
            model_output="probability",
            feature_perturbation="interventional"
        )

    else:
        raise ValueError(
            f"Unsupported model: {model_name}"
        )

    EXPLAINER_CACHE[model_name] = explainer

    return explainer


# ============================================================
# 6. GLOBAL EXPLANATION
# Load existing Chapter 5.7 results
# ============================================================

def load_global_feature_importance(model_name):

    if model_name not in MODEL_SLUGS:
        raise ValueError(
            f"Unknown model: {model_name}"
        )

    filename = (
        MODEL_SLUGS[model_name]
        + "_global_importance.csv"
    )

    file_path = FEATURE_RANKINGS_DIR / filename

    if not file_path.exists():
        raise FileNotFoundError(
            f"Global importance file not found: {file_path}"
        )

    df = pd.read_csv(file_path)

    required_columns = [
        "Rank",
        "Feature",
        "Mean_Absolute_SHAP"
    ]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(
                f"Missing column: {column}"
            )

    return df.sort_values(
        "Rank"
    ).reset_index(drop=True)


def get_global_plot_path(model_name, plot_type):

    if model_name not in MODEL_SLUGS:
        raise ValueError(
            f"Unknown model: {model_name}"
        )

    if plot_type not in ["bar", "beeswarm"]:
        raise ValueError(
            "plot_type must be 'bar' or 'beeswarm'"
        )

    filename = (
        MODEL_SLUGS[model_name]
        + "_shap_"
        + plot_type
        + ".png"
    )

    file_path = GLOBAL_DIR / filename

    if not file_path.exists():
        raise FileNotFoundError(
            f"SHAP plot not found: {file_path}"
        )

    return file_path


def load_combined_feature_rankings():

    file_path = (
        FEATURE_RANKINGS_DIR
        / "combined_shap_feature_rankings.csv"
    )

    if not file_path.exists():
        raise FileNotFoundError(
            f"Combined rankings not found: {file_path}"
        )

    return pd.read_csv(file_path)


def load_baseline_feature_rankings():

    file_path = (
        FEATURE_RANKINGS_DIR
        / "chapter_5_7_baseline_shap_rankings.csv"
    )

    if not file_path.exists():
        raise FileNotFoundError(
            f"Baseline rankings not found: {file_path}"
        )

    return pd.read_csv(file_path)


# ============================================================
# 7. Load saved Chapter 5.7 SHAP artifacts
# ============================================================

def load_saved_local_artifacts(model_name):

    if model_name not in MODEL_SLUGS:
        raise ValueError(
            f"Unknown model: {model_name}"
        )

    if model_name not in ARTIFACT_CACHE:

        slug = MODEL_SLUGS[model_name]

        shap_path = (
            SHAP_VALUES_DIR
            / f"{slug}_shap_values.csv"
        )

        base_path = (
            SHAP_VALUES_DIR
            / f"{slug}_base_values.csv"
        )

        prediction_path = (
            PREDICTION_DIR
            / f"{slug}_predictions.csv"
        )

        required_files = [
            shap_path,
            base_path,
            prediction_path
        ]

        for file_path in required_files:
            if not file_path.exists():
                raise FileNotFoundError(
                    f"SHAP artifact not found: {file_path}"
                )

        ARTIFACT_CACHE[model_name] = {
            "shap": pd.read_csv(shap_path),
            "base": pd.read_csv(base_path),
            "predictions": pd.read_csv(prediction_path)
        }

    return ARTIFACT_CACHE[model_name]


# ============================================================
# 8. Match selected customer with X_test
# ============================================================

def find_matching_test_sample(processed_customer):

    _, X_test, feature_names = load_shap_datasets()

    customer_array = (
        processed_customer[feature_names]
        .to_numpy(dtype=float)
        .reshape(-1)
    )

    test_array = X_test.to_numpy(dtype=float)

    matches = np.all(
        np.isclose(
            test_array,
            customer_array,
            rtol=1e-7,
            atol=1e-8
        ),
        axis=1
    )

    matching_indices = np.flatnonzero(matches)

    if len(matching_indices) == 0:
        return None

    return int(matching_indices[0])


# ============================================================
# 9. Build SHAP Explanation from saved test results
# ============================================================

def load_saved_individual_shap(
    model_name,
    sample_index,
    processed_customer
):

    artifacts = load_saved_local_artifacts(
        model_name
    )

    shap_df = artifacts["shap"]
    base_df = artifacts["base"]

    shap_row = shap_df.loc[
        shap_df["Sample_Index"] == sample_index
    ]

    base_row = base_df.loc[
        base_df["Sample_Index"] == sample_index
    ]

    if shap_row.empty or base_row.empty:
        raise ValueError(
            f"Sample index {sample_index} "
            "not found in saved SHAP files."
        )

    _, _, feature_names = load_shap_datasets()

    shap_values = shap_row.iloc[0][
        feature_names
    ].to_numpy(dtype=float)

    base_value = float(
        base_row.iloc[0]["Base_Value"]
    )

    feature_values = (
        processed_customer[feature_names]
        .iloc[0]
        .to_numpy(dtype=float)
    )

    explanation = shap.Explanation(
        values=shap_values,
        base_values=base_value,
        data=feature_values,
        feature_names=feature_names
    )

    return explanation


# ============================================================
# 10. LOCAL EXPLANATION
# Dynamic SHAP calculation for new customers
# ============================================================

def calculate_dynamic_individual_shap(
    processed_customer,
    model_name
):

    _, _, feature_names = load_shap_datasets()

    processed_customer = processed_customer.reindex(
        columns=feature_names
    )

    if processed_customer.isna().any().any():
        raise ValueError(
            "Processed customer contains missing values."
        )

    explainer = get_shap_explainer(
        model_name
    )

    explanation = explainer(
        processed_customer
    )

    # Normalize binary output if an extra output
    # dimension is returned.
    values = np.asarray(explanation.values)
    base_values = np.asarray(explanation.base_values)

    if values.ndim == 3:
        values = values[:, :, 1]

    if base_values.ndim == 2:
        base_values = base_values[:, 1]

    explanation = shap.Explanation(
        values=values[0],
        base_values=float(np.asarray(base_values).reshape(-1)[0]),
        data=processed_customer.iloc[0].to_numpy(dtype=float),
        feature_names=feature_names
    )

    return explanation


# ============================================================
# 11. Main Local Explanation Function
# Existing test customer: reuse saved SHAP
# New customer: calculate dynamically
# ============================================================

def get_individual_shap_result(
    raw_customer,
    model_name
):

    from preprocessing import preprocess_customer_input

    processed_customer = preprocess_customer_input(
        raw_customer
    )

    _, _, feature_names = load_shap_datasets()

    processed_customer = processed_customer.reindex(
        columns=feature_names
    )

    sample_index = find_matching_test_sample(
        processed_customer
    )

    if sample_index is not None:

        explanation = load_saved_individual_shap(
            model_name,
            sample_index,
            processed_customer
        )

        return {
            "shap_values": explanation,
            "source": "Saved Chapter 5.7 test results",
            "sample_index": sample_index,
            "output_scale": OUTPUT_SCALES[model_name]
        }

    explanation = calculate_dynamic_individual_shap(
        processed_customer,
        model_name
    )

    return {
        "shap_values": explanation,
        "source": "Dynamically calculated",
        "sample_index": None,
        "output_scale": OUTPUT_SCALES[model_name]
    }


# ============================================================
# 12. Backward-compatible Local Explanation Function
# ============================================================

def calculate_individual_shap(
    raw_customer,
    model_name
):

    result = get_individual_shap_result(
        raw_customer,
        model_name
    )

    return result["shap_values"]


# ============================================================
# 13. Local Feature Contributions
# ============================================================

def get_local_feature_contributions(
    explanation,
    top_n=10
):

    contributions = pd.DataFrame({
        "Feature": explanation.feature_names,
        "Feature_Value": explanation.data,
        "SHAP_Value": explanation.values
    })

    contributions["Absolute_SHAP_Value"] = (
        contributions["SHAP_Value"].abs()
    )

    contributions = contributions.sort_values(
        "Absolute_SHAP_Value",
        ascending=False
    )

    return contributions.head(
        top_n
    ).reset_index(drop=True)


# ============================================================
# 14. SHAP Configuration
# ============================================================

def get_shap_configuration():

    return {
        "background_size": BACKGROUND_SIZE,
        "random_state": RANDOM_STATE,
        "max_display": MAX_DISPLAY,
        "global_source": "Chapter 5.7 saved results",
        "logistic_regression_explainer": "LinearExplainer",
        "tree_model_explainer": "TreeExplainer",
        "logistic_regression_output": "raw_log_odds",
        "tree_model_output": "probability"
    }
