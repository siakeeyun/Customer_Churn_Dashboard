
from pathlib import Path
import joblib

# ============================================================
# Model directory
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "fyp_models"
print("BASE_DIR:", BASE_DIR)
print("MODEL_DIR:", MODEL_DIR)
print("MODEL FILES:", list(MODEL_DIR.glob("*")))

MODEL_PATHS = {
    "Logistic Regression": MODEL_DIR / "best_lr.pkl",
    "Random Forest": MODEL_DIR / "best_rf.pkl",
    "XGBoost": MODEL_DIR / "best_xgb.pkl"
}


# ============================================================
# Load optimized models
# ============================================================

def load_models():

    models = {}

    for model_name, model_path in MODEL_PATHS.items():

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model file not found: {model_path}"
            )

        models[model_name] = joblib.load(model_path)

    return models


# ============================================================
# Load models once
# ============================================================

MODELS = load_models()


def get_model(model_name):

    if model_name not in MODELS:
        raise ValueError(
            f"Unknown model: {model_name}"
        )

    return MODELS[model_name]
