
from pathlib import Path
import joblib

# ============================================================
# Model directory
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

print("CURRENT FILE:", Path(__file__).resolve())
print("CURRENT DIRECTORY:", BASE_DIR)
print("PARENT DIRECTORY:", BASE_DIR.parent)
print("ROOT FILES:", [f.name for f in BASE_DIR.iterdir()])
print("PARENT FILES:", [f.name for f in BASE_DIR.parent.iterdir()])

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

    print("BASE_DIR:", BASE_DIR)
    print("MODEL_DIR:", MODEL_DIR)
    print("MODEL_DIR EXISTS:", MODEL_DIR.exists())

    if MODEL_DIR.exists():
        print("MODEL FILES:", [f.name for f in MODEL_DIR.iterdir()])

    for model_name, model_path in MODEL_PATHS.items():

        if not model_path.exists():
            raise FileNotFoundError(
                f"Missing model: {model_path.name}. "
                f"Available files: "
                f"{[f.name for f in MODEL_DIR.iterdir()] if MODEL_DIR.exists() else 'Folder not found'}"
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
