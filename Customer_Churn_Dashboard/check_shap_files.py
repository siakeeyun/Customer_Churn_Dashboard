import pandas as pd
from pathlib import Path

BASE_DIR = Path(r"C:\Users\user\chapter_5_7_outputs")

folders = [
    "feature_rankings",
    "global_explanations",
    "local_explanations",
    "prediction_outputs",
    "shap_values"
]

for folder in folders:
    folder_path = BASE_DIR / folder

    print(f"\n{'=' * 60}")
    print(f"FOLDER: {folder}")
    print("=" * 60)

    for file_path in sorted(folder_path.glob("*.csv")):
        df = pd.read_csv(file_path)

        print(f"\nFile: {file_path.name}")
        print("Shape:", df.shape)
        print("Columns:", df.columns.tolist())
        print(df.head(3))

        from pathlib import Path

folder = Path(
    r"C:\Users\user\chapter_5_7_outputs\global_explanations"
)

print("\n===== GLOBAL EXPLANATION FILES =====")

for file in sorted(folder.iterdir()):
    if file.is_file():
        print(file.name)

