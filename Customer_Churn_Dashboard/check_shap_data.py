import pandas as pd
import joblib

X_train = pd.read_csv(r"C:\Users\user\X_train.csv")
X_val = pd.read_csv(r"C:\Users\user\X_val.csv")

feature_names = joblib.load(
    r"C:\Users\user\dashboard_artifacts\feature_names.pkl"
)

print("X_train shape:", X_train.shape)
print("X_val shape:", X_val.shape)

print("\nFeature names count:", len(feature_names))
print("CSV columns count:", len(X_train.columns))

print("\nDuplicate columns:")
print(X_train.columns[X_train.columns.duplicated()].tolist())

print("\nUnnamed columns:")
print([
    col for col in X_train.columns
    if str(col).startswith("Unnamed")
])

print("\nColumns match feature_names:")
print(list(X_train.columns) == list(feature_names))

print("\nX_train missing values:", X_train.isna().sum().sum())
print("X_val missing values:", X_val.isna().sum().sum())