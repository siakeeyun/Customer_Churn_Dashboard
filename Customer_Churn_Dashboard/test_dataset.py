
import pandas as pd

# Load original IBM Telco Customer Churn Dataset
dataset_path = r"D:\Download\archive\WA_Fn-UseC_-Telco-Customer-Churn.csv"

df = pd.read_csv(dataset_path)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

print("\nFirst 5 customers:")
print(df.head())

print("\nAvailable columns:")
print(df.columns.tolist())
