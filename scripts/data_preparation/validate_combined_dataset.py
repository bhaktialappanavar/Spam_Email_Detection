
import pandas as pd

df = pd.read_csv("data/dataset/combined_dataset.csv")

print("DATASET VALIDATION")
print("=" * 45)

print("Shape:", df.shape)

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate messages:", df["Message"].duplicated().sum())

print("\nUnique labels:")
print(df["Category"].unique())

print("\nMessage length statistics:")
print(df["Message"].str.len().describe())

print("\nSample Spam email:")
print(df[df["Category"] == "spam"]["Message"].iloc[0][:300])

print("\nSample Ham email:")
print(df[df["Category"] == "ham"]["Message"].iloc[0][:300])
