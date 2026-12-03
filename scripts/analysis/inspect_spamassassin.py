
import pandas as pd

df = pd.read_csv("data/dataset/dataset.csv")

print("COLUMNS:")
print(df.columns.tolist())

print("\nDATASET SIZE:")
print(df.shape)

print("\nLABEL DISTRIBUTION:")
print(df["Category"].value_counts(dropna=False))

print("\nSAMPLE DATA:")
print(df[["Category", "Message"]].head(5))
