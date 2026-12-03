
import pandas as pd

INPUT_FILE = "data/evaluation/enron_spam_data.csv"
OUTPUT_FILE = "data/evaluation/enron_clean.csv"

df = pd.read_csv(INPUT_FILE)

# Normalize labels
df["Spam/Ham"] = df["Spam/Ham"].str.strip().str.lower()

# Clean subject and message
df["Subject"] = df["Subject"].fillna("").astype(str).str.strip()
df["Message"] = df["Message"].fillna("").astype(str).str.strip()

# Combine subject and body
df["Combined"] = (
    df["Subject"] + " " + df["Message"]
).str.strip()

# Remove completely empty emails
df = df[df["Combined"] != ""].copy()

# Keep only valid labels
df = df[df["Spam/Ham"].isin(["spam", "ham"])].copy()

# Remove exact duplicate email content
df = df.drop_duplicates(
    subset=["Combined"],
    keep="first"
)

# Keep only required columns
df = df[["Subject", "Message", "Combined", "Spam/Ham"]]

# Save cleaned dataset
df.to_csv(OUTPUT_FILE, index=False)

print("Cleaning completed successfully!")
print("Saved to:", OUTPUT_FILE)
print("Total emails:", len(df))

print("\nLabel distribution:")
print(df["Spam/Ham"].value_counts())

print("\nFirst 5 rows:")
print(df.head())
