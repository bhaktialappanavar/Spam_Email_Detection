
import pandas as pd

# Load datasets
enron = pd.read_csv("data/evaluation/enron_clean.csv")
spamassassin = pd.read_csv("data/dataset/dataset.csv")

# Prepare Enron dataset
enron_data = pd.DataFrame({
    "Category": enron["Spam/Ham"].str.lower().str.strip(),
    "Message": enron["Combined"].fillna("").astype(str)
})

# Prepare SpamAssassin dataset
spamassassin_data = pd.DataFrame({
    "Category": spamassassin["Category"].str.lower().str.strip(),
    "Message": spamassassin["Message"].fillna("").astype(str)
})

# Combine datasets
combined = pd.concat(
    [enron_data, spamassassin_data],
    ignore_index=True
)

# Clean messages
combined["Message"] = (
    combined["Message"]
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

# Keep valid labels and non-empty messages
combined = combined[
    combined["Category"].isin(["spam", "ham"])
    & (combined["Message"] != "")
]

# Remove exact duplicate messages
combined = combined.drop_duplicates(
    subset=["Message"],
    keep="first"
).reset_index(drop=True)

# Save combined dataset
output_path = "data/dataset/combined_dataset.csv"
combined.to_csv(output_path, index=False)

print("COMBINED DATASET CREATED")
print("=" * 45)
print("Total emails:", len(combined))

print("\nLabel distribution:")
print(combined["Category"].value_counts())

print("\nPercentage distribution:")
print(
    (combined["Category"].value_counts(normalize=True) * 100)
    .round(2)
)

print("\nSaved to:", output_path)
