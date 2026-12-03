
import pandas as pd

file_path = "data/evaluation/enron_spam_data.csv"

df = pd.read_csv(file_path)

# Normalize labels and email content
df["Spam/Ham"] = df["Spam/Ham"].str.strip().str.lower()

df["Subject"] = df["Subject"].fillna("").astype(str).str.strip()
df["Message"] = df["Message"].fillna("").astype(str).str.strip()

# Combine subject and body
df["Combined"] = (
    df["Subject"] + " " + df["Message"]
).str.strip()

# Remove emails without any content
df = df[df["Combined"] != ""].copy()

# Check duplicate messages
duplicates = df[df.duplicated("Combined", keep=False)]

print("Total usable emails:", len(df))
print("Duplicate rows:", len(duplicates))

# Check whether duplicate messages have different labels
label_counts = duplicates.groupby("Combined")["Spam/Ham"].nunique()

conflicting_messages = label_counts[label_counts > 1]

print("Duplicate message groups:", len(label_counts))
print("Conflicting label groups:", len(conflicting_messages))

print("\nExamples of conflicting duplicates:")

if len(conflicting_messages) > 0:
    examples = (
        duplicates[
            duplicates["Combined"].isin(conflicting_messages.index)
        ][["Subject", "Message", "Spam/Ham"]]
        .head(6)
    )

    print(examples.to_string(index=False))
else:
    print("No conflicting duplicate labels found.")
