
from pathlib import Path
import pandas as pd
import email
from email import policy
from sklearn.model_selection import train_test_split

# Dataset paths
ENRON_PATH = Path("data/evaluation/enron_clean.csv")
HAM_PATH = Path("data/raw/easy_ham_2")
SPAM_PATH = Path("data/raw/spam_2")

OUTPUT_DIR = Path("data/dataset")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def read_spamassassin(folder, label):
    records = []

    for file_path in folder.iterdir():
        if not file_path.is_file() or file_path.name == "cmds":
            continue

        try:
            with file_path.open("rb") as file:
                msg = email.message_from_binary_file(
                    file, policy=policy.default
                )

            subject = msg.get("subject", "")
            body = msg.get_body(preferencelist=("plain",))

            if body:
                body_text = body.get_content()
            else:
                body_text = ""

            text = f"{subject} {body_text}".strip()

            if text:
                records.append({
                    "Category": label,
                    "Message": text
                })

        except Exception as error:
            print(f"Skipped {file_path.name}: {error}")

    return pd.DataFrame(records)


# 1. Load cleaned Enron dataset
enron = pd.read_csv(ENRON_PATH)

enron = enron[["Spam/Ham", "Combined"]].copy()
enron.columns = ["Category", "Message"]

enron["Category"] = (
    enron["Category"].astype(str).str.strip().str.lower()
)

enron["Category"] = enron["Category"].replace({
    "ham": "ham",
    "spam": "spam"
})

enron = enron[
    enron["Category"].isin(["ham", "spam"])
]

enron["Message"] = enron["Message"].fillna("").astype(str).str.strip()
enron = enron[enron["Message"] != ""]

# 2. Split Enron before combining
enron_train, enron_test = train_test_split(
    enron,
    test_size=0.20,
    random_state=42,
    stratify=enron["Category"]
)

# 3. Read SpamAssassin emails
ham = read_spamassassin(HAM_PATH, "ham")
spam = read_spamassassin(SPAM_PATH, "spam")

spamassassin = pd.concat(
    [ham, spam],
    ignore_index=True
)

# 4. Combine training data only
training_data = pd.concat(
    [enron_train, spamassassin],
    ignore_index=True
)

# 5. Clean and remove exact duplicates
for dataset in [training_data, enron_test]:
    dataset["Message"] = (
        dataset["Message"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

training_data = training_data.drop_duplicates(
    subset=["Message"]
).reset_index(drop=True)

enron_test = enron_test.drop_duplicates(
    subset=["Message"]
).reset_index(drop=True)

# 6. Save new datasets
training_data.to_csv(
    OUTPUT_DIR / "combined_dataset.csv",
    index=False
)

enron_test.to_csv(
    OUTPUT_DIR / "enron_test.csv",
    index=False
)

# 7. Print summary
print("\nDATASET PREPARATION COMPLETE")
print("-" * 40)

print("\nTraining dataset:")
print("Shape:", training_data.shape)
print(training_data["Category"].value_counts())

print("\nIndependent Enron test dataset:")
print("Shape:", enron_test.shape)
print(enron_test["Category"].value_counts())

print("\nSpamAssassin records:")
print("Ham:", len(ham))
print("Spam:", len(spam))

print("\nSaved files:")
print(OUTPUT_DIR / "combined_dataset.csv")
print(OUTPUT_DIR / "enron_test.csv")
