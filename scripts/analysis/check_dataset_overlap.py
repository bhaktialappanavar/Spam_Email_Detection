
import pandas as pd
from pathlib import Path

# Load Enron dataset
enron = pd.read_csv("data/evaluation/enron_clean.csv")

# Load original SpamAssassin dataset
spamassassin = pd.read_csv("data/dataset/dataset.csv")

# Normalize email text
enron_messages = set(
    enron["Combined"]
    .fillna("")
    .astype(str)
    .str.lower()
    .str.strip()
)

spamassassin_messages = set(
    spamassassin["Message"]
    .fillna("")
    .astype(str)
    .str.lower()
    .str.strip()
)

# Find overlapping messages
overlap = enron_messages.intersection(spamassassin_messages)

print("ENRON AND SPAMASSASSIN OVERLAP")
print("=" * 45)
print("Unique Enron messages:", len(enron_messages))
print("Unique SpamAssassin messages:", len(spamassassin_messages))
print("Overlapping messages:", len(overlap))
