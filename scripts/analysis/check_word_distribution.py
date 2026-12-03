
from collections import defaultdict

from src.utils.state import TrainingState
from src.components.data_ingestion import DataIngestion

state = TrainingState()
state = DataIngestion().load_data(state)

df = state.training_data

words_to_check = [
    "please",
    "your",
    "your feedback",
    "send",
    "call me",
    "meeting",
    "tomorrow",
    "hi",
    "project",
    "free",
    "click"
]

print("\nWORD DISTRIBUTION IN DATASET")
print("=" * 65)

for word in words_to_check:
    counts = defaultdict(int)

    for _, row in df.iterrows():
        category = str(row["Category"]).lower()
        message = str(row["Message"]).lower()

        if word in message:
            counts[category] += 1

    print(
        f"\n{word:20} | "
        f"Spam: {counts['spam']:4} | "
        f"Ham: {counts['ham']:4}"
    )
