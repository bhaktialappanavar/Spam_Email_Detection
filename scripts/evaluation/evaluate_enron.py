
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

DATA_PATH = "data/dataset/enron_test_clean.csv"
MODEL_PATH = "models/email_spam_model_v2.pkl"

# Load independent test dataset and new model
df = pd.read_csv(DATA_PATH)
model = joblib.load(MODEL_PATH)

# Prepare email text
emails = df["Message"].fillna("").astype(str).tolist()

# Convert labels: Spam = 0, Ham = 1
actual = (
    df["Category"]
    .str.lower()
    .map({"spam": 0, "ham": 1})
)

# Remove records with invalid labels
valid = actual.notna()
emails = [email for email, keep in zip(emails, valid) if keep]
actual = actual[valid].astype(int)

# Predict
predicted = model.predict(emails)

# Evaluation
print("\nNEW MODEL - INDEPENDENT ENRON EVALUATION")
print("=" * 55)

print("Total emails:", len(actual))

print("\nActual labels:")
print(actual.value_counts().rename(index={0: "Spam", 1: "Ham"}))

print("\nPredicted labels:")
print(
    pd.Series(predicted)
    .value_counts()
    .rename(index={0: "Spam", 1: "Ham"})
)

print("\nAccuracy:", round(accuracy_score(actual, predicted) * 100, 2), "%")

print("\nConfusion Matrix:")
print(confusion_matrix(actual, predicted, labels=[0, 1]))

print("\nClassification Report:")
print(
    classification_report(
        actual,
        predicted,
        labels=[0, 1],
        target_names=["Spam", "Ham"],
        zero_division=0
    )
)
