
import joblib
import pandas as pd

MODEL_PATH = "models/email_spam_model_v2.pkl"

model = joblib.load(MODEL_PATH)

emails = [
    # Personal emails
    "Hi, are we still meeting for lunch tomorrow? Let me know.",
    "Happy birthday! Hope you have a wonderful day.",
    "I reached home safely. Thank you for today.",

    # Office emails
    "Please find the project report attached for your review.",
    "The team meeting has been rescheduled to 10 AM tomorrow.",
    "Could you share the updated development status by evening?",

    # Transactional emails
    "Your payment of Rs 1500 was successful. Transaction ID 83921.",
    "Your order has been shipped and will arrive within three days.",

    # Promotional emails
    "Limited time offer! Get 50 percent discount on selected products.",
    "Subscribe today and enjoy exclusive deals and special rewards.",

    # Phishing emails
    "Your bank account will be blocked. Verify your password immediately using this link.",
    "Congratulations! You won a free prize. Click here and provide your bank details.",
    "Your account has suspicious activity. Confirm your login credentials immediately."
]

predictions = model.predict(emails)

labels = {0: "SPAM", 1: "HAM"}

print("\nREAL-WORLD STYLE EMAIL TEST")
print("=" * 60)

for index, (email, prediction) in enumerate(zip(emails, predictions), 1):
    print(f"\nEmail {index}")
    print("Message:", email)
    print("Prediction:", labels[prediction])
    print("-" * 60)
