
from src.pipeline.prediction_pipeline import PredictionPipeline

# Initialize prediction pipeline
pipeline = PredictionPipeline()

# Test emails
test_emails = [
    {
        "Subject": "Meeting Tomorrow",
        "Body": "Hi team, our project meeting is scheduled for tomorrow at 10 AM."
    },
    {
        "Subject": "Congratulations! You Won",
        "Body": "You have won a free prize. Click this link and enter your bank details."
    },
    {
        "Subject": "Payment Confirmation",
        "Body": "Your payment of Rs 1500 was successful. Thank you for your purchase."
    }
]

# Run predictions
results = pipeline.run_prediction(test_emails)

# Display results
for email in results:
    print("\nSubject:", email["Subject"])
    print("Prediction:", email["Prediction"])
    print("-" * 40)
