from src.pipeline.prediction_pipeline import PredictionPipeline

pipeline = PredictionPipeline()

print("Model:", type(pipeline.model).__name__)
print("Model classes:", pipeline.model.classes_)

emails = [
    "Congratulations! You won a free prize. Claim your cash reward now.",
    "Hi John, please find the project report attached. Let us discuss it in tomorrow's meeting.",
    "Please review the assignment and send me your feedback."
]

for email in emails:
    result = pipeline.predict_single_email(email)
    print(email)
    print(result)
    print("-" * 40)