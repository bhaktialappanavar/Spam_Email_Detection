
import joblib

model = joblib.load("models/spam_model.pkl")

vectorizer = model.named_steps["tfidf"]
classifier = model.named_steps["classifier"]

emails = [
    "Hi, are we still meeting tomorrow at 10 AM?",
    "Please review the project report and send your feedback.",
    "Can you call me when you are available?"
]

feature_names = vectorizer.get_feature_names_out()
weights = classifier.coef_[0]

for email in emails:
    X = vectorizer.transform([email])

    contributions = X.multiply(weights).toarray()[0]

    spam_features = sorted(
        enumerate(contributions),
        key=lambda item: item[1]
    )[:5]

    ham_features = sorted(
        enumerate(contributions),
        key=lambda item: item[1],
        reverse=True
    )[:5]

    print("\n" + "=" * 60)
    print("EMAIL:", email)
    print("PREDICTION:", "Spam" if classifier.predict(X)[0] == 0 else "Ham")
    print("DECISION SCORE:", classifier.decision_function(X)[0])

    print("\nTOP FEATURES PUSHING TOWARDS SPAM:")
    for index, score in spam_features:
        if score != 0:
            print(feature_names[index], round(score, 4))

    print("\nTOP FEATURES PUSHING TOWARDS HAM:")
    for index, score in ham_features:
        if score != 0:
            print(feature_names[index], round(score, 4))
