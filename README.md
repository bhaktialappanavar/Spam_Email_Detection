# Spam Email Classifier

A machine learning project that classifies email messages as **Spam** or **Ham (Legitimate)** using Python and Scikit-learn.

The project provides a Streamlit web application for classifying individual emails and processing multiple emails from an MBOX file.

## Features

- **Single Email Classification:** Enter an email subject and body to predict whether it is Spam or Ham.
- **Confidence Score:** View the model's prediction confidence.
- **Batch Email Processing:** Upload an MBOX file to classify multiple emails.
- **CSV Export:** Download batch classification results as a CSV file.
- **Modular Architecture:** Separate components for data ingestion, transformation, model training, and prediction.

## Tech Stack

- **Language:** Python
- **Frontend:** Streamlit
- **Machine Learning:** Scikit-learn
- **Data Processing:** Pandas
- **Email Processing:** Python mailbox
- **Version Control:** Git and GitHub

## Project Structure

```text
Spam_Email_Detection/
│
├── app.py
├── requirements.txt
├── README.md
│
└── src/
    ├── components/
    │   ├── data_ingestion.py
    │   ├── data_transformation.py
    │   └── model_training.py
    │
    ├── config/
    │   └── config.py
    │
    ├── pipeline/
    │   ├── prediction_pipeline.py
    │   └── training_pipeline.py
    │
    └── utils/
        ├── email_utils.py
        ├── logger.py
        └── state.py
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/bhaktialappanavar/Spam_Email_Detection
cd Spam_Email_Detection
```

### 2. Create a virtual environment

**Windows:**

```cmd
python -m venv venv
venv\Scripts\activate
```

### 3. Install dependencies

```cmd
pip install -r requirements.txt
```

### 4. Add the trained model

The trained model file is not included in this repository.

Place the required model file at:

```text
models/email_spam_model_v2.pkl
```

The model must be compatible with the prediction pipeline.

## Run the Application

Start the Streamlit application:

```cmd
python -m streamlit run app.py
```

Open the local URL displayed in your terminal.

## How to Use

### Single Email Classification

1. Open the Single Email tab.
2. Enter the email subject and body.
3. Submit the email for classification.
4. View the Spam/Ham prediction and confidence score.

### Batch MBOX Processing

1. Open the Batch MBOX Processing tab.
2. Upload an MBOX email archive.
3. Process the emails.
4. View the classification results.
5. Download the results as a CSV file.

## Model Information

The project uses a Scikit-learn machine learning pipeline for email classification.

The current model uses TF-IDF text features with Logistic Regression.

Model evaluation has been performed using a separate Enron email holdout dataset. Evaluation results are dataset-specific and should not be interpreted as a guarantee of performance on all real-world emails.

## Future Improvements

- Improve model generalization on newer email datasets.
- Add automated tests for the prediction pipeline.
- Improve batch-processing reports.
- Explore additional machine learning approaches.

## Author

Developed as a machine learning project for email spam detection.