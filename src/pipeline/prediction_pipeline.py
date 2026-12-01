
import mailbox
import time
import joblib
import pandas as pd
import re

from typing import Dict, List, Optional

from src.utils.state import PredictionState
from src.utils.logger import get_logger
from src.config.config import Config
from src.utils.email_utils import (
    extract_body,
    all_recipients,
    clean_text
)

logger = get_logger(__name__)


class PredictionPipeline:

    def __init__(self, load_models: bool = True):
        self.config = Config()
        self.mailbox = None
        self.model = None

        if load_models:
            self._load_models()

    def _load_models(self) -> None:
        """Load the complete trained TF-IDF and classifier pipeline."""

        logger.info("Loading model...")

        self.model = joblib.load(self.config.model_path)

        logger.info("Model loaded successfully")

    @staticmethod
    def _prepare_email_text(
        email_body: str,
        subject: str = ""
    ) -> str:
        """
        Prepare email text using the same basic format
        used during model training: subject + body.
        """

        subject = subject if isinstance(subject, str) else ""
        email_body = email_body if isinstance(email_body, str) else ""

        combined_text = f"{subject} {email_body}"

        # Normalize whitespace without changing email vocabulary.
        combined_text = re.sub(r"[\r\n\t]+", " ", combined_text)
        combined_text = re.sub(r"\s+", " ", combined_text)

        return combined_text.strip()

    def predict_single_email(
        self,
        email_body: str,
        subject: str = ""
    ) -> Dict:
        """Predict whether an individual email is Spam or Ham."""

        if self.model is None:
            self._load_models()

        email_text = self._prepare_email_text(
            email_body=email_body,
            subject=subject
        )

        if not email_text:
            raise ValueError("Email content cannot be empty.")

        prediction = self.model.predict([email_text])

        prediction_label = (
            "Spam" if prediction[0] == 0 else "Ham"
        )

        confidence = None

        # LinearSVC does not provide predict_proba().
        if hasattr(self.model, "predict_proba"):
            try:
                probabilities = self.model.predict_proba(
                    [email_text]
                )

                predicted_class_index = list(
                    self.model.classes_
                ).index(prediction[0])

                confidence = (
                    float(probabilities[0][predicted_class_index])
                    * 100
                )

            except (AttributeError, ValueError):
                confidence = None

        return {
            "prediction": prediction_label,
            "confidence": confidence,
            "raw_prediction": int(prediction[0])
        }

    def load_mailbox(self, mailbox_path: str) -> None:
        """Load an MBOX file."""

        logger.info(f"Loading mailbox from {mailbox_path}")

        self.mailbox = mailbox.mbox(mailbox_path)

        logger.info(f"Loaded mailbox from {mailbox_path}")

    def process_mailbox(
        self,
        mailbox_path: Optional[str] = None
    ) -> List[Dict]:
        """Extract email information from an MBOX file."""

        if mailbox_path:
            self.load_mailbox(mailbox_path)

        if self.mailbox is None:
            raise ValueError(
                "No mailbox loaded. Call load_mailbox() first."
            )

        logger.info("Processing mailbox")

        data = []

        for message in self.mailbox:

            labels = (
                message.get("X-Gmail-Labels") or ""
            ).lower()

            category = (
                "Spam" if "spam" in labels else
                "Promotions" if "category_promotions" in labels else
                "Social" if "category_social" in labels else
                "Updates" if "category_updates" in labels else
                "Inbox"
            )

            time_str = message.get("Date", "")

            recipients = clean_text(
                all_recipients(message)
            )

            subject = clean_text(
                message.get("Subject", "")
            )

            body = clean_text(
                extract_body(message)
            )

            direction = (
                "Sent"
                if "Sent" in (
                    message.get("X-Gmail-Labels") or ""
                )
                else "Received"
            )

            data.append({
                "Time": time_str,
                "Recipients": recipients,
                "Subject": subject,
                "Body": body,
                "Category": category,
                "Direction": direction
            })

        logger.info(
            f"Processed {len(data)} emails from mailbox"
        )

        self.mailbox.close()
        self.mailbox = None

        return data

    def run_prediction(
        self,
        mail_data: List[Dict]
    ) -> List[Dict]:
        """Predict Spam or Ham for a list of emails."""

        if self.model is None:
            self._load_models()

        start_time = time.time()

        logger.info("Running predictions")

        for mail in mail_data:

            subject = mail.get("Subject", "")
            body = mail.get("Body", "")

            email_text = self._prepare_email_text(
                email_body=body,
                subject=subject
            )

            if not email_text:
                mail["Prediction"] = "Unknown"
                continue

            prediction = self.model.predict([email_text])

            prediction_label = (
                "Spam" if prediction[0] == 0 else "Ham"
            )

            mail["Prediction"] = prediction_label

        end_time = time.time()

        logger.info(
            f"Prediction completed in "
            f"{end_time - start_time:.2f} seconds"
        )

        return mail_data

    def predict_mbox_file(
        self,
        mailbox_path: str,
        output_path: Optional[str] = None
    ) -> pd.DataFrame:
        """Process an MBOX file and return prediction results."""

        mail_data = self.process_mailbox(mailbox_path)

        mail_data = self.run_prediction(mail_data)

        df = pd.DataFrame(mail_data)

        if output_path:
            df.to_csv(output_path, index=False)

            logger.info(
                f"Predictions saved to {output_path}"
            )

        return df


def run_legacy_pipeline(
    state: PredictionState
) -> None:
    """Maintain compatibility with the existing prediction pipeline."""

    pipeline = PredictionPipeline(load_models=False)

    pipeline.load_mailbox(state.mailbox_path)

    mail_data = pipeline.process_mailbox()

    state.mail_data = mail_data

    state.mail_data = pipeline.run_prediction(
        state.mail_data
    )

    df = pd.DataFrame(state.mail_data)

    df.to_csv("data/predictions.csv", index=False)
