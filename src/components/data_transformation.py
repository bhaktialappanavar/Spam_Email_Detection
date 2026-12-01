
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

from src.utils.logger import get_logger
from src.config.config import Config
from src.utils.state import TrainingState


logger = get_logger(__name__)


class DataTransformation:

    def __init__(self):
        self.config = Config()

    def transform_data(self, state: TrainingState) -> TrainingState:

        logger.info("Data transformation started")

        try:
            # Step 1: Copy ingested dataset
            data = state.training_data.copy()

            # Step 2: Validate columns
            required_columns = {"Message", "Category"}

            if not required_columns.issubset(data.columns):
                raise ValueError(
                    f"Missing required columns: {required_columns}"
                )

            # Step 3: Clean messages and labels
            data["Message"] = (
                data["Message"]
                .fillna("")
                .astype(str)
                .str.replace(r"\s+", " ", regex=True)
                .str.strip()
            )

            data["Category"] = (
                data["Category"]
                .fillna("")
                .astype(str)
                .str.lower()
                .str.strip()
            )

            # Step 4: Remove invalid records
            data = data[
                data["Message"].ne("")
                & data["Category"].isin(["spam", "ham"])
            ].copy()

            # Step 5: Remove duplicate messages
            data = data.drop_duplicates(
                subset=["Message"]
            ).reset_index(drop=True)

            # Step 6: Validate both categories
            if set(data["Category"].unique()) != {"spam", "ham"}:
                raise ValueError(
                    "Both spam and ham emails are required."
                )

            # Step 7: Encode labels
            data["Category"] = data["Category"].map({
                "spam": 0,
                "ham": 1
            }).astype(int)

            logger.info(f"Cleaned dataset shape: {data.shape}")

            # Step 8: Separate features and labels
            X = data["Message"]
            y = data["Category"].to_numpy(dtype=int)

            # Step 9: Stratified train/test split
            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=0.30,
                random_state=42,
                stratify=y
            )

            # Step 10: TF-IDF vectorization
            tfidf_vectorizer = TfidfVectorizer(
                lowercase=True,
                stop_words=None,
                max_features=10000,
                ngram_range=(1, 2),
                min_df=2,
                sublinear_tf=True
            )

            X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)
            X_test_tfidf = tfidf_vectorizer.transform(X_test)

            # Step 11: Store results
            state.transformed_data = data
            state.X_train = X_train
            state.X_test = X_test
            state.y_train = y_train
            state.y_test = y_test

            state.X_train_tfidf = X_train_tfidf
            state.X_test_tfidf = X_test_tfidf

            state.tfidf_vectorizer = tfidf_vectorizer

            logger.info(
                f"Training samples: {len(X_train)}"
            )
            logger.info(
                f"Testing samples: {len(X_test)}"
            )
            logger.info(
                f"TF-IDF features: {X_train_tfidf.shape[1]}"
            )

            logger.info("Data transformation completed successfully")

            return state

        except Exception:
            logger.exception("Data transformation failed")
            raise
