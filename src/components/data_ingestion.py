
from pathlib import Path

import pandas as pd

from src.utils.logger import get_logger
from src.config.config import Config
from src.utils.state import TrainingState


logger = get_logger(__name__)


class DataIngestion:

    def __init__(self):
        self.config = Config()

    def load_data(self, state: TrainingState) -> TrainingState:

        logger.info("Data ingestion started")

        try:
            dataset_path = Path(self.config.training_data_path)

            # Check whether the CSV exists
            if not dataset_path.is_file():
                raise FileNotFoundError(
                    f"Training dataset not found: {dataset_path}"
                )

            # Load combined CSV dataset
            df = pd.read_csv(dataset_path)

            # Validate required columns
            required_columns = {"Category", "Message"}

            if not required_columns.issubset(df.columns):
                raise ValueError(
                    "Dataset must contain Category and Message columns."
                )

            # Keep only required columns
            df = df[["Category", "Message"]].copy()

            # Clean labels and messages
            df["Category"] = (
                df["Category"]
                .fillna("")
                .astype(str)
                .str.lower()
                .str.strip()
            )

            df["Message"] = (
                df["Message"]
                .fillna("")
                .astype(str)
                .str.replace(r"\s+", " ", regex=True)
                .str.strip()
            )

            # Remove invalid rows
            df = df[
                df["Category"].isin(["spam", "ham"])
                & (df["Message"] != "")
            ]

            # Remove duplicate messages
            df = df.drop_duplicates(
                subset=["Message"]
            ).reset_index(drop=True)

            # Validate dataset
            if df.empty:
                raise ValueError("No valid emails found in the dataset.")

            if df["Category"].nunique() != 2:
                raise ValueError(
                    "Dataset must contain both Spam and Ham emails."
                )

            # Store data in training state
            state.training_data = df

            logger.info("Data ingestion completed successfully")
            logger.info(f"Total emails loaded: {len(df)}")
            logger.info(
                f"Ham emails: {(df['Category'] == 'ham').sum()}"
            )
            logger.info(
                f"Spam emails: {(df['Category'] == 'spam').sum()}"
            )

            return state

        except Exception as error:
            logger.exception(f"Data ingestion failed: {error}")
            raise
