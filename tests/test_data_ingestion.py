
import pandas as pd
import pytest

from src.components.data_ingestion import DataIngestion
from src.utils.state import TrainingState


def create_csv(tmp_path, data):
    dataset_path = tmp_path / "test_dataset.csv"
    pd.DataFrame(data).to_csv(dataset_path, index=False)
    return dataset_path


def test_load_valid_dataset(tmp_path):
    dataset_path = create_csv(
        tmp_path,
        {
            "Category": ["spam", "ham"],
            "Message": ["Win a free prize", "Meeting tomorrow"],
        },
    )

    ingestion = DataIngestion()
    ingestion.config.training_data_path = str(dataset_path)

    state = ingestion.load_data(TrainingState())

    assert not state.training_data.empty
    assert len(state.training_data) == 2
    assert set(state.training_data["Category"]) == {"spam", "ham"}


def test_only_required_columns_are_kept(tmp_path):
    dataset_path = create_csv(
        tmp_path,
        {
            "Category": ["spam", "ham"],
            "Message": ["Free prize", "Project meeting"],
            "Extra": ["A", "B"],
        },
    )

    ingestion = DataIngestion()
    ingestion.config.training_data_path = str(dataset_path)

    state = ingestion.load_data(TrainingState())

    assert list(state.training_data.columns) == ["Category", "Message"]


def test_invalid_rows_and_duplicates_are_removed(tmp_path):
    dataset_path = create_csv(
        tmp_path,
        {
            "Category": ["spam", "ham", "unknown", "spam"],
            "Message": [
                "Free prize",
                "Project meeting",
                "Invalid category",
                "Free prize",
            ],
        },
    )

    ingestion = DataIngestion()
    ingestion.config.training_data_path = str(dataset_path)

    state = ingestion.load_data(TrainingState())

    assert len(state.training_data) == 2
    assert state.training_data["Message"].is_unique


def test_missing_dataset_raises_error(tmp_path):
    ingestion = DataIngestion()
    ingestion.config.training_data_path = str(
        tmp_path / "missing.csv"
    )

    with pytest.raises(FileNotFoundError):
        ingestion.load_data(TrainingState())


def test_missing_required_columns_raises_error(tmp_path):
    dataset_path = create_csv(
        tmp_path,
        {
            "Category": ["spam", "ham"],
            "Email": ["Free prize", "Meeting tomorrow"],
        },
    )

    ingestion = DataIngestion()
    ingestion.config.training_data_path = str(dataset_path)

    with pytest.raises(ValueError, match="Category and Message"):
        ingestion.load_data(TrainingState())


def test_dataset_must_contain_both_categories(tmp_path):
    dataset_path = create_csv(
        tmp_path,
        {
            "Category": ["spam", "spam"],
            "Message": ["Free prize", "Win money"],
        },
    )

    ingestion = DataIngestion()
    ingestion.config.training_data_path = str(dataset_path)

    with pytest.raises(ValueError, match="both Spam and Ham"):
        ingestion.load_data(TrainingState())
