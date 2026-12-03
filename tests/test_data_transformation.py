
import pandas as pd
import pytest

from src.components.data_transformation import DataTransformation
from src.utils.state import TrainingState


@pytest.fixture
def sample_state():
    data = {
        "Category": ["spam", "ham"] * 10,
        "Message": [
            f"Free prize offer number {i}" if i % 2 == 0
            else f"Project meeting update number {i}"
            for i in range(20)
        ],
    }

    state = TrainingState()
    state.training_data = pd.DataFrame(data)

    return state


def test_transform_valid_dataset(sample_state):
    transformer = DataTransformation()
    state = transformer.transform_data(sample_state)

    assert not state.transformed_data.empty
    assert len(state.X_train) + len(state.X_test) == 20
    assert len(state.y_train) == len(state.X_train)
    assert len(state.y_test) == len(state.X_test)


def test_labels_are_encoded_correctly(sample_state):
    transformer = DataTransformation()
    state = transformer.transform_data(sample_state)

    assert set(state.transformed_data["Category"].unique()) == {0, 1}

    assert state.transformed_data.loc[
        state.transformed_data["Message"].str.startswith("Free"),
        "Category"
    ].eq(0).all()


def test_train_test_split_sizes(sample_state):
    transformer = DataTransformation()
    state = transformer.transform_data(sample_state)

    assert len(state.X_train) == 14
    assert len(state.X_test) == 6


def test_stratified_split_preserves_both_classes(sample_state):
    transformer = DataTransformation()
    state = transformer.transform_data(sample_state)

    assert set(state.y_train) == {0, 1}
    assert set(state.y_test) == {0, 1}


def test_tfidf_matrices_are_valid(sample_state):
    transformer = DataTransformation()
    state = transformer.transform_data(sample_state)

    assert state.X_train_tfidf.shape[0] == len(state.X_train)
    assert state.X_test_tfidf.shape[0] == len(state.X_test)
    assert state.X_train_tfidf.shape[1] > 0
    assert state.X_test_tfidf.shape[1] == state.X_train_tfidf.shape[1]


def test_invalid_rows_and_duplicates_are_removed():
    state = TrainingState()

    state.training_data = pd.DataFrame({
        "Category": [
            "spam", "ham", "unknown", "spam",
            "ham", "spam", "ham", "spam", "ham"
        ],
        "Message": [
            "free prize offer today",
            "project meeting today",
            "invalid category message",
            "free prize offer today",
            "team project meeting tomorrow",
            "free money prize today",
            "team project discussion tomorrow",
            "win free prize today",
            "project team meeting tomorrow"
        ]
    })

    transformer = DataTransformation()
    result = transformer.transform_data(state)

    assert len(result.transformed_data) == 7
    assert result.transformed_data["Message"].is_unique
    assert set(result.transformed_data["Category"]) == {0, 1}


def test_missing_required_columns_raise_error():
    state = TrainingState()

    state.training_data = pd.DataFrame({
        "Category": ["spam", "ham"],
        "Email": ["Free prize", "Project meeting"]
    })

    transformer = DataTransformation()

    with pytest.raises(ValueError, match="Missing required columns"):
        transformer.transform_data(state)


def test_both_categories_are_required():
    state = TrainingState()

    state.training_data = pd.DataFrame({
        "Category": ["spam"] * 4,
        "Message": [
            "Free prize offer one",
            "Free prize offer two",
            "Free prize offer three",
            "Free prize offer four"
        ]
    })

    transformer = DataTransformation()

    with pytest.raises(ValueError, match="Both spam and ham"):
        transformer.transform_data(state)
