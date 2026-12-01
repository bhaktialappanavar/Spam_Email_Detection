
import time
import joblib
from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from sklearn.model_selection import GridSearchCV, StratifiedKFold

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    f1_score,
    classification_report,
    confusion_matrix
)

from src.utils.logger import get_logger
from src.utils.state import TrainingState


logger = get_logger(__name__)

# Preserve the original model
NEW_MODEL_PATH = Path("models/email_spam_model_v2.pkl")


class ModelTraining:

    def train_models(
        self,
        state: TrainingState,
        cv_folds: int = 5
    ) -> TrainingState:

        logger.info("Model training started")

        try:
            X_train = state.X_train
            X_test = state.X_test
            y_train = state.y_train
            y_test = state.y_test

            if any(
                value is None
                for value in [X_train, X_test, y_train, y_test]
            ):
                raise ValueError("Training and testing data are missing.")

            if cv_folds < 2:
                raise ValueError("Cross-validation needs at least 2 folds.")

            cv = StratifiedKFold(
                n_splits=cv_folds,
                shuffle=True,
                random_state=42
            )

            models = {
                "LogisticRegression": {
                    "pipeline": Pipeline([
                        ("tfidf", TfidfVectorizer(
                            lowercase=True,
                            stop_words=None,
                            max_features=10000,
                            ngram_range=(1, 2),
                            min_df=2,
                            sublinear_tf=True
                        )),
                        ("classifier", LogisticRegression(
                            solver="liblinear",
                            max_iter=1000,
                            random_state=42
                        ))
                    ]),
                    "params": {
                        "classifier__C": [0.1, 1, 10]
                    }
                },

                "LinearSVM": {
                    "pipeline": Pipeline([
                        ("tfidf", TfidfVectorizer(
                            lowercase=True,
                            stop_words=None,
                            max_features=10000,
                            ngram_range=(1, 2),
                            min_df=2,
                            sublinear_tf=True
                        )),
                        ("classifier", LinearSVC(
                            random_state=42
                        ))
                    ]),
                    "params": {
                        "classifier__C": [0.1, 1, 10]
                    }
                }
            }

            trained_models = {}
            model_metrics = {}
            cv_results = {}

            for model_name, model_info in models.items():

                logger.info(f"Training {model_name}")

                start_time = time.time()

                search = GridSearchCV(
                    estimator=model_info["pipeline"],
                    param_grid=model_info["params"],
                    cv=cv,
                    scoring="f1_macro",
                    n_jobs=-1,
                    refit=True
                )

                search.fit(X_train, y_train)

                best_model = search.best_estimator_
                y_pred = best_model.predict(X_test)

                # Label 0 = Spam, Label 1 = Ham
                spam_scores = precision_recall_fscore_support(
                    y_test,
                    y_pred,
                    labels=[0],
                    zero_division=0
                )

                ham_scores = precision_recall_fscore_support(
                    y_test,
                    y_pred,
                    labels=[1],
                    zero_division=0
                )

                metrics = {
                    "accuracy": accuracy_score(y_test, y_pred),
                    "spam_precision": spam_scores[0][0],
                    "spam_recall": spam_scores[1][0],
                    "spam_f1": spam_scores[2][0],
                    "ham_precision": ham_scores[0][0],
                    "ham_recall": ham_scores[1][0],
                    "ham_f1": ham_scores[2][0],
                    "macro_f1": f1_score(
                        y_test, y_pred, average="macro"
                    ),
                    "best_params": search.best_params_,
                    "best_cv_score": search.best_score_
                }

                trained_models[model_name] = best_model
                model_metrics[model_name] = metrics

                cv_results[model_name] = {
                    "best_params": search.best_params_,
                    "best_score": search.best_score_
                }

                logger.info(
                    f"{model_name} completed in "
                    f"{time.time() - start_time:.2f} seconds"
                )

                for metric_name, value in metrics.items():
                    logger.info(f"{metric_name}: {value}")

                logger.info(
                    "Classification Report:\n%s",
                    classification_report(
                        y_test,
                        y_pred,
                        labels=[0, 1],
                        target_names=["Spam", "Ham"],
                        zero_division=0
                    )
                )

                logger.info(
                    "Confusion Matrix:\n%s",
                    confusion_matrix(y_test, y_pred, labels=[0, 1])
                )

            # Select the model with the best cross-validation Macro F1
            best_model_name = max(
                cv_results,
                key=lambda name: cv_results[name]["best_score"]
            )

            best_model = trained_models[best_model_name]
            best_params = cv_results[best_model_name]["best_params"]

            # Update training state
            state.trained_models = trained_models
            state.model_metrics = model_metrics
            state.cv_results = cv_results
            state.best_model_name = best_model_name
            state.best_model = best_model
            state.best_params = best_params

            # Save to a new file, preserving the original model
            NEW_MODEL_PATH.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            joblib.dump(best_model, NEW_MODEL_PATH)

            logger.info(f"New model saved: {NEW_MODEL_PATH}")
            logger.info(f"Selected model: {best_model_name}")
            logger.info(f"Best parameters: {best_params}")
            logger.info(
                "Best CV Macro F1: %.4f",
                cv_results[best_model_name]["best_score"]
            )

            logger.info("Model training completed successfully")

            return state

        except Exception:
            logger.exception("Model training failed")
            raise
