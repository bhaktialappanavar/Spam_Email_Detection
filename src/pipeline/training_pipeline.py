
from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_training import ModelTraining
from src.utils.state import TrainingState
from src.utils.logger import get_logger

logger = get_logger(__name__)


class TrainingPipeline:
    """Complete training pipeline for email spam classification."""

    def __init__(self):
        self.state = TrainingState()

    def run_pipeline(self, cv_folds: int = 5):

        try:
            logger.info("Initiating training pipeline")

            # Step 1: Data ingestion
            ingestion = DataIngestion()
            self.state = ingestion.load_data(self.state)

            logger.info(
                f"Data loaded successfully: "
                f"{self.state.training_data.shape}"
            )

            # Step 2: Data transformation
            transformation = DataTransformation()
            self.state = transformation.transform_data(self.state)

            logger.info(
                f"Training set: {len(self.state.X_train)} samples"
            )
            logger.info(
                f"Testing set: {len(self.state.X_test)} samples"
            )
            logger.info(
                f"TF-IDF features: "
                f"{self.state.X_train_tfidf.shape[1]}"
            )

            # Step 3: Model training
            trainer = ModelTraining()
            self.state = trainer.train_models(
                self.state,
                cv_folds=cv_folds
            )

            # Step 4: Final summary
            best_name = self.state.best_model_name
            metrics = self.state.model_metrics[best_name]

            logger.info("=" * 60)
            logger.info("TRAINING PIPELINE COMPLETED")
            logger.info("=" * 60)

            logger.info(f"Best model: {best_name}")
            logger.info(f"Accuracy: {metrics['accuracy']:.4f}")
            logger.info(f"Macro F1: {metrics['macro_f1']:.4f}")
            logger.info(f"Spam F1: {metrics['spam_f1']:.4f}")
            logger.info(f"Ham F1: {metrics['ham_f1']:.4f}")

            return self.state

        except Exception:
            logger.exception("Training pipeline failed")
            raise


if __name__ == "__main__":
    pipeline = TrainingPipeline()
    pipeline.run_pipeline(cv_folds=5)
