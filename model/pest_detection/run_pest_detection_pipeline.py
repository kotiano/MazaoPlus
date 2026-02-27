import logging
from pathlib import Path

from model.pest_detection.data_preparation.data_ingestion import (
    IngestionConfig,
    load_data,
)
from model.pest_detection.data_preparation.data_preprocessing import (
    PreprocessingConfig,
    preprocess,
)
from model.pest_detection.model_training.model_building import (
    TrainingConfig,
    train_classifier,
)
from model.pest_detection.model_training.model_evaluation import (
    EvaluationConfig,
    evaluate_classifier,
)

logger = logging.getLogger(__name__)


def run_pest_detection_pipeline(
    raw_data_dir: str | Path = "data/raw",
    processed_dir: str | Path = "model/pest_detection/data/processed",
    saved_models_dir: str | Path = "model/saved_models",
    evaluation_dir: str | Path = "model/pest_detection/data/evaluation",
    device: str = "0",
) -> None:
 
    processed_dir = Path(processed_dir)
    saved_models_dir = Path(saved_models_dir)
    evaluation_dir = Path(evaluation_dir)

    logger.info("=== Pest Detection Pipeline ===")


    logger.info("--- Stage 1: Ingestion ---")
    ingest_config = IngestionConfig(data_dir=raw_data_dir)
    dataframes = load_data(config=ingest_config)


    logger.info("--- Stage 2: Preprocessing ---")
    prep_config = PreprocessingConfig(
        target_size=(224, 224),
        batch_size=32,
        output_dir=processed_dir,
    )
    data = preprocess(
        train_df=dataframes["train"],
        test_df=dataframes["test"],
        config=prep_config,
    )


    logger.info("--- Stage 3: Training ---")
    train_config = TrainingConfig(
        model_path=saved_models_dir / "pest_classifier.keras",
        num_classes=8,
        device=device,
    )
    train_classifier(data=data, config=train_config)


    logger.info("--- Stage 4: Evaluation ---")
    eval_config = EvaluationConfig(
        model_path=saved_models_dir / "pest_classifier.keras",
        processed_dir=processed_dir,
        output_dir=evaluation_dir,
    )
    results = evaluate_classifier(
        test_images=data.test.images,
        test_labels=data.test.labels,
        config=eval_config,
    )

    logger.info(
        "Pest pipeline complete — loss: %.4f  |  accuracy: %.4f",
        results.test_loss,
        results.test_accuracy,
    )