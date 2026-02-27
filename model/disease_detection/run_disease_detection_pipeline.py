import logging
from pathlib import Path

from model.disease_detection.data_preparation.data_ingestion import (
    IngestionConfig,
    load_data,
)
from model.disease_detection.data_preparation.data_preprocessing import (
    PreprocessingConfig,
    prepare_yolo_dataset,
)
from model.disease_detection.model_training.model_training import (
    TrainingConfig,
    train,
)
from model.disease_detection.model_training.model_evaluation import (
    EvaluationConfig,
    evaluate,
)

logger = logging.getLogger(__name__)


def run_disease_detection_pipeline(
    raw_data_dir: str | Path = "data/raw",
    dataset_dir: str | Path = "model/disease_detection/data/datasets/dataset",
    yaml_path: str | Path = "model/disease_detection/data/data.yaml",
    saved_models_dir: str | Path = "model/saved_models",
    evaluation_dir: str | Path = "model/disease_detection/data/evaluation",
    device: str = "0",
) -> None:

    raw_data_dir = Path(raw_data_dir)
    dataset_dir = Path(dataset_dir)
    yaml_path = Path(yaml_path)
    saved_models_dir = Path(saved_models_dir)
    evaluation_dir = Path(evaluation_dir)

    logger.info("=== Disease Detection Pipeline ===")


    logger.info("--- Stage 1: Ingestion ---")
    ingest_config = IngestionConfig(
        images_zip=raw_data_dir / "images.zip",
        train_csv=raw_data_dir / "Train.csv",
        images_extract_dir=raw_data_dir / "images",
    )
    train_df, val_df = load_data(config=ingest_config)


    logger.info("--- Stage 2: Dataset Preparation ---")
    prep_config = PreprocessingConfig(
        dataset_dir=dataset_dir,
        yaml_path=yaml_path,
    )
    resolved_yaml = prepare_yolo_dataset(train_df, val_df, config=prep_config)


    logger.info("--- Stage 3: Training ---")
    train_config = TrainingConfig(
        yaml_path=resolved_yaml,
        output_dir="model/disease_detection/runs/train",
        save_path=saved_models_dir / "Disease_Detection.pt",
        device=device,
    )
    model_path = train(config=train_config)


    logger.info("--- Stage 4: Evaluation ---")
    eval_config = EvaluationConfig(
        model_path=model_path,
        yaml_path=resolved_yaml,
        image_dir=dataset_dir / "images" / "val",
        label_dir=dataset_dir / "labels" / "val",
        output_dir=evaluation_dir,
    )
    results = evaluate(config=eval_config)

    logger.info(
        "Disease pipeline complete — mAP@0.5: %.4f  |  Precision: %.4f  |  Recall: %.4f",
        results.map50,
        results.precision,
        results.recall,
    )