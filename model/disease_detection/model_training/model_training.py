import logging
from dataclasses import dataclass, field
from pathlib import Path

from ultralytics import YOLO

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)




@dataclass
class TrainingConfig:
    yaml_path: Path = field(default_factory=lambda: Path("data.yaml"))
    base_model: str = "yolov8n.pt"
    output_dir: Path = field(default_factory=lambda: Path("runs/train"))
    run_name: str = "disease_detection_run"
    epochs: int = 30
    imgsz: int = 1024
    batch: int = 16
    device: str = "0"           
    patience: int = 5
    save_path: Path = field(default_factory=lambda: Path("models/Disease_Detection.pt"))




def train(config: TrainingConfig | None = None) -> Path:
    """
    Train a YOLOv8 model for disease detection.

    Returns the path to the saved best-weights model.
    """
    config = config or TrainingConfig()

    logger.info("Loading base model: '%s'", config.base_model)
    model = YOLO(config.base_model)

    logger.info(
        "Starting training — epochs: %d, imgsz: %d, batch: %d",
        config.epochs, config.imgsz, config.batch,
    )
    model.train(
        data=str(config.yaml_path),
        epochs=config.epochs,
        imgsz=config.imgsz,
        batch=config.batch,
        device=config.device,
        patience=config.patience,
        project=str(config.output_dir),
        name=config.run_name,
        exist_ok=True,
    )

    best_weights = config.output_dir / config.run_name / "weights" / "best.pt"
    if not best_weights.exists():
        raise FileNotFoundError(f"Expected best weights at '{best_weights}' but not found.")

    config.save_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(config.save_path))
    logger.info("Saved model to '%s'", config.save_path)

    return config.save_path