import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image
from ultralytics import YOLO

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)



@dataclass
class EvaluationConfig:
    model_path: Path = field(default_factory=lambda: Path("models/Disease_Detection.pt"))
    label_dir: Path = field(default_factory=lambda: Path("datasets/dataset/labels/val"))
    image_dir: Path = field(default_factory=lambda: Path("datasets/dataset/images/val"))
    output_dir: Path = field(default_factory=lambda: Path("data/evaluation"))
    yaml_path: Path = field(default_factory=lambda: Path("data.yaml"))
    preview_count: int = 5
    conf_threshold: float = 0.25


class EvaluationResults(NamedTuple):
    map50: float
    map50_95: float
    precision: float
    recall: float




def _load_yolo_annotations(label_path: Path) -> list[tuple]:
    """Parse a YOLO label file into a list of (class_id, x_c, y_c, w, h) tuples."""
    boxes = []
    with label_path.open("r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 5:
                class_id, x_c, y_c, bw, bh = map(float, parts)
                boxes.append((int(class_id), x_c, y_c, bw, bh))
    return boxes




def _plot_predictions(
    model: YOLO,
    image_dir: Path,
    output_dir: Path,
    count: int,
    conf: float,
    class_names: list[str],
) -> None:
    """Run inference on a sample of images and save annotated plots."""
    image_paths = list(image_dir.glob("*.jpg"))[:count]
    if not image_paths:
        logger.warning("No .jpg images found in '%s' for preview.", image_dir)
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    for img_path in image_paths:
        results = model.predict(str(img_path), conf=conf, verbose=False)
        result = results[0]

        image = np.array(Image.open(img_path))
        h, w = image.shape[:2]

        fig, ax = plt.subplots(figsize=(12, 8))
        ax.imshow(image)

        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            cls_id = int(box.cls[0])
            conf_score = float(box.conf[0])
            label = f"{class_names[cls_id]} {conf_score:.2f}"

            rect = patches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1,
                linewidth=2, edgecolor="red", facecolor="none",
            )
            ax.add_patch(rect)
            ax.text(x1, y1 - 5, label, color="red", fontsize=8, fontweight="bold")

        ax.axis("off")
        ax.set_title(img_path.name)
        save_path = output_dir / f"pred_{img_path.stem}.png"
        fig.savefig(save_path, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved prediction plot to '%s'", save_path)




def evaluate(config: EvaluationConfig | None = None) -> EvaluationResults:
    """
    Evaluate a trained disease detection model.

    Runs YOLO validation, logs mAP/precision/recall metrics,
    and saves prediction previews to disk.
    """
    config = config or EvaluationConfig()
    config.output_dir.mkdir(parents=True, exist_ok=True)

    if not config.model_path.exists():
        raise FileNotFoundError(f"Model not found at '{config.model_path}'")

    logger.info("Loading model from '%s'", config.model_path)
    model = YOLO(str(config.model_path))

    logger.info("Running validation on dataset '%s'", config.yaml_path)
    metrics = model.val(data=str(config.yaml_path), verbose=False)

    results = EvaluationResults(
        map50=float(metrics.box.map50),
        map50_95=float(metrics.box.map),
        precision=float(metrics.box.mp),
        recall=float(metrics.box.mr),
    )

    logger.info(
        "Validation results — mAP@0.5: %.4f  |  mAP@0.5:0.95: %.4f  |  "
        "Precision: %.4f  |  Recall: %.4f",
        results.map50, results.map50_95, results.precision, results.recall,
    )

    class_names = model.names if isinstance(model.names, list) else list(model.names.values())
    _plot_predictions(
        model=model,
        image_dir=config.image_dir,
        output_dir=config.output_dir / "previews",
        count=config.preview_count,
        conf=config.conf_threshold,
        class_names=class_names,
    )

    return results