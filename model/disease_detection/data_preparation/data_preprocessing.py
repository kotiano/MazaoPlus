import logging
import multiprocessing
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image
from tqdm import tqdm

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)



@dataclass
class PreprocessingConfig:
    dataset_dir: Path = field(default_factory=lambda: Path("datasets/dataset"))
    yaml_path: Path = field(default_factory=lambda: Path("data.yaml"))

    @property
    def train_images_dir(self) -> Path:
        return self.dataset_dir / "images" / "train"

    @property
    def val_images_dir(self) -> Path:
        return self.dataset_dir / "images" / "val"

    @property
    def train_labels_dir(self) -> Path:
        return self.dataset_dir / "labels" / "train"

    @property
    def val_labels_dir(self) -> Path:
        return self.dataset_dir / "labels" / "val"

    @property
    def all_dirs(self) -> list[Path]:
        return [
            self.train_images_dir,
            self.val_images_dir,
            self.train_labels_dir,
            self.val_labels_dir,
        ]




def _convert_to_yolo(row: dict, img_width: int, img_height: int) -> str:
    """Convert absolute bbox coordinates to normalised YOLO format."""
    x_center = (row["xmin"] + row["xmax"]) / 2 / img_width
    y_center = (row["ymin"] + row["ymax"]) / 2 / img_height
    bbox_w = (row["xmax"] - row["xmin"]) / img_width
    bbox_h = (row["ymax"] - row["ymin"]) / img_height
    return f"{int(row['class_id'])} {x_center:.6f} {y_center:.6f} {bbox_w:.6f} {bbox_h:.6f}"


def _write_annotations_task(task: tuple) -> None:
    """Worker function: write YOLO label file for one image."""
    image_path, rows, output_dir = task
    try:
        img = np.array(Image.open(str(image_path)))
        height, width = img.shape[:2]
    except Exception as exc:
        logger.warning("Could not open image '%s': %s", image_path, exc)
        return

    label_file = Path(output_dir) / f"{Path(image_path).stem}.txt"
    with label_file.open("w") as f:
        for row in rows:
            f.write(_convert_to_yolo(row, width, height) + "\n")


def _process_annotations(df: pd.DataFrame, output_dir: Path) -> None:
    """Parallelise YOLO annotation writing for a split."""
    output_dir.mkdir(parents=True, exist_ok=True)

    tasks = [
        (img_path, group.to_dict("records"), output_dir)
        for img_path, group in df.groupby("image_path")
    ]

    with multiprocessing.Pool() as pool:
        list(tqdm(
            pool.imap_unordered(_write_annotations_task, tasks),
            total=len(tasks),
            desc=f"Writing labels → {output_dir.name}",
        ))




def _copy_images(image_paths: pd.Series, dest_dir: Path, desc: str) -> None:
    """Copy unique images to dest_dir, logging missing files."""
    missing = 0
    for img in tqdm(image_paths.unique(), desc=desc):
        img = Path(img)
        if img.exists():
            shutil.copy(str(img), dest_dir / img.name)
        else:
            logger.warning("Image not found, skipping: '%s'", img)
            missing += 1
    if missing:
        logger.warning("%d image(s) missing in '%s'", missing, desc)




def _write_yaml(
    config: PreprocessingConfig,
    class_names: list[str],
) -> None:
    data = {
        "train": str(config.train_images_dir.resolve()),
        "val": str(config.val_images_dir.resolve()),
        "nc": len(class_names),
        "names": class_names,
    }
    with config.yaml_path.open("w") as f:
        yaml.dump(data, f, default_flow_style=False)
    logger.info("Wrote dataset YAML to '%s'", config.yaml_path)




def prepare_yolo_dataset(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    config: PreprocessingConfig | None = None,
) -> Path:
 

    config = config or PreprocessingConfig()

    logger.info("Recreating dataset directories under '%s'", config.dataset_dir)
    for directory in config.all_dirs:
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(parents=True, exist_ok=True)

    _copy_images(train_df["image_path"], config.train_images_dir, "Copying train images")
    _copy_images(val_df["image_path"], config.val_images_dir, "Copying val images")

    logger.info("Generating YOLO annotations")
    _process_annotations(train_df, config.train_labels_dir)
    _process_annotations(val_df, config.val_labels_dir)

    all_df = pd.concat([train_df, val_df])
    class_names = sorted(all_df["class"].unique().tolist())
    _write_yaml(config, class_names)

    logger.info("Dataset preparation complete")
    return config.yaml_path