import logging
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)



@dataclass
class IngestionConfig:
    data_dir: Path = field(default_factory=lambda: Path("data/raw"))
    images_zip: Path = field(default_factory=lambda: Path("data/raw/images.zip"))
    train_csv: Path = field(default_factory=lambda: Path("data/raw/Train.csv"))
    images_extract_dir: Path = field(default_factory=lambda: Path("data/raw/images"))
    dataset_dir: Path = field(default_factory=lambda: Path("datasets/dataset"))
    target_classes: tuple[str, ...] = (
        "Corn_Common_Rust",
        "Corn_Gray_Leaf_Spot",
        "Corn_Healthy",
        "Corn_Northern_Leaf_Blight",
    )
    val_split: float = 0.25
    random_state: int = 42



def extract_images(config: IngestionConfig) -> None:
    """Unpack the images zip archive """
    if config.images_extract_dir.exists():
        logger.info("Images already extracted at '%s', skipping.", config.images_extract_dir)
        return
    logger.info("Extracting '%s' → '%s'", config.images_zip, config.images_extract_dir)
    shutil.unpack_archive(str(config.images_zip), str(config.images_extract_dir.parent))


def load_and_filter(config: IngestionConfig) -> pd.DataFrame:
    """
    Load Train.csv, filter to target disease classes, attach image paths,
    and build a numeric class_id mapping.
    """
    logger.info("Loading annotations from '%s'", config.train_csv)
    df = pd.read_csv(config.train_csv)

    original_len = len(df)
    df = df[df["class"].isin(config.target_classes)].copy()
    logger.info(
        "Filtered %d → %d rows (kept classes: %s)",
        original_len, len(df), list(config.target_classes),
    )

    df["image_path"] = df["Image_ID"].apply(
        lambda x: config.images_extract_dir / x
    )

    class_mapper = {cls: idx for idx, cls in enumerate(sorted(df["class"].unique()))}
    df["class_id"] = df["class"].map(class_mapper)
    logger.info("Class mapping: %s", class_mapper)

    return df


def split_dataset(
    df: pd.DataFrame,
    config: IngestionConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Stratified image-level train/val split.

    Splits on unique Image_IDs (stratified by class) to prevent
    bounding-box rows of the same image leaking across splits.
    """
    unique_imgs = df.drop_duplicates(subset=["Image_ID"])
    X_train_ids, X_val_ids = train_test_split(
        unique_imgs,
        test_size=config.val_split,
        stratify=unique_imgs["class"],
        random_state=config.random_state,
    )

    train_df = df[df["Image_ID"].isin(X_train_ids["Image_ID"])].copy()
    val_df = df[df["Image_ID"].isin(X_val_ids["Image_ID"])].copy()

    logger.info(
        "Split: %d train rows (%d images)  |  %d val rows (%d images)",
        len(train_df), train_df["Image_ID"].nunique(),
        len(val_df), val_df["Image_ID"].nunique(),
    )
    return train_df, val_df


def load_data(config: IngestionConfig | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """End-to-end ingestion: extract → load → filter → split."""
    config = config or IngestionConfig()
    extract_images(config)
    df = load_and_filter(config)
    return split_dataset(df, config)