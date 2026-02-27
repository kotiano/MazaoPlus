import pandas as pd
import logging
from pathlib import Path
from typing import Tuple

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
SPLITS = ("train", "test")


def collect_split_records(split_dir: Path, label_position: int = -1) -> list[dict]:
    """
    Collect image filepaths and labels from a single split directory.

    Expects structure: split_dir/<class_name>/<image_file>
    
    Args:
        split_dir: Path to the split directory (e.g. data/raw/train).
        label_position: Index of the path part to use as the label (-1 = parent folder).
    
    Returns:
        List of dicts with 'Filepath' and 'Label' keys.
    """
    if not split_dir.exists():
        raise FileNotFoundError(f"Split directory not found: {split_dir}")
    if not split_dir.is_dir():
        raise NotADirectoryError(f"Expected a directory, got: {split_dir}")

    records = []
    for class_dir in sorted(split_dir.iterdir()):
        if not class_dir.is_dir():
            logger.debug("Skipping non-directory entry: %s", class_dir)
            continue

        label = class_dir.name
        images = [p for p in class_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS]

        if not images:
            logger.warning("No images found in class directory: %s", class_dir)
            continue

        records.extend({"Filepath": str(img), "Label": label} for img in sorted(images))
        logger.debug("Collected %d images for class '%s'", len(images), label)

    return records


def load_data(
    data_dir: str | Path = "data/raw",
    splits: tuple[str, ...] = SPLITS,
) -> dict[str, pd.DataFrame]:
    """
    Load image filepaths and labels from a structured directory into DataFrames.

    Args:
        data_dir: Root directory containing split subdirectories.
        splits: Names of splits to load (default: train, test).

    Returns:
        Dict mapping split name to its DataFrame.
    
    Raises:
        FileNotFoundError: If a split directory doesn't exist.
        ValueError: If a split contains no images.
    """
    data_dir = Path(data_dir)
    logger.info("Loading data from '%s' (splits: %s)", data_dir, splits)

    result: dict[str, pd.DataFrame] = {}

    for split in splits:
        records = collect_split_records(data_dir / split)

        if not records:
            raise ValueError(f"No images found for split '{split}' in {data_dir / split}")

        df = pd.DataFrame(records)
        logger.info("Split '%s': %d samples across %d classes", split, len(df), df["Label"].nunique())
        result[split] = df

    return result


def save_dataframes(
    dataframes: dict[str, pd.DataFrame],
    output_dir: str | Path,
    filename_template: str = "{split}_data.csv",
) -> None:
    """
    Save DataFrames to CSV files.

    Args:
        dataframes: Mapping of split name to DataFrame.
        output_dir: Directory to write CSVs into.
        filename_template: Filename pattern; {split} is replaced with the split name.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for split, df in dataframes.items():
        out_path = output_dir / filename_template.format(split=split)
        df.to_csv(out_path, index=False)
        logger.info("Saved %d rows to '%s'", len(df), out_path)


def main(
    data_dir: str = "data/raw",
    output_dir: str = "data/processed",
) -> None:
    logger.info("Starting data ingestion")

    try:
        dataframes = load_data(data_dir=data_dir)
        save_dataframes(dataframes, output_dir=output_dir)
        logger.info("Data ingestion completed successfully")
    except (FileNotFoundError, NotADirectoryError, ValueError) as e:
        logger.error("Data ingestion failed: %s", e)
        raise


if __name__ == "__main__":
    main()