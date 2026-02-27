import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import mlflow
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from data_ingestion import load_data

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

REQUIRED_COLUMNS = {"Filepath", "Label"}




class SplitArrays(NamedTuple):
    """Preprocessed numpy arrays for a single split."""
    images: np.ndarray
    labels: np.ndarray


class PreprocessedData(NamedTuple):
    """All splits returned from preprocessing."""
    train: SplitArrays
    val: SplitArrays
    test: SplitArrays




@dataclass
class PreprocessingConfig:
    target_size: tuple[int, int] = (224, 224)
    batch_size: int = 32
    validation_split: float = 0.2
    seed: int = 42
    output_dir: Path = field(default_factory=lambda: Path("data/processed"))
    augmentation: dict = field(default_factory=lambda: {
        "horizontal_flip": True,
        "rotation_range": 10,
        "zoom_range": 0.1,
        "brightness_range": [0.9, 1.1],
    })





class PreprocessingStrategy(ABC):

    @abstractmethod
    def handle_data(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
    ) -> PreprocessedData:
        """Preprocess raw DataFrames into split arrays."""




class EfficientNetPreprocessing(PreprocessingStrategy):
    """
    Applies EfficientNet preprocessing and augmentation via ImageDataGenerator,
    then extracts all batches into in-memory numpy arrays.
    """

    def __init__(self, config: PreprocessingConfig | None = None) -> None:
        self.config = config or PreprocessingConfig()

    def handle_data(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
    ) -> PreprocessedData:
        self._validate_dataframes(train_df=train_df, test_df=test_df)

        logger.info("Building data generators (target_size=%s, batch_size=%d)",
                    self.config.target_size, self.config.batch_size)

        train_gen, val_gen = self._build_train_val_generators(train_df)
        test_gen = self._build_test_generator(test_df)

        logger.info("Extracting batches into memory")
        train = self._drain_generator(train_gen)
        val = self._drain_generator(val_gen)
        test = self._drain_generator(test_gen)

        data = PreprocessedData(train=train, val=val, test=test)

        self._save(data)
        self._log_mlflow_params()

        logger.info(
            "Preprocessing complete — train: %d, val: %d, test: %d",
            len(train.images), len(val.images), len(test.images),
        )
        return data

   

    def _build_train_val_generators(self, train_df: pd.DataFrame):
        gen = ImageDataGenerator(
            preprocessing_function=tf.keras.applications.efficientnet.preprocess_input,
            validation_split=self.config.validation_split,
            **self.config.augmentation,
        )
        common = self._flow_kwargs()
        train_flow = gen.flow_from_dataframe(train_df, subset="training", **common)
        val_flow = gen.flow_from_dataframe(train_df, subset="validation", **common)
        return train_flow, val_flow

    def _build_test_generator(self, test_df: pd.DataFrame):
        gen = ImageDataGenerator(
            preprocessing_function=tf.keras.applications.efficientnet.preprocess_input
        )
        return gen.flow_from_dataframe(
            test_df,
            shuffle=False,
            **{k: v for k, v in self._flow_kwargs().items() if k != "seed"},
        )

    def _flow_kwargs(self) -> dict:
        return dict(
            x_col="Filepath",
            y_col="Label",
            target_size=self.config.target_size,
            color_mode="rgb",
            class_mode="categorical",
            batch_size=self.config.batch_size,
            shuffle=True,
            seed=self.config.seed,
        )

   
    @staticmethod
    def _drain_generator(generator) -> SplitArrays:
        """Exhaust a Keras generator into a single pair of numpy arrays."""
        images, labels = [], []
        for batch_imgs, batch_lbls in generator:
            images.append(batch_imgs)
            labels.append(batch_lbls)
            if sum(len(b) for b in images) >= generator.n:
                break
        return SplitArrays(
            images=np.concatenate(images, axis=0),
            labels=np.concatenate(labels, axis=0),
        )

   

    def _save(self, data: PreprocessedData) -> None:
        out = self.config.output_dir
        out.mkdir(parents=True, exist_ok=True)

        for split_name, split in data._asdict().items():
            np.save(out / f"{split_name}_images.npy", split.images)
            np.save(out / f"{split_name}_labels.npy", split.labels)

        logger.info("Saved preprocessed arrays to '%s'", out)

    def _log_mlflow_params(self) -> None:
        mlflow.log_params({
            "target_size": self.config.target_size,
            "batch_size": self.config.batch_size,
            "validation_split": self.config.validation_split,
            "seed": self.config.seed,
        })



    @staticmethod
    def _validate_dataframes(**dataframes: pd.DataFrame) -> None:
        for name, df in dataframes.items():
            missing = REQUIRED_COLUMNS - set(df.columns)
            if missing:
                raise ValueError(f"'{name}' is missing columns: {missing}")
            if df.empty:
                raise ValueError(f"'{name}' is empty")



def preprocess(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    config: PreprocessingConfig | None = None,
) -> PreprocessedData:
    """Convenience wrapper: preprocess train/test DataFrames and return split arrays."""
    logger.info("Starting data preprocessing")
    strategy = EfficientNetPreprocessing(config=config)
    return strategy.handle_data(train_df=train_df, test_df=test_df)


def main() -> None:
    try:
        logger.info("Starting preprocessing pipeline")
        dataframes = load_data(data_dir="data/raw")
        data = preprocess(
            train_df=dataframes["train"],
            test_df=dataframes["test"],
        )
        logger.info(
            "Pipeline finished — train: %d, val: %d, test: %d samples",
            len(data.train.images), len(data.val.images), len(data.test.images),
        )
    except Exception as e:
        logger.error("Pipeline failed: %s", e)
        raise


if __name__ == "__main__":
    main()