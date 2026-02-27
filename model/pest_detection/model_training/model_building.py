import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

import mlflow
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

from data_preparation.data_ingestion import load_data
from data_preparation.data_preprocessing import PreprocessedData, PreprocessingConfig, preprocess

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)




@dataclass
class TrainingConfig:
    model_path: Path = field(default_factory=lambda: Path("data/models/pest_classifier.keras"))
    target_size: tuple[int, int, int] = (224, 224, 3)
    num_classes: int = 8
    learning_rate: float = 1e-4
    epochs: int = 20
    fine_tune_layers: int = 20
    dropout_rate: float = 0.3
    label_smoothing: float = 0.1
    early_stopping_patience: int = 5
    reduce_lr_patience: int = 3
    reduce_lr_factor: float = 0.5




class BaseClassifier(ABC):

    @abstractmethod
    def build(self) -> tf.keras.Model:
        """Construct and compile the model."""

    @abstractmethod
    def train(self, data: PreprocessedData) -> tf.keras.Model:
        """Train on preprocessed split data and return the fitted model."""



class EfficientNetClassifier(BaseClassifier):
    """
    EfficientNetB0-based image classifier with partial fine-tuning,
    MLflow parameter/metric logging, and automatic model checkpointing.
    """

    def __init__(self, config: TrainingConfig | None = None) -> None:
        self.config = config or TrainingConfig()
        self._model: tf.keras.Model | None = None



    def build(self) -> tf.keras.Model:
        logger.info(
            "Building EfficientNetB0 classifier (classes=%d, fine_tune_layers=%d)",
            self.config.num_classes,
            self.config.fine_tune_layers,
        )
        inputs = tf.keras.layers.Input(shape=self.config.target_size)

        backbone = EfficientNetB0(
            include_top=False,
            weights="imagenet",
            input_tensor=inputs,
            pooling="max",
        )
        for layer in backbone.layers[: -self.config.fine_tune_layers]:
            layer.trainable = False

        x = self._dense_block(backbone.output, units=256)
        x = self._dense_block(x, units=128)
        outputs = tf.keras.layers.Dense(
            self.config.num_classes, activation="softmax", name="predictions"
        )(x)

        model = tf.keras.Model(inputs=inputs, outputs=outputs, name="efficientnet_classifier")
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=self.config.learning_rate),
            loss=tf.keras.losses.CategoricalCrossentropy(
                label_smoothing=self.config.label_smoothing
            ),
            metrics=["accuracy"],
        )
        self._model = model
        return model

    def train(self, data: PreprocessedData) -> tf.keras.Model:
        if self._model is None:
            self.build()

        logger.info("Starting training (epochs=%d, lr=%s)", self.config.epochs, self.config.learning_rate)

        history = self._model.fit(
            x=data.train.images,
            y=data.train.labels,
            validation_data=(data.val.images, data.val.labels),
            epochs=self.config.epochs,
            callbacks=self._build_callbacks(),
        )

        self._log_mlflow(history)
        return self._model



    def _dense_block(self, x: tf.Tensor, units: int) -> tf.Tensor:
        """Dense → BatchNorm → ReLU → Dropout."""
        x = tf.keras.layers.Dense(units)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation("relu")(x)
        x = tf.keras.layers.Dropout(self.config.dropout_rate)(x)
        return x

    def _build_callbacks(self) -> list:
        self.config.model_path.parent.mkdir(parents=True, exist_ok=True)
        return [
            ModelCheckpoint(
                filepath=str(self.config.model_path),
                monitor="val_loss",
                save_best_only=True,
                save_weights_only=False,
                verbose=1,
            ),
            EarlyStopping(
                monitor="val_loss",
                patience=self.config.early_stopping_patience,
                restore_best_weights=True,
                verbose=1,
            ),
            ReduceLROnPlateau(
                monitor="val_loss",
                factor=self.config.reduce_lr_factor,
                patience=self.config.reduce_lr_patience,
                verbose=1,
            ),
        ]

    def _log_mlflow(self, history: tf.keras.callbacks.History) -> None:
        mlflow.log_params({
            "epochs": self.config.epochs,
            "learning_rate": self.config.learning_rate,
            "num_classes": self.config.num_classes,
            "target_size": self.config.target_size,
            "dropout_rate": self.config.dropout_rate,
            "label_smoothing": self.config.label_smoothing,
            "fine_tune_layers": self.config.fine_tune_layers,
        })

        for metric in ("loss", "accuracy", "val_loss", "val_accuracy"):
            values = history.history.get(metric)
            if values:
                mlflow.log_metric(metric, values[-1])



def train_classifier(
    data: PreprocessedData,
    config: TrainingConfig | None = None,
) -> tf.keras.Model:
    """Build and train an EfficientNetClassifier, returning the fitted model."""
    classifier = EfficientNetClassifier(config=config)
    classifier.build()
    return classifier.train(data)


def main() -> tf.keras.Model:
    try:
        logger.info("Starting training pipeline")

        prep_config = PreprocessingConfig(target_size=(224, 224), batch_size=32)
        train_config = TrainingConfig(num_classes=8)

        logger.info("Loading data")
        dataframes = load_data(data_dir="data/raw")

        logger.info("Preprocessing data")
        data = preprocess(
            train_df=dataframes["train"],
            test_df=dataframes["test"],
            config=prep_config,
        )

        logger.info("Training model")
        model = train_classifier(data=data, config=train_config)

        logger.info("Training pipeline completed successfully")
        return model

    except Exception as e:
        logger.error("Training pipeline failed: %s", e)
        raise


if __name__ == "__main__":
    main()