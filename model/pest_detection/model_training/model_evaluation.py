import itertools
import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)




class EvaluationResults(NamedTuple):
    """All artefacts produced by a single evaluation run."""
    test_loss: float
    test_accuracy: float
    classification_report: dict
    confusion_matrix: np.ndarray




@dataclass
class EvaluationConfig:
    output_dir: Path = field(default_factory=lambda: Path("data/evaluation"))
    model_path: Path = field(default_factory=lambda: Path("data/models/pest_classifier.keras"))
    processed_dir: Path = field(default_factory=lambda: Path("data/processed"))
    confusion_matrix_figsize: tuple[int, int] = (15, 7)
    confusion_matrix_text_size: int = 10
    normalize_confusion_matrix: bool = False




class EvaluationStrategy(ABC):

    @abstractmethod
    def evaluate(
        self,
        model: tf.keras.Model,
        test_images: np.ndarray,
        test_labels: np.ndarray,
        class_names: list[str],
    ) -> EvaluationResults:
        """Evaluate model and return structured results."""




class ClassifierEvaluation(EvaluationStrategy):
    """
    Evaluates a Keras classifier: computes loss/accuracy, generates a
    classification report and confusion matrix, and persists all artefacts.
    """

    def __init__(self, config: EvaluationConfig | None = None) -> None:
        self.config = config or EvaluationConfig()
        self.config.output_dir.mkdir(parents=True, exist_ok=True)



    def evaluate(
        self,
        model: tf.keras.Model,
        test_images: np.ndarray,
        test_labels: np.ndarray,
        class_names: list[str],
    ) -> EvaluationResults:
        logger.info("Evaluating model on %d test samples", len(test_images))

        test_loss, test_accuracy = model.evaluate(test_images, test_labels, verbose=0)
        logger.info("Test loss: %.4f  |  Test accuracy: %.4f", test_loss, test_accuracy)

        pred_labels, true_labels = self._predict(model, test_images, test_labels)
        report = self._build_classification_report(true_labels, pred_labels, class_names)
        cm = confusion_matrix(true_labels, pred_labels)

        results = EvaluationResults(
            test_loss=float(test_loss),
            test_accuracy=float(test_accuracy),
            classification_report=report,
            confusion_matrix=cm,
        )

        self._save_results(results, class_names)
        return results



    @staticmethod
    def _predict(
        model: tf.keras.Model,
        images: np.ndarray,
        labels: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        pred_probs = model.predict(images, verbose=0)
        return np.argmax(pred_probs, axis=1), np.argmax(labels, axis=1)

    @staticmethod
    def _build_classification_report(
        true_labels: np.ndarray,
        pred_labels: np.ndarray,
        class_names: list[str],
    ) -> dict:
        return classification_report(
            true_labels, pred_labels, target_names=class_names, output_dict=True
        )



    def _save_results(self, results: EvaluationResults, class_names: list[str]) -> None:
        out = self.config.output_dir

        metrics_path = out / "metrics.json"
        with metrics_path.open("w") as f:
            json.dump({"test_loss": results.test_loss, "test_accuracy": results.test_accuracy}, f, indent=4)
        logger.info("Saved metrics to '%s'", metrics_path)

        report_path = out / "classification_report.json"
        with report_path.open("w") as f:
            json.dump(results.classification_report, f, indent=4)
        logger.info("Saved classification report to '%s'", report_path)

        cm_path = out / "confusion_matrix.png"
        self._plot_confusion_matrix(results.confusion_matrix, class_names, save_path=cm_path)
        logger.info("Saved confusion matrix to '%s'", cm_path)

    def _plot_confusion_matrix(
        self,
        cm: np.ndarray,
        class_names: list[str],
        save_path: Path,
    ) -> None:
        cfg = self.config
        normalize = cfg.normalize_confusion_matrix
        text_size = cfg.confusion_matrix_text_size

        cm_display = cm.astype("float") / cm.sum(axis=1, keepdims=True) if normalize else cm
        n_classes = cm.shape[0]
        threshold = (cm.max() + cm.min()) / 2.0

        fig, ax = plt.subplots(figsize=cfg.confusion_matrix_figsize)
        cax = ax.matshow(cm_display, cmap=plt.cm.Blues)
        fig.colorbar(cax)

        ax.set(
            title="Confusion Matrix",
            xlabel="Predicted label",
            ylabel="True label",
            xticks=np.arange(n_classes),
            yticks=np.arange(n_classes),
            xticklabels=class_names,
            yticklabels=class_names,
        )
        ax.xaxis.set_label_position("bottom")
        ax.xaxis.tick_bottom()
        plt.xticks(rotation=90, fontsize=text_size)
        plt.yticks(fontsize=text_size)

        for i, j in itertools.product(range(n_classes), range(n_classes)):
            value = cm_display[i, j]
            label = f"{value:.2f}" if normalize else f"{int(value)}"
            ax.text(
                j, i, label,
                ha="center",
                color="white" if cm[i, j] > threshold else "black",
                fontsize=text_size,
            )

        fig.savefig(save_path, bbox_inches="tight")
        plt.close(fig)




def evaluate_classifier(
    model: tf.keras.Model,
    test_images: np.ndarray,
    test_labels: np.ndarray,
    class_names: list[str],
    config: EvaluationConfig | None = None,
) -> EvaluationResults:
    """Convenience wrapper: evaluate a classifier and return structured results."""
    evaluator = ClassifierEvaluation(config=config)
    return evaluator.evaluate(model, test_images, test_labels, class_names)


def main() -> None:
    try:
        logger.info("Starting model evaluation pipeline")
        config = EvaluationConfig()

        logger.info("Loading test data from '%s'", config.processed_dir)
        test_images: np.ndarray = np.load(config.processed_dir / "test_images.npy")
        test_labels: np.ndarray = np.load(config.processed_dir / "test_labels.npy")

        num_classes = test_labels.shape[1]
        class_names = [f"class_{i}" for i in range(num_classes)]

        if not config.model_path.exists():
            raise FileNotFoundError(f"Model not found at '{config.model_path}'")
        logger.info("Loading model from '%s'", config.model_path)
        model = tf.keras.models.load_model(config.model_path)

        results = evaluate_classifier(
            model=model,
            test_images=test_images,
            test_labels=test_labels,
            class_names=class_names,
            config=config,
        )

        logger.info(
            "Evaluation complete — loss: %.4f  |  accuracy: %.4f",
            results.test_loss,
            results.test_accuracy,
        )

    except Exception as e:
        logger.error("Evaluation pipeline failed: %s", e)
        raise


if __name__ == "__main__":
    main()