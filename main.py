import argparse
import logging
import sys
from enum import Enum

from model.pest_detection.run_pest_detection_pipeline import run_pest_detection_pipeline
from model.disease_detection.run_disease_detection_pipeline import run_disease_detection_pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)



class Pipeline(str, Enum):
    PEST = "pest"
    DISEASE = "disease"
    ALL = "all"


PIPELINE_RUNNERS = {
    Pipeline.PEST: run_pest_detection_pipeline,
    Pipeline.DISEASE: run_disease_detection_pipeline,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run pest and/or disease detection pipelines.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--pipeline",
        type=Pipeline,
        choices=list(Pipeline),
        default=Pipeline.ALL,
        help=(
            f"'{Pipeline.PEST}'    — pest detection only.  "
            f"'{Pipeline.DISEASE}' — disease detection only.  "
            f"'{Pipeline.ALL}'     — run both sequentially."
        ),
    )
    parser.add_argument(
        "--device",
        default="0",
        help="Training device: GPU index (e.g. '0', '1') or 'cpu'.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.getLogger().setLevel(args.log_level)

    runners = (
        list(PIPELINE_RUNNERS.items())
        if args.pipeline == Pipeline.ALL
        else [(args.pipeline, PIPELINE_RUNNERS[args.pipeline])]
    )

    errors: list[tuple[str, Exception]] = []

    for name, runner in runners:
        try:
            runner(device=args.device)
        except Exception as e:
            logger.error("Pipeline '%s' failed: %s", name, e, exc_info=True)
            errors.append((name, e))

    if errors:
        logger.error(
            "%d pipeline(s) failed: %s",
            len(errors),
            ", ".join(name for name, _ in errors),
        )
        sys.exit(1)

    logger.info("All pipelines completed successfully.")


if __name__ == "__main__":
    main()