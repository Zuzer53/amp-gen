"""Train (or retrain) the activity classifier and save it + evaluation metrics.

Usage:
    python train_classifier.py                  # uses classifier.model_type from settings.yaml
    python train_classifier.py --model random_forest
    python train_classifier.py --model finetuned_esm2
"""
import argparse
import json

from classifiers.finetuned_esm2_classifier import FinetunedESM2Classifier
from classifiers.random_forest_classifier import RandomForestActivityClassifier
from utils.config_loader import settings
from utils.logging_config import get_logger

logger = get_logger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Train the AMP-GEN activity classifier.")
    parser.add_argument("--model", choices=["random_forest", "finetuned_esm2"],
                         default=settings()["classifier"]["model_type"])
    args = parser.parse_args()

    cls = FinetunedESM2Classifier if args.model == "finetuned_esm2" else RandomForestActivityClassifier
    logger.info("Training classifier: %s", args.model)
    clf = cls().train()
    clf.save()
    print(json.dumps(clf.last_eval_metrics, indent=2))


if __name__ == "__main__":
    main()
