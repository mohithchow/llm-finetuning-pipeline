"""
Entry point for the fine-tuning pipeline.
Usage: python scripts/run_training.py
"""
import logging
import json
from pathlib import Path
from training.config import PipelineConfig
from data.prepare import load_and_prepare
from training.trainer import train

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def main():
    config = PipelineConfig()
    config.model.base_model = "microsoft/phi-2"
    config.data.max_samples = 2000
    config.training.num_train_epochs = 2
    config.training.output_dir = "./outputs/phi2-alpaca-qlora"

    logger.info("Loading and preparing dataset...")
    train_ds, val_ds = load_and_prepare(config.data)

    logger.info(f"Starting QLoRA fine-tuning on {len(train_ds)} samples...")
    trainer = train(config, train_ds, val_ds)

    metrics = trainer.evaluate()
    Path("./outputs").mkdir(exist_ok=True)
    with open("./outputs/eval_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Training complete. Eval metrics: {metrics}")


if __name__ == "__main__":
    main()
