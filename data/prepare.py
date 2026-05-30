"""
Dataset preparation for instruction fine-tuning.
Supports Alpaca, ShareGPT, and custom CSV formats.
"""
import logging
from typing import Optional
from datasets import load_dataset, Dataset
from training.config import DataConfig

logger = logging.getLogger(__name__)

ALPACA_TEMPLATE = """Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Input:
{input}

### Response:
{output}"""

CHAT_TEMPLATE = """<|system|>You are a helpful assistant.</s>
<|user|>{instruction}</s>
<|assistant|>{output}</s>"""


def format_alpaca(sample: dict) -> dict:
    return {
        "text": ALPACA_TEMPLATE.format(
            instruction=sample.get("instruction", ""),
            input=sample.get("input", ""),
            output=sample.get("output", ""),
        )
    }


def format_chat(sample: dict) -> dict:
    return {
        "text": CHAT_TEMPLATE.format(
            instruction=sample.get("instruction", sample.get("input", "")),
            output=sample.get("output", sample.get("response", "")),
        )
    }


def load_and_prepare(config: DataConfig) -> tuple[Dataset, Dataset]:
    logger.info(f"Loading dataset: {config.dataset_name}")
    dataset = load_dataset(config.dataset_name, split=config.dataset_split)

    if config.max_samples and len(dataset) > config.max_samples:
        dataset = dataset.shuffle(seed=42).select(range(config.max_samples))
        logger.info(f"Sampled {config.max_samples} examples")

    if config.prompt_template == "alpaca":
        dataset = dataset.map(format_alpaca, remove_columns=dataset.column_names)
    elif config.prompt_template == "chat":
        dataset = dataset.map(format_chat, remove_columns=dataset.column_names)

    dataset = dataset.filter(lambda x: len(x["text"]) > 50)

    split = dataset.train_test_split(test_size=config.val_split_size, seed=42)
    train_ds = split["train"]
    val_ds = split["test"]

    logger.info(f"Train: {len(train_ds)} | Val: {len(val_ds)}")
    return train_ds, val_ds


def load_custom_csv(csv_path: str, instruction_col: str = "instruction", output_col: str = "output") -> Dataset:
    import pandas as pd
    df = pd.read_csv(csv_path)
    df["text"] = df.apply(
        lambda r: ALPACA_TEMPLATE.format(instruction=r[instruction_col], input="", output=r[output_col]), axis=1
    )
    return Dataset.from_pandas(df[["text"]])
