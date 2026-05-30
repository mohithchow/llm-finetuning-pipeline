"""
QLoRA fine-tuning pipeline using PEFT + TRL SFTTrainer.
Runs on free-tier Google Colab (T4) or any GPU.
"""
import logging
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
from trl import SFTTrainer, DataCollatorForCompletionOnlyLM
from datasets import Dataset
from training.config import PipelineConfig

logger = logging.getLogger(__name__)


def load_model_and_tokenizer(config: PipelineConfig):
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=config.model.load_in_4bit,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    ) if config.model.load_in_4bit else None

    logger.info(f"Loading base model: {config.model.base_model}")
    model = AutoModelForCausalLM.from_pretrained(
        config.model.base_model,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(config.model.base_model, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    if config.model.load_in_4bit:
        model = prepare_model_for_kbit_training(model)

    return model, tokenizer


def apply_lora(model, config: PipelineConfig):
    lora_config = LoraConfig(
        r=config.lora.r,
        lora_alpha=config.lora.lora_alpha,
        target_modules=config.lora.target_modules,
        lora_dropout=config.lora.lora_dropout,
        bias=config.lora.bias,
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model


def build_training_args(config: PipelineConfig) -> TrainingArguments:
    tc = config.training
    return TrainingArguments(
        output_dir=tc.output_dir,
        num_train_epochs=tc.num_train_epochs,
        per_device_train_batch_size=tc.per_device_train_batch_size,
        per_device_eval_batch_size=tc.per_device_eval_batch_size,
        gradient_accumulation_steps=tc.gradient_accumulation_steps,
        learning_rate=tc.learning_rate,
        weight_decay=tc.weight_decay,
        warmup_ratio=tc.warmup_ratio,
        lr_scheduler_type=tc.lr_scheduler_type,
        logging_steps=tc.logging_steps,
        save_steps=tc.save_steps,
        eval_steps=tc.eval_steps,
        evaluation_strategy="steps",
        save_strategy="steps",
        load_best_model_at_end=True,
        fp16=tc.fp16,
        bf16=tc.bf16,
        max_grad_norm=tc.max_grad_norm,
        group_by_length=tc.group_by_length,
        report_to=tc.report_to,
    )


def train(config: PipelineConfig, train_dataset: Dataset, val_dataset: Dataset):
    model, tokenizer = load_model_and_tokenizer(config)
    model = apply_lora(model, config)
    training_args = build_training_args(config)

    trainer = SFTTrainer(
        model=model,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        args=training_args,
        dataset_text_field="text",
        max_seq_length=config.model.max_seq_length,
        packing=False,
    )

    logger.info("Starting training...")
    trainer.train()

    model.save_pretrained(config.training.output_dir)
    tokenizer.save_pretrained(config.training.output_dir)
    logger.info(f"Model saved to {config.training.output_dir}")

    if config.push_to_hub and config.hub_model_id:
        model.push_to_hub(config.hub_model_id)
        tokenizer.push_to_hub(config.hub_model_id)
        logger.info(f"Pushed to HuggingFace Hub: {config.hub_model_id}")

    return trainer
