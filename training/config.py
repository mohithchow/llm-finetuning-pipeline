from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ModelConfig:
    base_model: str = "microsoft/phi-2"          # Small, powerful, free on HuggingFace
    max_seq_length: int = 2048
    dtype: Optional[str] = None                  # None = auto-detect
    load_in_4bit: bool = True                    # QLoRA quantization


@dataclass
class LoRAConfig:
    r: int = 16                                  # LoRA rank
    lora_alpha: int = 32
    target_modules: list = field(default_factory=lambda: ["q_proj", "v_proj", "k_proj", "o_proj"])
    lora_dropout: float = 0.05
    bias: str = "none"
    task_type: str = "CAUSAL_LM"


@dataclass
class TrainingConfig:
    output_dir: str = "./outputs"
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 2
    per_device_eval_batch_size: int = 2
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    weight_decay: float = 0.001
    warmup_ratio: float = 0.03
    lr_scheduler_type: str = "cosine"
    logging_steps: int = 10
    save_steps: int = 100
    eval_steps: int = 100
    fp16: bool = False
    bf16: bool = False
    max_grad_norm: float = 0.3
    group_by_length: bool = True
    report_to: str = "none"                      # "wandb" if you have it


@dataclass
class DataConfig:
    dataset_name: str = "tatsu-lab/alpaca"       # Public instruction dataset
    dataset_split: str = "train"
    val_split_size: float = 0.1
    max_samples: int = 5000                      # Subset for fast iteration
    text_column: str = "text"
    prompt_template: str = "alpaca"


@dataclass
class PipelineConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    data: DataConfig = field(default_factory=DataConfig)
    hub_model_id: str = ""                       # Set to push to HuggingFace Hub
    push_to_hub: bool = False
