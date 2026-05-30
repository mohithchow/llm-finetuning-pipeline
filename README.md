# LLM Fine-tuning Pipeline

End-to-end **QLoRA fine-tuning pipeline** for instruction-tuning large language models on consumer hardware. Fine-tune Phi-2 (2.7B) or Mistral-7B on custom datasets, evaluate with ROUGE/BLEU/perplexity, and serve via FastAPI.

## Pipeline Overview

```
Raw Dataset (Alpaca / Custom CSV)
          │
          ▼
┌─────────────────────┐
│   Data Preparation  │  Format → Alpaca/Chat template
│   (data/prepare.py) │  Train/Val split · Dedup · Filter
└──────────┬──────────┘
           │
           ▼
┌──────────────────────────────┐
│   QLoRA Fine-tuning          │
│   Base Model (4-bit NF4)     │  microsoft/phi-2 (free on HuggingFace)
│     + LoRA Adapters          │  r=16, alpha=32, target: qkvo_proj
│   SFTTrainer (TRL)           │  Gradient accumulation · cosine LR
└──────────┬───────────────────┘
           │
     ┌─────┴──────┐
     ▼            ▼
┌─────────┐  ┌──────────────┐
│  ROUGE  │  │    BLEU      │
│  ROUGE2 │  │  BERTScore   │  Automated metrics vs. reference outputs
│  ROUGEL │  │  Perplexity  │
└─────────┘  └──────────────┘
           │
           ▼
┌─────────────────┐
│  FastAPI Server │  Streaming token generation
│   /generate     │  LoRA adapter hot-loaded
│   /generate/    │  4-bit inference
│    stream       │
└─────────────────┘
           │
           ▼
  HuggingFace Hub  (optional push)
```

## Features

- **QLoRA** (4-bit NF4 quantization + LoRA) — train 7B models on a single T4 GPU
- **Multiple dataset formats**: Alpaca, ShareGPT, custom CSV
- **Automated evaluation**: ROUGE, BLEU, perplexity
- **Streaming inference**: Token-by-token SSE generation
- **HuggingFace Hub integration**: Push adapter to Hub with one flag
- **Google Colab notebook**: Ready-to-run training notebook included

## Supported Base Models (all free on HuggingFace)

| Model | Size | VRAM needed |
|-------|------|-------------|
| microsoft/phi-2 | 2.7B | ~6GB |
| TinyLlama/TinyLlama-1.1B-Chat | 1.1B | ~4GB |
| mistralai/Mistral-7B-v0.1 | 7B | ~6GB (4-bit) |
| meta-llama/Llama-3.2-3B | 3B | ~6GB |

## Quickstart

### 1. Install
```bash
pip install -r requirements.txt
```

### 2. Run Training (Colab recommended for GPU)
```bash
python scripts/run_training.py
# OR open notebooks/qlora_finetuning.ipynb in Google Colab
```

### 3. Evaluate
```python
from evaluation.evaluate import evaluate_model

results = evaluate_model(
    base_model="microsoft/phi-2",
    adapter_path="./outputs/phi2-alpaca-qlora",
    eval_prompts=["Explain what a neural network is."],
    reference_outputs=["A neural network is..."],
)
print(results)
# {'rouge': {'rougeL': 0.42}, 'bleu': 0.18, 'perplexity': 12.3}
```

### 4. Serve
```bash
BASE_MODEL=microsoft/phi-2 ADAPTER_PATH=./outputs/phi2-alpaca-qlora \
  uvicorn serving.inference:app --reload
```

### 5. Generate
```bash
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Explain transformer attention in simple terms.", "max_new_tokens": 200}'
```

## Training Configuration

Edit `training/config.py`:

```python
config.model.base_model = "microsoft/phi-2"
config.lora.r = 16               # LoRA rank — higher = more params
config.lora.lora_alpha = 32      # LoRA scaling factor
config.training.learning_rate = 2e-4
config.data.max_samples = 5000   # Subset size for fast iteration
config.push_to_hub = True        # Push adapter to HuggingFace Hub
config.hub_model_id = "your-username/phi2-finetuned"
```

## Project Structure

```
03-llm-finetuning-pipeline/
├── data/
│   └── prepare.py          # Dataset loading & formatting (Alpaca/Chat/CSV)
├── training/
│   ├── config.py           # Dataclass configs (Model, LoRA, Training, Data)
│   └── trainer.py          # QLoRA training with PEFT + TRL SFTTrainer
├── evaluation/
│   └── evaluate.py         # ROUGE, BLEU, perplexity metrics
├── serving/
│   └── inference.py        # FastAPI streaming inference server
├── scripts/
│   └── run_training.py     # Training entry point
└── notebooks/              # Google Colab-ready notebooks
```

## Key Design Decisions

- **QLoRA over full fine-tuning**: 4-bit NF4 quantization reduces VRAM 4× — enables 7B models on free Colab T4 (16GB).
- **SFTTrainer over raw training loop**: Handles packing, gradient checkpointing, and distributed training automatically.
- **Alpaca template**: Proven instruction format; consistent `### Instruction / ### Response` structure improves instruction following.
- **Adapter-only serving**: Load base model once, hot-swap LoRA adapters per tenant — scales to multi-tenant serving.

---
*Designed for Google Colab free tier (T4 GPU). No paid compute needed.*
