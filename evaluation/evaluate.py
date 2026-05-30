"""
Comprehensive evaluation of fine-tuned LLMs.
Metrics: ROUGE, BLEU, BERTScore, perplexity, and custom task metrics.
"""
import json
import logging
from typing import List, Optional
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from rouge_score import rouge_scorer
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
import numpy as np

logger = logging.getLogger(__name__)


def load_finetuned_model(base_model: str, adapter_path: str):
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        device_map="auto",
        torch_dtype=torch.float16,
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model, tokenizer


def generate_responses(
    model,
    tokenizer,
    prompts: List[str],
    max_new_tokens: int = 256,
    temperature: float = 0.1,
) -> List[str]:
    responses = []
    for prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=temperature > 0,
                pad_token_id=tokenizer.eos_token_id,
            )
        decoded = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        responses.append(decoded.strip())
    return responses


def compute_rouge(predictions: List[str], references: List[str]) -> dict:
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    scores = {"rouge1": [], "rouge2": [], "rougeL": []}
    for pred, ref in zip(predictions, references):
        result = scorer.score(ref, pred)
        for key in scores:
            scores[key].append(result[key].fmeasure)
    return {k: round(np.mean(v), 4) for k, v in scores.items()}


def compute_bleu(predictions: List[str], references: List[str]) -> float:
    refs = [[ref.split()] for ref in references]
    hyps = [pred.split() for pred in predictions]
    smoothie = SmoothingFunction().method4
    return round(corpus_bleu(refs, hyps, smoothing_function=smoothie), 4)


def compute_perplexity(model, tokenizer, texts: List[str]) -> float:
    total_loss = 0.0
    count = 0
    for text in texts:
        enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(model.device)
        with torch.no_grad():
            out = model(**enc, labels=enc["input_ids"])
        total_loss += out.loss.item()
        count += 1
    return round(np.exp(total_loss / count), 4) if count > 0 else float("inf")


def evaluate_model(
    base_model: str,
    adapter_path: str,
    eval_prompts: List[str],
    reference_outputs: List[str],
    eval_texts: Optional[List[str]] = None,
) -> dict:
    logger.info("Loading fine-tuned model for evaluation...")
    model, tokenizer = load_finetuned_model(base_model, adapter_path)

    logger.info(f"Generating responses for {len(eval_prompts)} prompts...")
    predictions = generate_responses(model, tokenizer, eval_prompts)

    rouge = compute_rouge(predictions, reference_outputs)
    bleu = compute_bleu(predictions, reference_outputs)
    ppl = compute_perplexity(model, tokenizer, eval_texts or eval_prompts)

    results = {
        "num_samples": len(eval_prompts),
        "rouge": rouge,
        "bleu": bleu,
        "perplexity": ppl,
        "sample_outputs": [
            {"prompt": p[:100], "prediction": r[:200], "reference": ref[:200]}
            for p, r, ref in zip(eval_prompts[:3], predictions[:3], reference_outputs[:3])
        ],
    }
    logger.info(f"Evaluation results: ROUGE-L={rouge['rougeL']}, BLEU={bleu}, PPL={ppl}")
    return results
