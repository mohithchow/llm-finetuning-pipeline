"""
FastAPI inference server for the fine-tuned model.
Supports both LoRA adapter + base model and merged model.
"""
import logging
from contextlib import asynccontextmanager
from typing import Optional
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
from peft import PeftModel
import threading
import os

logger = logging.getLogger(__name__)

MODEL_NAME = os.getenv("BASE_MODEL", "microsoft/phi-2")
ADAPTER_PATH = os.getenv("ADAPTER_PATH", "./outputs")

model = None
tokenizer = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, tokenizer
    logger.info(f"Loading model: {MODEL_NAME} + adapter: {ADAPTER_PATH}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, device_map="auto", torch_dtype=torch.float16, trust_remote_code=True
    )
    model = PeftModel.from_pretrained(base, ADAPTER_PATH)
    model.eval()
    logger.info("Model loaded.")
    yield
    del model, tokenizer


app = FastAPI(title="Fine-tuned LLM Inference API", version="1.0.0", lifespan=lifespan)


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=4096)
    max_new_tokens: int = Field(default=256, ge=1, le=2048)
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)
    stream: bool = False


class GenerateResponse(BaseModel):
    generated_text: str
    prompt: str
    tokens_generated: int


@app.post("/generate", response_model=GenerateResponse)
async def generate(req: GenerateRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    inputs = tokenizer(req.prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=req.max_new_tokens,
            temperature=max(req.temperature, 1e-7),
            do_sample=req.temperature > 0,
            top_p=req.top_p,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    generated = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    return GenerateResponse(generated_text=generated, prompt=req.prompt, tokens_generated=len(new_tokens))


@app.post("/generate/stream")
async def generate_stream(req: GenerateRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    inputs = tokenizer(req.prompt, return_tensors="pt").to(model.device)
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

    generation_kwargs = dict(
        **inputs,
        streamer=streamer,
        max_new_tokens=req.max_new_tokens,
        temperature=max(req.temperature, 1e-7),
        do_sample=req.temperature > 0,
        top_p=req.top_p,
        pad_token_id=tokenizer.eos_token_id,
    )
    thread = threading.Thread(target=model.generate, kwargs=generation_kwargs)
    thread.start()

    def token_generator():
        for text in streamer:
            yield f"data: {text}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(token_generator(), media_type="text/event-stream")


@app.get("/health")
async def health():
    return {"status": "healthy", "model": MODEL_NAME, "adapter": ADAPTER_PATH}
