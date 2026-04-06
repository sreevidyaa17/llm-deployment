"""
evaluate_models.py — Evaluation Metrics for LLM Efficiency Pipeline
=====================================================================
Covers:
  - Accuracy and F1 measurement
  - Inference latency (ms per sample)
  - Model size on disk
  - Support for PyTorch models
"""

import os
import time
import json
import torch
import numpy as np
from datasets import load_from_disk
from transformers import DistilBertForSequenceClassification, DistilBertTokenizerFast
from sklearn.metrics import accuracy_score, f1_score
import config

def get_model_size(model_path):
    """Calculate total size of all files in a directory in MB."""
    total_size = 0
    for dirpath, dirnames, filenames in os.walk(model_path):
        for f in filenames:
            fp = os.path.join(dirpath, f)
            total_size += os.path.getsize(fp)
    return round(total_size / (1024 * 1024), 2)

def evaluate_pytorch_model(model_path, eval_dataset, num_samples=None):
    """
    Evaluate a PyTorch model on a dataset.
    Returns: accuracy, f1, avg_latency_ms, model_size_mb
    """
    if num_samples:
        eval_dataset = eval_dataset.select(range(min(num_samples, len(eval_dataset))))

    device = torch.device("cpu")
    model = DistilBertForSequenceClassification.from_pretrained(model_path).to(device)
    model.eval()

    inputs = eval_dataset["input_ids"]
    masks = eval_dataset["attention_mask"]
    labels = eval_dataset["labels"]

    all_preds = []
    latencies = []

    print(f"  Evaluating PyTorch model from {model_path}...")
    
    with torch.no_grad():
        for i in range(len(eval_dataset)):
            input_ids = inputs[i].unsqueeze(0).to(device)
            attention_mask = masks[i].unsqueeze(0).to(device)
            
            start_time = time.time()
            outputs = model(input_ids, attention_mask=attention_mask)
            end_time = time.time()
            
            latencies.append((end_time - start_time) * 1000) # ms
            
            logits = outputs.logits
            all_preds.append(torch.argmax(logits, dim=1).item())

    accuracy = accuracy_score(labels, all_preds)
    f1 = f1_score(labels, all_preds, average="weighted")
    avg_latency = np.mean(latencies)
    model_size = get_model_size(model_path)

    return {
        "accuracy": round(accuracy, 4),
        "f1": round(f1, 4),
        "latency_ms": round(avg_latency, 2),
        "size_mb": model_size
    }

if __name__ == "__main__":
    # Test evaluation
    cache_path = os.path.join(config.CACHE_DIR, "tokenized_imdb")
    if os.path.exists(cache_path):
        tokenized = load_from_disk(cache_path)
        eval_ds = tokenized["test"].shuffle(seed=config.SEED).select(range(config.EVAL_SUBSET_SIZE))
        
        if os.path.exists(config.MODEL_SAVE_PATH):
            metrics = evaluate_pytorch_model(config.MODEL_SAVE_PATH, eval_ds)
            print("\nEvaluation Results (Baseline):")
            print(json.dumps(metrics, indent=2))
        else:
            print(f"Model not found at {config.MODEL_SAVE_PATH}. Please run train_model.py first.")
    else:
        print("Dataset cache not found. Please run train_model.py first.")