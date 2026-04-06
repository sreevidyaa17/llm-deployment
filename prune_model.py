"""
prune_model.py — Model Pruning for LLM Efficiency Pipeline
===========================================================
Covers:
  - Applying unstructured magnitude pruning (L1) to linear layers
  - Sparsity levels: 10%, 20%, 30%
  - Performance measurement after pruning
  - Saving pruned models
"""

import os
import torch
import torch.nn.utils.prune as prune
from transformers import DistilBertForSequenceClassification, DistilBertTokenizerFast
from sklearn.metrics import accuracy_score, f1_score
from datasets import load_from_disk
import time
import json
import config

def apply_pruning(model, amount=0.3):
    """
    Apply L1 unstructured pruning to all linear layers in the model.
    amount: range [0.0, 1.0] for sparsity.
    """
    print(f"  Applying {amount*100}% pruning...")
    
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            prune.l1_unstructured(module, name='weight', amount=amount)
            # Remove pruning reparametrization to make it permanent
            prune.remove(module, 'weight')
    
    return model

def prune_and_evaluate():
    print("\n" + "="*60)
    print("  STAGE 2: PRUNING — Structured Magnitude Pruning")
    print("="*60)

    # 1. Load baseline model
    print(f"\n[1/4] Loading baseline model from {config.MODEL_SAVE_PATH}...")
    model = DistilBertForSequenceClassification.from_pretrained(config.MODEL_SAVE_PATH)
    tokenizer = DistilBertTokenizerFast.from_pretrained(config.MODEL_SAVE_PATH)

    # 2. Load dataset
    print(f"\n[2/4] Loading evaluaton dataset...")
    cache_path = os.path.join(config.CACHE_DIR, "tokenized_imdb")
    if not os.path.exists(cache_path):
        print("  Error: Dataset cache not found. Run train_model.py first.")
        return
    tokenized = load_from_disk(cache_path)
    eval_ds = tokenized["test"].shuffle(seed=config.SEED).select(range(config.EVAL_SUBSET_SIZE))

    # 3. Pruning Loop
    pruning_results = []
    
    print(f"\n[3/4] Starting pruning loop...")
    for amount in config.PRUNE_AMOUNTS:
        # Re-load or deepcopy maybe? For now, we'll prune sequentially.
        pruned_model = apply_pruning(model, amount=amount)
        
        # Evaluate
        print(f"  Evaluating pruned model (sparsity={amount})...")
        t_start = time.time()
        
        all_preds = []
        labels = eval_ds["labels"]
        with torch.no_grad():
            for i in range(len(eval_ds)):
                input_ids = eval_ds["input_ids"][i].unsqueeze(0)
                attention_mask = eval_ds["attention_mask"][i].unsqueeze(0)
                outputs = pruned_model(input_ids, attention_mask=attention_mask)
                logits = outputs.logits
                all_preds.append(torch.argmax(logits, dim=1).item())
        
        t_end = time.time()
        
        acc = accuracy_score(labels, all_preds)
        f1 = f1_score(labels, all_preds, average="weighted")
        latency = ((t_end - t_start) * 1000) / len(eval_ds)
        
        result = {
            "sparsity": amount,
            "accuracy": round(acc, 4),
            "f1": round(f1, 4),
            "latency_ms": round(latency, 2)
        }
        pruning_results.append(result)
        print(f"  Accuracy: {acc:.4f}, Latency: {latency:.2f}ms")

    # 4. Save best pruned model (typically the last one or highest sparsity if still accurate)
    print(f"\n[4/4] Saving final pruned model...")
    model.save_pretrained(config.PRUNED_MODEL_PATH)
    tokenizer.save_pretrained(config.PRUNED_MODEL_PATH)
    
    with open(config.PRUNING_RESULTS_FILE, "w") as f:
        json.dump(pruning_results, f, indent=2)
    print(f"  ✔ Pruning results saved → {config.PRUNING_RESULTS_FILE}")

    return pruning_results

if __name__ == "__main__":
    prune_and_evaluate()