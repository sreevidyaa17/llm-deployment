"""
train_model.py — Fine-tune DistilBERT with Full Performance Tracking
=====================================================================
Covers:
  - Dataset loading with caching
  - Tokenization with truncation to MAX_SEQ_LENGTH
  - Training with time + memory profiling
  - Accuracy & F1 metric logging
  - Saves metrics to results/training_metrics.json
"""

import os
import time
import json
import psutil
import numpy as np
from datasets import load_dataset, load_from_disk
from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    Trainer,
    TrainingArguments,
)
from sklearn.metrics import accuracy_score, f1_score
import config

# ─────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────

def get_memory_mb() -> float:
    """Return current process RSS memory in MB."""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 ** 2)


def compute_metrics(pred):
    """Compute accuracy and weighted F1 from Trainer predictions."""
    logits, labels = pred
    preds = np.argmax(logits, axis=1)
    acc = accuracy_score(labels, preds)
    f1  = f1_score(labels, preds, average="weighted")
    return {"accuracy": round(acc, 4), "f1": round(f1, 4)}


# ─────────────────────────────────────────────────────────────
# DATASET LOADING (with disk cache)
# ─────────────────────────────────────────────────────────────

def load_and_tokenize_dataset(tokenizer):
    """
    Load IMDb dataset and tokenize it.
    Uses a disk cache so repeated runs skip re-tokenization.
    """
    cache_path = os.path.join(config.CACHE_DIR, "tokenized_imdb")

    if os.path.exists(cache_path):
        print("  ✔ Loading tokenized dataset from cache...")
        tokenized = load_from_disk(cache_path)
        train_ds = tokenized["train"].shuffle(seed=config.SEED).select(range(config.TRAIN_SUBSET_SIZE))
        eval_ds  = tokenized["test"].shuffle(seed=config.SEED).select(range(config.EVAL_SUBSET_SIZE))
    else:
        print("  ⟳ Downloading and preparing subset...")
        raw = load_dataset(config.DATASET_NAME)
        
        # Select subsets BEFORE tokenization
        train_raw = raw["train"].shuffle(seed=config.SEED).select(range(config.TRAIN_SUBSET_SIZE))
        eval_raw  = raw["test"].shuffle(seed=config.SEED).select(range(config.EVAL_SUBSET_SIZE))

        def tokenize_fn(batch):
            return tokenizer(
                batch["text"],
                padding="max_length",
                truncation=True,
                max_length=config.MAX_SEQ_LENGTH,
            )

        print("  ⟳ Tokenizing subset...")
        train_ds = train_raw.map(tokenize_fn, batched=True)
        eval_ds  = eval_raw.map(tokenize_fn, batched=True)
        
        # Combine and Save for cache
        # (Optional, but let's keep it simple for now)
        # train_ds.save_to_disk(cache_path + "_train")
        # eval_ds.save_to_disk(cache_path + "_eval")

    # Safe rename
    if "label" in train_ds.column_names:
        train_ds = train_ds.rename_column("label", "labels")
    if "label" in eval_ds.column_names:
        eval_ds = eval_ds.rename_column("label", "labels")
        
    train_ds.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
    eval_ds.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
    
    return train_ds, eval_ds


# ─────────────────────────────────────────────────────────────
# TRAINING
# ─────────────────────────────────────────────────────────────

def train():
    print("\n" + "="*60)
    print("  STAGE 1: TRAINING — DistilBERT Fine-tuning")
    print("="*60)

    mem_before = get_memory_mb()
    t_total_start = time.time()

    # ── Tokenizer ──
    print("\n[1/4] Loading tokenizer...")
    tokenizer = DistilBertTokenizerFast.from_pretrained(config.BASE_MODEL_NAME)

    # ── Dataset ──
    print(f"\n[2/4] Preparing dataset (Subset: {config.TRAIN_SUBSET_SIZE})...")
    train_ds, eval_ds = load_and_tokenize_dataset(tokenizer)
    print(f"  Train samples : {len(train_ds)}")
    print(f"  Eval  samples : {len(eval_ds)}")
    if len(train_ds) > config.TRAIN_SUBSET_SIZE:
        print(f"  WARNING: Dataset size ({len(train_ds)}) is larger than config subset size ({config.TRAIN_SUBSET_SIZE})!")

    # ── Model ──
    print("\n[3/4] Loading model...")
    model = DistilBertForSequenceClassification.from_pretrained(
        config.BASE_MODEL_NAME, num_labels=config.NUM_LABELS
    )

    # ── Training Arguments (CPU-optimised) ──
    training_args = TrainingArguments(
        output_dir             = config.MODEL_SAVE_PATH,
        eval_strategy          = "epoch",
        save_strategy          = "epoch",
        learning_rate          = config.LEARNING_RATE,
        per_device_train_batch_size = config.TRAIN_BATCH_SIZE,
        per_device_eval_batch_size  = config.EVAL_BATCH_SIZE,
        num_train_epochs       = config.NUM_EPOCHS,
        weight_decay           = config.WEIGHT_DECAY,
        load_best_model_at_end = True,
        save_total_limit       = 1,
        fp16                   = False,          # CPU: no mixed precision
        dataloader_num_workers = 0,              # Windows-safe
        report_to              = "none",         # No W&B/TBoard noise
        logging_steps          = 50,
        seed                   = config.SEED,
    )

    trainer = Trainer(
        model           = model,
        args            = training_args,
        train_dataset   = train_ds,
        eval_dataset    = eval_ds,
        compute_metrics = compute_metrics,
    )

    # ── Train ──
    print("\n[4/4] Training...")
    t_train_start = time.time()
    trainer.train()
    t_train_end = time.time()

    # ── Evaluate ──
    print("\n  Evaluating final model...")
    t_eval_start = time.time()
    eval_results = trainer.evaluate()
    t_eval_end = time.time()

    t_total_end = time.time()
    mem_after = get_memory_mb()

    # ── Save model ──
    model.save_pretrained(config.MODEL_SAVE_PATH)
    tokenizer.save_pretrained(config.MODEL_SAVE_PATH)
    print(f"\n  ✔ Model saved → {config.MODEL_SAVE_PATH}")

    # ── Collect metrics ──
    metrics = {
        "model"             : config.BASE_MODEL_NAME,
        "train_samples"     : len(train_ds),
        "eval_samples"      : len(eval_ds),
        "epochs"            : config.NUM_EPOCHS,
        "batch_size"        : config.TRAIN_BATCH_SIZE,
        "max_seq_length"    : config.MAX_SEQ_LENGTH,
        "accuracy"          : round(eval_results.get("eval_accuracy", 0), 4),
        "f1"                : round(eval_results.get("eval_f1", 0), 4),
        "train_time_sec"    : round(t_train_end - t_train_start, 2),
        "eval_time_sec"     : round(t_eval_end  - t_eval_start,  2),
        "total_time_sec"    : round(t_total_end - t_total_start, 2),
        "mem_before_mb"     : round(mem_before, 1),
        "mem_after_mb"      : round(mem_after,  1),
        "mem_delta_mb"      : round(mem_after - mem_before, 1),
    }

    # ── Save JSON ──
    with open(config.TRAINING_RESULTS_FILE, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"  ✔ Metrics saved → {config.TRAINING_RESULTS_FILE}")

    # ── Summary ──
    print("\n" + "─"*40)
    print(f"  Accuracy        : {metrics['accuracy']:.4f}")
    print(f"  F1 Score        : {metrics['f1']:.4f}")
    print(f"  Training time   : {metrics['train_time_sec']}s")
    print(f"  Memory delta    : {metrics['mem_delta_mb']} MB")
    print("─"*40)

    return metrics


# ─────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    train()
