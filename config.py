"""
config.py — Central Configuration for LLM Efficiency Pipeline
==============================================================
All hyperparameters, paths, and flags live here.
Every other module imports from this file.
"""

import os

# ─────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR      = os.path.join(BASE_DIR, "models")
RESULTS_DIR     = os.path.join(BASE_DIR, "results")
CACHE_DIR       = os.path.join(BASE_DIR, ".cache")

MODEL_SAVE_PATH     = os.path.join(MODELS_DIR, "distilbert_finetuned")
PRUNED_MODEL_PATH   = os.path.join(MODELS_DIR, "distilbert_pruned")
STUDENT_MODEL_PATH  = os.path.join(MODELS_DIR, "student_distilled")
ONNX_MODEL_PATH     = os.path.join(MODELS_DIR, "model.onnx")
TFLITE_MODEL_PATH   = os.path.join(MODELS_DIR, "model.tflite")
TF_SAVED_MODEL_PATH = os.path.join(MODELS_DIR, "tf_saved_model")

# ─────────────────────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────────────────────
DATASET_NAME        = "imdb"
TRAIN_SUBSET_SIZE   = 50     # Tiny subset for quick demo
EVAL_SUBSET_SIZE    = 20
MAX_SEQ_LENGTH      = 64     # Shorter seq length

# ─────────────────────────────────────────────────────────────
# MODEL
# ─────────────────────────────────────────────────────────────
BASE_MODEL_NAME     = "distilbert-base-uncased"
NUM_LABELS          = 2

# ─────────────────────────────────────────────────────────────
# TRAINING
# ─────────────────────────────────────────────────────────────
TRAIN_BATCH_SIZE    = 8      # Smaller batch for low-memory CPUs
EVAL_BATCH_SIZE     = 16
LEARNING_RATE       = 2e-5
NUM_EPOCHS          = 1      # 1 epoch for demo
WEIGHT_DECAY        = 0.01
SEED                = 42

# ─────────────────────────────────────────────────────────────
# PRUNING
# ─────────────────────────────────────────────────────────────
PRUNE_AMOUNTS       = [0.1, 0.2, 0.3]  # Sparsity levels to test

# ─────────────────────────────────────────────────────────────
# KNOWLEDGE DISTILLATION
# ─────────────────────────────────────────────────────────────
KD_ALPHA            = 0.5    # Weight for KL-divergence loss
KD_TEMPERATURE      = 4.0    # Softening temperature
KD_EPOCHS           = 2
KD_BATCH_SIZE       = 8

# ─────────────────────────────────────────────────────────────
# INFERENCE BENCHMARK
# ─────────────────────────────────────────────────────────────
BENCHMARK_SAMPLES   = 5      # Fewer samples for benchmarking

# ─────────────────────────────────────────────────────────────
# RESULT FILES
# ─────────────────────────────────────────────────────────────
TRAINING_RESULTS_FILE       = os.path.join(RESULTS_DIR, "training_metrics.json")
PRUNING_RESULTS_FILE        = os.path.join(RESULTS_DIR, "pruning_results.json")
DISTILLATION_RESULTS_FILE   = os.path.join(RESULTS_DIR, "distillation_results.json")
ONNX_RESULTS_FILE           = os.path.join(RESULTS_DIR, "onnx_results.json")
TFLITE_RESULTS_FILE         = os.path.join(RESULTS_DIR, "tflite_results.json")
FINAL_COMPARISON_CSV        = os.path.join(RESULTS_DIR, "final_comparison.csv")

# ─────────────────────────────────────────────────────────────
# AUTO-CREATE DIRECTORIES
# ─────────────────────────────────────────────────────────────
for _dir in [MODELS_DIR, RESULTS_DIR, CACHE_DIR]:
    os.makedirs(_dir, exist_ok=True)
