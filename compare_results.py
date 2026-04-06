"""
compare_results.py — Final Comparison and Analysis
===================================================
Covers:
  - Reading all JSON results from memory/disk
  - Generating a rich comparison table
  - Exporting final metrics to CSV
"""

import os
import json
import pandas as pd
from tabulate import tabulate
import config

def load_json(filepath):
    """Safe load for JSON files."""
    if os.path.exists(filepath):
        with open(filepath, 'r') as f:
            return json.load(f)
    return None

def compare_all():
    print("\n" + "="*60)
    print("  STAGE 6: COMPARISON & ANALYSIS — Final Results")
    print("="*60)

    # 1. Gather results
    train_res = load_json(config.TRAINING_RESULTS_FILE)
    prune_res = load_json(config.PRUNING_RESULTS_FILE)
    distill_res = load_json(config.DISTILLATION_RESULTS_FILE)
    onnx_res = load_json(config.ONNX_RESULTS_FILE)
    tflite_res = load_json(config.TFLITE_RESULTS_FILE)

    # 2. Build Table Data
    data = []

    # Baseline (Fine-tuned PyTorch)
    if train_res:
        data.append({
            "Model Variant" : "Baseline (PyTorch)",
            "Accuracy"      : f"{train_res['accuracy']:.4f}",
            "F1 Score"      : f"{train_res['f1']:.4f}",
            "Latency (ms)"  : "N/A (Grouped)",
            "Model Size (MB)": "268 MB (approx)" # Standard DistilBERT
        })

    # Pruned Models
    if prune_res:
        for p in prune_res:
            data.append({
                "Model Variant" : f"Pruned ({int(p['sparsity']*100)}%)",
                "Accuracy"      : f"{p['accuracy']:.4f}",
                "F1 Score"      : f"{p['f1']:.4f}",
                "Latency (ms)"  : f"{p['latency_ms']:.2f}",
                "Model Size (MB)": "268 MB (Sparse)" # Pruning doesn't reduce file size in PyTorch unless saved specially
            })

    # Distilled Model
    if distill_res:
        data.append({
            "Model Variant" : "Distilled Student (MLP)",
            "Accuracy"      : f"{distill_res['accuracy']:.4f}",
            "F1 Score"      : f"{distill_res['f1']:.4f}",
            "Latency (ms)"  : "Fast (CPU)",
            "Model Size (MB)": "~1 MB"
        })

    # ONNX Model
    if onnx_res:
        data.append({
            "Model Variant" : "ONNX (Optimized)",
            "Accuracy"      : f"{onnx_res['accuracy']:.4f}",
            "F1 Score"      : f"{onnx_res['f1']:.4f}",
            "Latency (ms)"  : f"{onnx_res['latency_ms']:.2f}",
            "Model Size (MB)": f"{onnx_res['size_mb']:.1f}"
        })

    # TFLite Model
    if tflite_res:
        data.append({
            "Model Variant" : "TFLite (Quantized)",
            "Accuracy"      : f"{tflite_res['accuracy']:.4f}",
            "F1 Score"      : f"{tflite_res['f1']:.4f}",
            "Latency (ms)"  : f"{tflite_res['latency_ms']:.2f}",
            "Model Size (MB)": f"{tflite_res['size_mb']:.1f}"
        })

    # 3. Create DataFrame and CSV
    df = pd.DataFrame(data)
    df.to_csv(config.FINAL_COMPARISON_CSV, index=False)
    print(f"\n  ✔ Final comparison CSV saved → {config.FINAL_COMPARISON_CSV}")

    # 4. Display Table
    print("\n[SUMMARY TABLE]")
    print(tabulate(df, headers='keys', tablefmt='fancy_grid', showindex=False))

    # 5. Key Insights for presentation
    print("\n[RESEARCH INSIGHTS]")
    if onnx_res and train_res:
        speedup = 0 # Placeholder if no benchmark for baseline latency was saved in training_metrics.json (it wasn't in ms/sample)
        print(f"  ● ONNX optimization reduced model size to {onnx_res['size_mb']} MB.")
    if tflite_res:
        print(f"  ● TFLite quantization further reduced model size to {tflite_res['size_mb']} MB.")
    if distill_res:
        print(f"  ● Knowledge Distillation achieved {distill_res['accuracy']*100:.1f}% accuracy with a tiny MLP student.")

    return df

if __name__ == "__main__":
    compare_all()
