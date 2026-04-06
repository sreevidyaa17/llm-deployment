"""
export_onnx.py — Export to ONNX and Inference Benchmarking
==========================================================
Covers:
  - Exporting PyTorch DistilBERT to ONNX format
  - Loading and running inference with ONNX Runtime
  - Measuring latency and accuracy for the ONNX model
"""

import os
import time
import json
import torch
import numpy as np
import onnxruntime as ort
from transformers import DistilBertForSequenceClassification, DistilBertTokenizerFast
from datasets import load_from_disk
from sklearn.metrics import accuracy_score, f1_score
import config

def export_to_onnx():
    print("\n" + "="*60)
    print("  STAGE 4: ONNX EXPORT — Model Optimization for Inference")
    print("="*60)

    # 1. Load trained model
    print(f"\n[1/4] Loading fine-tuned model from {config.MODEL_SAVE_PATH}...")
    if not os.path.exists(config.MODEL_SAVE_PATH):
        print("  Error: Model not found. Run train_model.py first.")
        return
    model = DistilBertForSequenceClassification.from_pretrained(config.MODEL_SAVE_PATH)
    model.config.return_dict = False # Important for simple ONNX export
    model.eval()

    # 2. Export to ONNX
    # Wrap for ONNX
    class ONNXWrapper(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model
        def forward(self, input_ids, attention_mask):
            return self.model(input_ids, attention_mask=attention_mask, return_dict=False)[0]

    wrapped_model = ONNXWrapper(model)
    wrapped_model.eval()

    # Define dummy inputs for ONNX export
    dummy_input = torch.ones(1, config.MAX_SEQ_LENGTH, dtype=torch.long)
    dummy_mask = torch.ones(1, config.MAX_SEQ_LENGTH, dtype=torch.long)

    print(f"  ⟳ Running torch.onnx.export (opset 14)...")
    torch.onnx.export(
        wrapped_model,
        (dummy_input, dummy_mask),
        config.ONNX_MODEL_PATH,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=['input_ids', 'attention_mask'],
        output_names=['logits'],
        dynamic_axes={
            'input_ids': {0: 'batch_size'},
            'attention_mask': {0: 'batch_size'},
            'logits': {0: 'batch_size'}
        }
    )
    print(f"  ✔ ONNX model saved → {config.ONNX_MODEL_PATH}")

    # 3. Create ORT Session
    print(f"\n[3/4] Benchmarking ONNX model...")
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(config.ONNX_MODEL_PATH, sess_options, providers=['CPUExecutionProvider'])

    # 4. Benchmarking
    cache_path = os.path.join(config.CACHE_DIR, "tokenized_imdb")
    tokenized = load_from_disk(cache_path)
    eval_ds = tokenized["test"].shuffle(seed=config.SEED).select(range(config.EVAL_SUBSET_SIZE))

    all_preds = []
    latencies = []
    labels = eval_ds["labels"]

    for i in range(len(eval_ds)):
        input_ids = eval_ds["input_ids"][i].unsqueeze(0).numpy()
        attention_mask = eval_ds["attention_mask"][i].unsqueeze(0).numpy()
        
        start_time = time.time()
        ort_inputs = {
            'input_ids': input_ids,
            'attention_mask': attention_mask
        }
        ort_outs = session.run(None, ort_inputs)
        end_time = time.time()
        
        latencies.append((end_time - start_time) * 1000)
        logits = ort_outs[0]
        preds = np.argmax(logits, axis=1)
        all_preds.append(preds[0])

    acc = accuracy_score(labels, all_preds)
    f1 = f1_score(labels, all_preds, average="weighted")
    avg_latency = np.mean(latencies)
    model_size = os.path.getsize(config.ONNX_MODEL_PATH) / (1024 * 1024)

    results = {
        "accuracy": round(acc, 4),
        "f1": round(f1, 4),
        "latency_ms": round(avg_latency, 2),
        "size_mb": round(model_size, 2)
    }

    with open(config.ONNX_RESULTS_FILE, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  ✔ ONNX results saved → {config.ONNX_RESULTS_FILE}")
    
    print("\n" + "─"*40)
    print(f"  ONNX Accuracy   : {results['accuracy']:.4f}")
    print(f"  ONNX Latency    : {results['latency_ms']} ms/sample")
    print(f"  ONNX Size       : {results['size_mb']} MB")
    print("─"*40)

    return results

if __name__ == "__main__":
    export_to_onnx()