"""
export_tflite.py — Export to TFLite and Inference Benchmarking
============================================================
Covers:
  - Converting the fine-tuned model to TFLite format
  - Note: This version uses TFDistilBert for a more direct TFLite conversion.
  - Measuring latency and size for the TFLite model
"""

import os
import time
import json
import numpy as np
import tensorflow as tf
from transformers import TFDistilBertForSequenceClassification, DistilBertTokenizerFast
from datasets import load_from_disk
from sklearn.metrics import accuracy_score, f1_score
import config

def export_to_tflite():
    print("\n" + "="*60)
    print("  STAGE 5: TFLITE EXPORT — Mobile/Edge Optimization")
    print("="*60)

    # 1. Load trained model into TF
    print(f"\n[1/4] Loading model into TensorFlow...")
    if not os.path.exists(config.MODEL_SAVE_PATH):
        print("  Error: PyTorch model not found. Run train_model.py first.")
        return
    
    # Load from the PyTorch checkpoint directly into TF
    tf_model = TFDistilBertForSequenceClassification.from_pretrained(config.MODEL_SAVE_PATH, from_pt=True)
    
    # 2. Convert to TFLite
    print(f"\n[2/4] Converting to TFLite format...")
    
    # Create a concrete function for the TFLite converter
    @tf.function(input_signature=[
        tf.TensorSpec(shape=[1, config.MAX_SEQ_LENGTH], dtype=tf.int32, name="input_ids"),
        tf.TensorSpec(shape=[1, config.MAX_SEQ_LENGTH], dtype=tf.int32, name="attention_mask")
    ])
    def serving_fn(input_ids, attention_mask):
        return tf_model(input_ids, attention_mask=attention_mask, training=False)

    converter = tf.lite.TFLiteConverter.from_concrete_functions([serving_fn.get_concrete_function()])
    converter.optimizations = [tf.lite.Optimize.DEFAULT] # Standard quantization
    tflite_model = converter.convert()

    with open(config.TFLITE_MODEL_PATH, "wb") as f:
        f.write(tflite_model)
    print(f"  ✔ TFLite model saved → {config.TFLITE_MODEL_PATH}")

    # 3. Benchmarking TFLite
    print(f"\n[3/4] Benchmarking TFLite model...")
    interpreter = tf.lite.Interpreter(model_path=config.TFLITE_MODEL_PATH)
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    cache_path = os.path.join(config.CACHE_DIR, "tokenized_imdb")
    tokenized = load_from_disk(cache_path)
    eval_ds = tokenized["test"].shuffle(seed=config.SEED).select(range(config.EVAL_SUBSET_SIZE))

    all_preds = []
    latencies = []
    labels = eval_ds["labels"]

    for i in range(len(eval_ds)):
        # Prepare inputs as int32 for TFLite
        input_ids = np.array(eval_ds["input_ids"][i].unsqueeze(0), dtype=np.int32)
        attention_mask = np.array(eval_ds["attention_mask"][i].unsqueeze(0), dtype=np.int32)
        
        start_time = time.time()
        interpreter.set_tensor(input_details[0]['index'], input_ids)
        interpreter.set_tensor(input_details[1]['index'], attention_mask)
        interpreter.invoke()
        output_data = interpreter.get_tensor(output_details[0]['index'])
        end_time = time.time()
        
        latencies.append((end_time - start_time) * 1000)
        preds = np.argmax(output_data, axis=1)
        all_preds.append(preds[0])

    acc = accuracy_score(labels, all_preds)
    f1 = f1_score(labels, all_preds, average="weighted")
    avg_latency = np.mean(latencies)
    model_size = os.path.getsize(config.TFLITE_MODEL_PATH) / (1024 * 1024)

    results = {
        "accuracy": round(acc, 4),
        "f1": round(f1, 4),
        "latency_ms": round(avg_latency, 2),
        "size_mb": round(model_size, 2)
    }

    with open(config.TFLITE_RESULTS_FILE, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  ✔ TFLite results saved → {config.TFLITE_RESULTS_FILE}")

    print("\n" + "─"*40)
    print(f"  TFLite Accuracy   : {results['accuracy']:.4f}")
    print(f"  TFLite Latency    : {results['latency_ms']} ms/sample")
    print(f"  TFLite Size       : {results['size_mb']} MB")
    print("─"*40)

    return results

if __name__ == "__main__":
    # Ensure TF doesn't grab all VRAM if running on a machine with GPU
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as e:
            print(e)
            
    export_to_tflite()