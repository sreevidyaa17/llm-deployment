"""
test_inference.py — Interactive Test for Optimized Models
=========================================================
Simple script to test predictions and latency between ONNX and TFLite models.
"""

import os
import time
import torch
import numpy as np
import onnxruntime as ort
import tensorflow as tf
from transformers import DistilBertTokenizerFast
import config

def main():
    print("\n" + "="*60)
    print("  INTERACTIVE MODEL INFERENCE TEST")
    print("="*60)

    # 1. Load Tokenizer
    print("\n[1/3] Loading tokenizer...")
    tokenizer = DistilBertTokenizerFast.from_pretrained(config.BASE_MODEL_NAME)

    # 2. Load ONNX Model
    print("\n[2/3] Loading ONNX model...")
    if not os.path.exists(config.ONNX_MODEL_PATH):
        print(f"  Error: ONNX model not found at {config.ONNX_MODEL_PATH}")
        return
    onnx_session = ort.InferenceSession(config.ONNX_MODEL_PATH, providers=['CPUExecutionProvider'])

    # 3. Load TFLite Model
    print("\n[3/3] Loading TFLite model...")
    if not os.path.exists(config.TFLITE_MODEL_PATH):
        print(f"  Error: TFLite model not found at {config.TFLITE_MODEL_PATH}")
        return
    tflite_interpreter = tf.lite.Interpreter(model_path=config.TFLITE_MODEL_PATH)
    tflite_interpreter.allocate_tensors()
    tflite_input_details = tflite_interpreter.get_input_details()
    tflite_output_details = tflite_interpreter.get_output_details()

    print("\n" + "#"*60)
    print("  READY! Type your sentence to test performance (or 'quit' to exit).")
    print("#"*60)

    while True:
        text = input("\nEnter text: ").strip()
        if text.lower() == 'quit':
            break
        if not text:
            continue

        # Tokenize (using config.MAX_SEQ_LENGTH)
        inputs = tokenizer(text, return_tensors="np", padding="max_length", truncation=True, max_length=config.MAX_SEQ_LENGTH)
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]

        # --- ONNX INFERENCE ---
        start_time = time.time()
        ort_inputs = {
            'input_ids': input_ids,
            'attention_mask': attention_mask
        }
        onnx_outs = onnx_session.run(None, ort_inputs)
        onnx_latency = (time.time() - start_time) * 1000
        onnx_pred = np.argmax(onnx_outs[0], axis=1)[0]

        # --- TFLITE INFERENCE ---
        start_time = time.time()
        tflite_interpreter.set_tensor(tflite_input_details[0]['index'], input_ids.astype(np.int32))
        tflite_interpreter.set_tensor(tflite_input_details[1]['index'], attention_mask.astype(np.int32))
        tflite_interpreter.invoke()
        tflite_outs = tflite_interpreter.get_tensor(tflite_output_details[0]['index'])
        tflite_latency = (time.time() - start_time) * 1000
        tflite_pred = np.argmax(tflite_outs, axis=1)[0]

        # --- RESULTS ---
        label_map = {0: "NEGATIVE (Sentiment)", 1: "POSITIVE (Sentiment)"}
        
        print("\n[RESULT COMPARISON]")
        print(f"  ● Text      : '{text}'")
        print(f"  ● ONNX      : {label_map.get(onnx_pred)} (Latency: {onnx_latency:.2f} ms)")
        print(f"  ● TFLite    : {label_map.get(tflite_pred)} (Latency: {tflite_latency:.2f} ms)")
        print(f"  ● Speedup   : {onnx_latency/tflite_latency:.1f}x (TFLite vs ONNX)")

if __name__ == "__main__":
    main()
