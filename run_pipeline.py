"""
run_pipeline.py — Master Orchestrator for LLM Efficiency Pipeline
================================================================
Single entry point to run the entire performance and optimization workflow.
"""

import sys
import argparse
import time
from train_model import train
from prune_model import prune_and_evaluate
from distill_model import distill
from export_onnx import export_to_onnx
from export_tflite import export_to_tflite
from compare_results import compare_all

def main():
    parser = argparse.ArgumentParser(description="LLM Efficiency Deployment Pipeline")
    parser.add_argument("--skip-train", action="store_true", help="Skip the baseline training stage")
    parser.add_argument("--skip-prune", action="store_true", help="Skip model pruning")
    parser.add_argument("--skip-distill", action="store_true", help="Skip knowledge distillation")
    parser.add_argument("--skip-onnx", action="store_true", help="Skip ONNX export and benchmarking")
    parser.add_argument("--skip-tflite", action="store_true", help="Skip TFLite export and benchmarking")
    args = parser.parse_args()

    print("\n" + "#"*60)
    print("  EFFICIENT LLM DEPLOYMENT PIPELINE — Orchestrator")
    print("#"*60 + "\n")

    start_time = time.time()

    # 1. Training (Baseline)
    if not args.skip_train:
        train()
    else:
        print("\n  >> Skipping Training stage.")

    # 2. Pruning
    if not args.skip_prune:
        prune_and_evaluate()
    else:
        print("\n  >> Skipping Pruning stage.")

    # 3. Distillation
    if not args.skip_distill:
        distill()
    else:
        print("\n  >> Skipping Distillation stage.")

    # 4. ONNX Optimization
    if not args.skip_onnx:
        export_to_onnx()
    else:
        print("\n  >> Skipping ONNX Optimization stage.")

    # 5. TFLite Deployment
    if not args.skip_tflite:
        export_to_tflite()
    else:
        print("\n  >> Skipping TFLite Deployment stage.")

    # 6. Final Comparison
    compare_all()

    end_time = time.time()
    total_duration = end_time - start_time
    
    print("\n" + "="*60)
    print(f"  PIPELINE COMPLETED SUCCESSFULLY in {total_duration/60:.2f} minutes.")
    print("="*60 + "\n")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n[CRITICAL ERROR] Pipeline failed: {e}")
        sys.exit(1)
