"""
distill_model.py — Knowledge Distillation for LLM Efficiency Pipeline
=====================================================================
Covers:
  - Teacher: Fine-tuned DistilBERT
  - Student: Simple 2-layer MLP (Classifier on CLS token)
  - KD Loss (cross-entropy + KL divergence)
  - Performance measurement
"""

import os
import time
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import (
    DistilBertModel,
    DistilBertForSequenceClassification,
    DistilBertTokenizerFast,
)
from datasets import load_from_disk
from sklearn.metrics import accuracy_score, f1_score
import config

# ─────────────────────────────────────────────────────────────
# STUDENT MODEL DEFINITION
# ─────────────────────────────────────────────────────────────

class StudentModel(nn.Module):
    """
    Simple 2-layer MLP student classifier.
    It takes the CLS embedding from a fixed (frozen) DistilBERT backbone
    or just processes pre-calculated embeddings.
    For this demo, we'll use a frozen DistilBERT as the feature extractor
    to keep it "LLM-like" but very fast to train.
    """
    def __init__(self, input_dim=768, hidden_dim=256, num_labels=2):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, num_labels)
        
    def forward(self, x):
        # x is the [CLS] embedding from DistilBERT
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

# ─────────────────────────────────────────────────────────────
# LOSS FUNCTION
# ─────────────────────────────────────────────────────────────

def distillation_loss(student_logits, teacher_logits, labels, alpha=0.5, temperature=4.0):
    """
    Combined Cross-Entropy and KL-Divergence Loss.
    """
    # Standard CE Loss with hard labels
    ce_loss = F.cross_entropy(student_logits, labels)
    
    # KL Divergence with soft labels from Teacher
    soft_student = F.log_softmax(student_logits / temperature, dim=1)
    soft_teacher = F.softmax(teacher_logits / temperature, dim=1)
    kl_loss = F.kl_div(soft_student, soft_teacher, reduction='batchmean') * (temperature ** 2)
    
    return alpha * ce_loss + (1 - alpha) * kl_loss

# ─────────────────────────────────────────────────────────────
# MAIN DISTILLATION
# ─────────────────────────────────────────────────────────────

def distill():
    print("\n" + "="*60)
    print("  STAGE 3: DISTILLATION — Knowledge Distillation (Teacher → Student)")
    print("="*60)

    device = torch.device("cpu")

    # 1. Load Teacher
    print(f"\n[1/4] Loading teacher model from {config.MODEL_SAVE_PATH}...")
    teacher = DistilBertForSequenceClassification.from_pretrained(config.MODEL_SAVE_PATH).to(device)
    teacher.eval() # Teacher is always in eval mode

    # 2. Prepare Student & Dataset
    print(f"\n[2/4] Preparing student and dataset...")
    student = StudentModel().to(device)
    
    cache_path = os.path.join(config.CACHE_DIR, "tokenized_imdb")
    tokenized = load_from_disk(cache_path)
    train_ds = tokenized["train"].shuffle(seed=config.SEED).select(range(config.TRAIN_SUBSET_SIZE))
    eval_ds = tokenized["test"].shuffle(seed=config.SEED).select(range(config.EVAL_SUBSET_SIZE))

    # We need the backbone to get CLS tokens
    backbone = DistilBertModel.from_pretrained(config.BASE_MODEL_NAME).to(device)
    backbone.eval()

    # 3. Training Loop
    print(f"\n[3/4] Training student via distillation...")
    optimizer = torch.optim.AdamW(student.parameters(), lr=1e-3)
    
    # Simple data loader
    train_loader = DataLoader(train_ds, batch_size=config.KD_BATCH_SIZE)
    
    t_start = time.time()
    for epoch in range(config.KD_EPOCHS):
        total_loss = 0
        student.train()
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            
            with torch.no_grad():
                # Get Teacher logits
                t_outputs = teacher(input_ids, attention_mask=attention_mask)
                teacher_logits = t_outputs.logits
                
                # Get backbone embeddings (CLS)
                b_outputs = backbone(input_ids, attention_mask=attention_mask)
                cls_embeddings = b_outputs.last_hidden_state[:, 0, :]
            
            # Student forward
            student_logits = student(cls_embeddings)
            
            # Loss & Optimize
            loss = distillation_loss(student_logits, teacher_logits, labels, 
                                     alpha=config.KD_ALPHA, temperature=config.KD_TEMPERATURE)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        print(f"  Epoch {epoch+1}/{config.KD_EPOCHS} | Loss: {total_loss/len(train_loader):.4f}")

    t_end = time.time()

    # 4. Evaluation
    print(f"\n[4/4] Evaluating student...")
    student.eval()
    all_preds = []
    labels_list = eval_ds["labels"]
    
    eval_loader = DataLoader(eval_ds, batch_size=config.EVAL_BATCH_SIZE)
    with torch.no_grad():
        for batch in eval_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            
            b_outputs = backbone(input_ids, attention_mask=attention_mask)
            cls_embeddings = b_outputs.last_hidden_state[:, 0, :]
            
            student_logits = student(cls_embeddings)
            preds = torch.argmax(student_logits, dim=1).cpu().numpy()
            all_preds.extend(preds)

    acc = accuracy_score(labels_list, all_preds)
    f1 = f1_score(labels_list, all_preds, average="weighted")
    
    results = {
        "accuracy": round(acc, 4),
        "f1": round(f1, 4),
        "train_time_sec": round(t_end - t_start, 2),
        "epochs": config.KD_EPOCHS
    }
    
    # Save student state
    os.makedirs(config.STUDENT_MODEL_PATH, exist_ok=True)
    torch.save(student.state_dict(), os.path.join(config.STUDENT_MODEL_PATH, "student.pt"))
    
    # For simplicity, we won't save the full student model architecture here, just the config
    with open(config.DISTILLATION_RESULTS_FILE, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  ✔ Distillation results saved → {config.DISTILLATION_RESULTS_FILE}")

    return results

if __name__ == "__main__":
    distill()