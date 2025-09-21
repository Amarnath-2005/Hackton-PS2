# src/train.py

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight
from tqdm import tqdm
import os
import sys
import numpy as np

sys.path.append('/content/drive/MyDrive/draft3')

from src import config
from src.dataset import RelevanceDataset
from src.model import create_lora_model

def train_one_epoch(model, data_loader, loss_fn, optimizer, device, scheduler, accumulation_steps):
    model.train()
    total_loss = 0
    progress_bar = tqdm(data_loader, desc="Training", leave=True)

    for i, batch in enumerate(progress_bar):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        # LoRA model output is a tuple, the logits are the first element
        loss = loss_fn(outputs[0], labels)
        
        loss = loss / accumulation_steps
        loss.backward()

        if (i + 1) % accumulation_steps == 0:
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
        
        total_loss += loss.item() * accumulation_steps
        progress_bar.set_postfix({'loss': f'{total_loss / (i + 1):.4f}'})

    return total_loss / len(data_loader)

def evaluate(model, data_loader, device):
    model.eval()
    predictions = []
    actual_labels = []
    with torch.no_grad():
        for batch in tqdm(data_loader, desc="Evaluating"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            _, preds = torch.max(outputs[0], dim=1)
            predictions.extend(preds.cpu().numpy())
            actual_labels.extend(labels.cpu().numpy())
            
    if device == "cuda":
        torch.cuda.empty_cache()
    return f1_score(actual_labels, predictions, pos_label=1)

def run():
    print("--- Starting LoRA + Keyword Training Script ---")
    df = pd.read_csv(config.DATA_PATH)
    
    class_weights = compute_class_weight('balanced', classes=np.array(sorted(df['label'].unique())), y=df['label'])
    device = config.DEVICE
    class_weights = torch.tensor(class_weights, dtype=torch.float).to(device)
    
    df_train, df_val = train_test_split(df, test_size=0.1, random_state=42, stratify=df.label)
    
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)
    
    train_dataset = RelevanceDataset(df_train, tokenizer)
    val_dataset = RelevanceDataset(df_val, tokenizer)
    train_loader = DataLoader(train_dataset, batch_size=config.TRAIN_BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=config.VALID_BATCH_SIZE, num_workers=2)

    model = create_lora_model().to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights).to(device)
    
    total_steps = (len(train_loader) // config.GRADIENT_ACCUMULATION_STEPS) * config.EPOCHS
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=int(total_steps * 0.1), num_training_steps=total_steps)

    best_f1_score = 0
    optimizer.zero_grad()

    for epoch in range(config.EPOCHS):
        print(f"\n--- Epoch {epoch + 1}/{config.EPOCHS} ---")
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, device, scheduler, config.GRADIENT_ACCUMULATION_STEPS)
        
        f1 = evaluate(model, val_loader, device)
        print(f"Validation F1 Score: {f1:.4f}")

        if f1 > best_f1_score:
            best_f1_score = f1
            model.save_pretrained(config.MODEL_SAVE_PATH)
            print(f"✅ New best adapter saved with F1 Score: {best_f1_score:.4f} to {config.MODEL_SAVE_PATH}")

    print(f"\n--- Training Complete --- Best F1: {best_f1_score:.4f}")

if __name__ == "__main__":
    run()
