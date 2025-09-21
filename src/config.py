# src/config.py

import torch

# -- Project Paths (Updated for Colab) --
PROJECT_ROOT = "/content/drive/MyDrive/draft3"
DATA_PATH = f"{PROJECT_ROOT}/data/train.csv"
MODEL_SAVE_PATH = f"{PROJECT_ROOT}/saved_adapters/best_lora_adapter"

# -- Model Configuration (Upgraded based on the paper) --
MODEL_NAME = "xlm-roberta-large"

# -- LoRA Configuration --
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
# Modules to apply LoRA to for RoBERTa models
LORA_TARGET_MODULES = ["query", "key", "value"]

# -- Training Configuration --
TRAIN_BATCH_SIZE = 16 # Reduced for the larger model's memory footprint
VALID_BATCH_SIZE = 32
EPOCHS = 4 # The paper suggests 4-5 epochs can be beneficial
LEARNING_RATE = 1e-4 # Higher learning rate for PEFT methods
GRADIENT_ACCUMULATION_STEPS = 4 # Effective batch size = 16 * 4 = 64

# -- Tokenizer Configuration --
MAX_LEN = 256 # Increased sequence length

# -- Device Configuration --
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
