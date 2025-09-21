# src/model.py

from transformers import AutoModelForSequenceClassification
from peft import get_peft_model, LoraConfig, TaskType
from src import config

def create_lora_model(n_classes=2):
    """
    Creates a PEFT model with LoRA for Sequence Classification.
    """
    # 1. Load the base pre-trained model
    model = AutoModelForSequenceClassification.from_pretrained(
        config.MODEL_NAME,
        num_labels=n_classes,
        return_dict=False
    )
    
    # 2. Define the LoRA configuration
    peft_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=config.LORA_R,
        lora_alpha=config.LORA_ALPHA,
        lora_dropout=config.LORA_DROPOUT,
        target_modules=config.LORA_TARGET_MODULES
    )

    # 3. Wrap the base model with the PEFT config
    model = get_peft_model(model, peft_config)
    
    # Print the number of trainable parameters
    model.print_trainable_parameters()
    
    return model
