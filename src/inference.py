# src/inference.py

import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftModel
from torch.utils.data import DataLoader
from tqdm import tqdm
import sys
import yake

sys.path.append('/content/drive/MyDrive/draft3')

from src import config

class InferenceDataset(torch.utils.data.Dataset):
    def __init__(self, df, tokenizer):
        self.df = df
        self.tokenizer = tokenizer
        self.max_len = config.MAX_LEN
        self.keyword_extractors = {}

    def get_keyword_extractor(self, lang_code):
        if lang_code not in self.keyword_extractors:
            self.keyword_extractors[lang_code] = yake.KeywordExtractor(
                lan=lang_code, n=1, dedupLim=0.9, top=1, features=None
            )
        return self.keyword_extractors[lang_code]

    def __len__(self):
        return len(self.df)

    def __getitem__(self, item):
        row = self.df.iloc[item]
        query = str(row['origin_query'])
        cate_path = str(row['category_path'])
        language = row['language']

        try:
            kw_extractor = self.get_keyword_extractor(language)
            keywords = kw_extractor.extract_keywords(query)
            keyword = keywords[0][0] if keywords else query
        except:
            keyword = query
        
        text = f"{keyword} [SEP] {query} [SEP] {cate_path}"
        
        inputs = self.tokenizer.encode_plus(
            text, add_special_tokens=True, max_length=self.max_len, padding='max_length',
            truncation=True, return_token_type_ids=False, return_attention_mask=True,
            return_tensors='pt'
        )
        return {
            'input_ids': inputs['input_ids'].flatten(),
            'attention_mask': inputs['attention_mask'].flatten()
        }

def get_predictions(df):
    device = config.DEVICE
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)
    
    base_model = AutoModelForSequenceClassification.from_pretrained(
        config.MODEL_NAME, num_labels=2,
        # Add these for stability with large models on some GPUs
        torch_dtype=torch.float16,
        device_map="auto"
    )

    model = PeftModel.from_pretrained(base_model, config.MODEL_SAVE_PATH)
    model.eval()

    dataset = InferenceDataset(df, tokenizer)
    loader = DataLoader(dataset, batch_size=config.VALID_BATCH_SIZE, shuffle=False)
    
    predictions = []
    
    with torch.no_grad():
        for batch in tqdm(loader, desc="Running Predictions"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            _, preds = torch.max(outputs.logits, dim=1)
            predictions.extend(preds.cpu().numpy())
            
    return predictions
