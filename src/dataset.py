# src/dataset.py

import torch
from torch.utils.data import Dataset
import yake
from src import config

class RelevanceDataset(Dataset):
    def __init__(self, df, tokenizer):
        self.df = df
        self.tokenizer = tokenizer
        self.max_len = config.MAX_LEN
        # Cache for keyword extractors to avoid re-initializing
        self.keyword_extractors = {}

    def __len__(self):
        return len(self.df)

    def get_keyword_extractor(self, lang_code):
        if lang_code not in self.keyword_extractors:
            self.keyword_extractors[lang_code] = yake.KeywordExtractor(
                lan=lang_code, n=1, dedupLim=0.9, top=1, features=None
            )
        return self.keyword_extractors[lang_code]

    def __getitem__(self, item):
        row = self.df.iloc[item]
        query = str(row['origin_query'])
        cate_path = str(row['category_path'])
        label = row['label']
        language = row['language']

        # --- Keyword Extraction Logic ---
        try:
            kw_extractor = self.get_keyword_extractor(language)
            keywords = kw_extractor.extract_keywords(query)
            # Use the first (and only) keyword if found, otherwise default to the full query
            keyword = keywords[0][0] if keywords else query
        except:
            # Fallback in case of any error with yake
            keyword = query
        
        # --- New Input Format ---
        text = f"{keyword} [SEP] {query} [SEP] {cate_path}"

        inputs = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_token_type_ids=False,
            return_attention_mask=True,
            return_tensors='pt'
        )

        return {
            'input_ids': inputs['input_ids'].flatten(),
            'attention_mask': inputs['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }
