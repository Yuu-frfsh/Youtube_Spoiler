"""
preprocess.py

Loads data/dataset.csv and prepares it for model training.
Steps:
  - Drops low-confidence labels
  - Balances spoiler vs not_spoiler classes via undersampling
  - Cleans comment text (strips URLs, HTML entities, extra whitespace)
  - Constructs XLM-RoBERTa input: comment + " [SEP] " + summary
  - Tokenizes with xlm-roberta-base tokenizer (max 512 tokens)
  - Splits into train (80%) / val (10%) / test (10%)
  - Saves splits to data/train.csv, data/val.csv, data/test.csv
  - Prints dataset statistics
"""
