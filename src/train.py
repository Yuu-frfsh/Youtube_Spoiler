"""
train.py

Fine-tunes XLM-RoBERTa (xlm-roberta-base) for binary spoiler classification.
Uses HuggingFace Trainer API with:
  - 3 epochs, batch size 16, learning rate 2e-5
  - AdamW optimizer with weight decay 0.01
  - Warmup over 10% of training steps
  - Best checkpoint saved based on validation F1
Saves the best model and tokenizer to models/spoiler_detector/.
"""
