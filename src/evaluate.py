"""
evaluate.py

Evaluates the fine-tuned XLM-RoBERTa model on data/test.csv.
Reports:
  - Overall accuracy, precision, recall, F1 (macro and per-class)
  - Confusion matrix
  - Separate metrics for Arabic vs English comments
  - Sample correct predictions, false positives, and false negatives
Saves the full classification report to results/evaluation_report.txt.
"""
