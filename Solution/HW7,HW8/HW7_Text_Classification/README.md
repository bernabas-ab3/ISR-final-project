# HW7 Text Classification

This folder contains a cleaned text classification pipeline for email spam detection.

## Structure

- `data/` — put the raw spam dataset here (e.g. TREC 2007 files and index mapping)
- `outputs/` — generated models and reports go here
- `src/` — processing, feature extraction, and classifier code

## Run

1. Prepare the dataset:
   ```bash
   python HW7_Text_Classification/src/main.py --prepare
   ```
2. Train and evaluate the classifier:
   ```bash
   python HW7_Text_Classification/src/main.py --train
   ```

## Notes

The new code preserves the original pipeline intent: email parsing, label extraction, feature generation, and logistic regression classification.
