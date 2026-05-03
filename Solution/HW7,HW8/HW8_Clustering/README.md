# HW8 Clustering

This folder contains a cleaned clustering system built around the Cranfield dataset.

## Structure

- `data/` — (not used - data comes from Cranfield_IR_System folder)
- `outputs/` — generated topic and cluster results
- `src/` — vectorization, clustering, and evaluation code

## Run

```bash
python HW8_Clustering/src/main.py --lda
python HW8_Clustering/src/main.py --kmeans
```

The program uses the Cranfield dataset from the Cranfield_IR_System folder.
