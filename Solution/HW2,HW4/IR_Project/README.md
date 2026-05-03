# Cranfield Information Retrieval Project

This folder contains a clean Cranfield-only retrieval pipeline. It uses a pure-Python inverted index and the Python 3.11+ standard library only.

## Structure

```text
IR_Project/
  main.py
  requirements.txt
  README.md
  cranfield_ir/
    __init__.py
    parser.py
    preprocessing.py
    indexer.py
    retrieval.py
    evaluation.py
    pipeline.py
```

## Dataset

Default expected location:

```powershell
data\cranfield\
```

Required files:

- `cran.all.1400.xml`
- `cran.qry.xml`
- `cranqrel.trec.txt`

If `data\cranfield` does not exist, the runner falls back to `cranfield-trec-dataset-main`.

## Run

From the repository root:

```powershell
python IR_Project\main.py
```

Run a single model:

```powershell
python IR_Project\main.py --model bm25 --top-k 100
```

Use an explicit dataset or output directory:

```powershell
python IR_Project\main.py --data-dir data\cranfield --output-dir outputs
```

The system writes TREC-style rankings:

```text
query_id Q0 doc_id rank score system_name
```

Metrics files include Precision@5, Precision@10, Precision@20, Recall, Average Precision, and MAP.
