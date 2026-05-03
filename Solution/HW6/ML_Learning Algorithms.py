from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


HW6_DIR = Path(__file__).resolve().parent
FEATURE_MATRIX = HW6_DIR / "staticFeatureMatrix.csv"
OUTPUT_RUN = HW6_DIR / "trainingperformance.txt"
SUMMARY_FILE = HW6_DIR / "ml_training_summary.txt"

FEATURE_COLUMNS = [
    "TF-IDF",
    "Okapi TF",
    "BM25",
    "Laplace",
    "Jelinek-Mercer",
]


def create_ranked_output(frame: pd.DataFrame, predictions) -> int:
    rows_by_query: dict[str, list[tuple[str, float]]] = defaultdict(list)

    for qid_docid, score in zip(frame["QID-DocID"], predictions):
        query_id, doc_id = str(qid_docid).split("-", 1)
        rows_by_query[query_id].append((doc_id, float(score)))

    line_count = 0
    with OUTPUT_RUN.open("w", encoding="utf-8") as f:
        for query_id in sorted(rows_by_query, key=int):
            ranked = sorted(
                rows_by_query[query_id],
                key=lambda item: (-item[1], int(item[0])),
            )
            for rank, (doc_id, score) in enumerate(ranked, start=1):
                f.write(f"{query_id} Q0 {doc_id} {rank} {score:.8f} Exp\n")
                line_count += 1
    return line_count


def train_and_predict() -> tuple[pd.DataFrame, list[float], dict[str, float], int]:
    frame = pd.read_csv(FEATURE_MATRIX)
    x = frame[FEATURE_COLUMNS].astype(float).values
    y = frame["Label"].astype(float).values

    predictions = [0.0] * len(frame)
    kfold = KFold(n_splits=5, shuffle=True, random_state=42)
    coefficients = [0.0] * len(FEATURE_COLUMNS)

    for train_index, test_index in kfold.split(x):
        model = make_pipeline(StandardScaler(), LinearRegression())
        model.fit(x[train_index], y[train_index])
        fold_predictions = model.predict(x[test_index])
        for row_index, prediction in zip(test_index, fold_predictions):
            predictions[row_index] = float(prediction)

        regression = model.named_steps["linearregression"]
        for i, coef in enumerate(regression.coef_):
            coefficients[i] += float(coef)

    coefficients = [coef / 5.0 for coef in coefficients]
    coefficient_map = dict(zip(FEATURE_COLUMNS, coefficients))
    line_count = create_ranked_output(frame, predictions)
    return frame, predictions, coefficient_map, line_count


def write_summary(
    frame: pd.DataFrame,
    predictions: list[float],
    coefficients: dict[str, float],
    line_count: int,
) -> None:
    positives = int(frame["Label"].sum())
    negatives = int(len(frame) - positives)
    mean_prediction = sum(predictions) / len(predictions)

    with SUMMARY_FILE.open("w", encoding="utf-8") as f:
        f.write("HW6 Machine Learning Summary\n")
        f.write("============================\n\n")
        f.write(f"Feature rows: {len(frame)}\n")
        f.write(f"Relevant labels: {positives}\n")
        f.write(f"Non-relevant labels: {negatives}\n")
        f.write(f"Output run rows: {line_count}\n")
        f.write(f"Mean predicted score: {mean_prediction:.8f}\n\n")
        f.write("Average fold coefficients:\n")
        for feature, coefficient in coefficients.items():
            f.write(f"{feature}: {coefficient:.8f}\n")


def main() -> None:
    frame, predictions, coefficients, line_count = train_and_predict()
    write_summary(frame, predictions, coefficients, line_count)
    print(f"Created {OUTPUT_RUN} with {line_count} rows")
    print(f"Wrote {SUMMARY_FILE}")


if __name__ == "__main__":
    main()
