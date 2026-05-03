from __future__ import annotations

import argparse
from pathlib import Path

from cranfield_ir.pipeline import DEFAULT_MODELS, default_data_dir, run_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Cranfield retrieval with a pure-Python inverted index.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=default_data_dir(),
        help="Directory containing Cranfield XML and qrels files.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"), help="Directory for results and metrics.")
    parser.add_argument("--model", choices=DEFAULT_MODELS + ("all",), default="all", help="Retrieval model to run.")
    parser.add_argument("--top-k", type=int, default=100, help="Number of ranked documents to save per query.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    models = DEFAULT_MODELS if args.model == "all" else (args.model,)
    run_pipeline(args.data_dir, args.output_dir, models, args.top_k)


if __name__ == "__main__":
    main()
