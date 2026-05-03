import sys
from pathlib import Path
import argparse

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from feature_matrix import build_count_features
from classifier import cross_validate, train_logistic_regression
from email_filter import prepare_dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / 'data' / 'trec07p' / 'data'
DEFAULT_INDEX_FILE = PROJECT_ROOT / 'data' / 'trec07p' / 'full' / 'index'
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / 'outputs'


def main() -> None:
    parser = argparse.ArgumentParser(description='HW7 Text Classification pipeline')
    parser.add_argument('--prepare', action='store_true', help='Prepare normalized email files from raw dataset')
    parser.add_argument('--train', action='store_true', help='Train and evaluate the classifier')
    parser.add_argument('--email-dir', type=Path, default=DEFAULT_DATA_DIR, help='Directory containing raw email files')
    parser.add_argument('--index-file', type=Path, default=DEFAULT_INDEX_FILE, help='Label index file for the email dataset')
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR, help='Directory to write outputs')
    args = parser.parse_args()

    if not args.prepare and not args.train:
        parser.print_help()
        return

    if args.prepare:
        if not args.email_dir.exists() or not args.index_file.exists():
            print('Dataset not found. Place TREC spam files under:')
            print(f'  {args.email_dir}')
            print(f'  {args.index_file}')
            return
        count = prepare_dataset(args.email_dir, args.index_file, args.output_dir)
        print(f'Prepared {count} cleaned email files in {args.output_dir}')

    if args.train:
        cleaned_dir = args.output_dir
        if not cleaned_dir.exists():
            print('No cleaned email data found. Run --prepare first.')
            return

        texts = []
        labels = []
        for file_path in sorted(cleaned_dir.glob('*.txt')):
            raw = file_path.read_text(encoding='utf-8')
            parts = {line.split('>', 1)[0].replace('<', '').lower(): line.split('>', 1)[1].rsplit('<', 1)[0]
                     for line in raw.splitlines() if '<' in line and '>' in line}
            if 'text' in parts and 'label' in parts:
                texts.append(parts['text'])
                labels.append(parts['label'])

        if not texts:
            print('No labeled text documents were found in outputs. Run --prepare first.')
            return

        feature_matrix, vectorizer = build_count_features(texts)
        mean_score, std_score = cross_validate(feature_matrix, labels)
        print(f'Cross-validation accuracy: {mean_score:.4f} ± {std_score:.4f}')

        model, encoder = train_logistic_regression(feature_matrix, labels)
        model_path = args.output_dir / 'logistic_model.pkl'
        try:
            import joblib
            joblib.dump({'model': model, 'encoder': encoder, 'vectorizer': vectorizer}, model_path)
            print(f'Model saved to {model_path}')
        except ImportError:
            print('joblib is not installed, model not saved. Install joblib to persist the trained model.')


if __name__ == '__main__':
    main()
