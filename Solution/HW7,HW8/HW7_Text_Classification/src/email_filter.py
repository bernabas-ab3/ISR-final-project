import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from preprocessing import collect_email_texts


def prepare_dataset(email_dir: Path, index_file: Path, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    texts, labels, email_ids = collect_email_texts(email_dir, index_file)

    for text, label, email_id in zip(texts, labels, email_ids):
        output_path = output_dir / f'{email_id}.txt'
        output_path.write_text(f'<EMAILID>{email_id}</EMAILID>\n<TEXT>{text}</TEXT>\n<LABEL>{label}</LABEL>', encoding='utf-8')

    return len(texts)
