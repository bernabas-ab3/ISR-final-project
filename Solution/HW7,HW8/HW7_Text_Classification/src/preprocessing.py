from pathlib import Path
import re
import email
from bs4 import BeautifulSoup

URL_RE = re.compile(r'http[s]?://(?:[a-zA-Z0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F]{2}))+', re.I)


def clean_text(text: str) -> str:
    text = URL_RE.sub(' ', text)
    text = text.replace('\n', ' ').replace('\r', ' ')
    text = re.sub(r'[^A-Za-z0-9\s]', ' ', text)
    return ' '.join(text.split()).lower()


def parse_email_file(email_path: Path) -> str:
    with email_path.open('r', encoding='ISO-8859-1', errors='ignore') as f:
        message = email.message_from_file(f)

    subject = message.get('Subject') or ''
    plain_parts = []

    def walk_parts(part):
        if part.is_multipart():
            for sub in part.get_payload():
                walk_parts(sub)
            return

        content_type = part.get_content_type()
        payload = part.get_payload(decode=True)
        if not payload:
            return

        try:
            text = payload.decode(part.get_content_charset() or 'utf-8', errors='ignore')
        except Exception:
            text = str(payload)

        if content_type == 'text/plain':
            plain_parts.append(text)
        elif content_type == 'text/html':
            plain_parts.append(BeautifulSoup(text, 'html.parser').get_text())

    walk_parts(message)
    raw_text = subject + ' ' + ' '.join(plain_parts)
    return clean_text(raw_text)


def load_label_index(index_path: Path) -> dict[str, str]:
    label_map: dict[str, str] = {}
    with index_path.open('r', encoding='utf-8', errors='ignore') as index_file:
        for line in index_file:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            label = parts[0].lower()
            file_id = parts[1].rsplit('.', 1)[-1]
            label_map[file_id] = label
    return label_map


def collect_email_texts(email_dir: Path, index_path: Path) -> tuple[list[str], list[str], list[str]]:
    label_map = load_label_index(index_path)
    texts = []
    labels = []
    email_ids = []

    for email_file in sorted(email_dir.iterdir()):
        if not email_file.is_file() or email_file.name.startswith('.'):
            continue
        email_id = email_file.stem.split('.')[-1]
        label = label_map.get(email_id)
        if label is None:
            continue

        text = parse_email_file(email_file)
        if not text:
            continue

        texts.append(text)
        labels.append(label)
        email_ids.append(email_id)

    return texts, labels, email_ids
