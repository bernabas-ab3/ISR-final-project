from pathlib import Path


def normalize_tags(directory: Path):
    for path in sorted(directory.glob('*.txt')):
        text = path.read_text(encoding='utf-8')
        if '<EMAILID>' in text and '<LABEL>' in text:
            continue

        lines = text.splitlines()
        if not lines:
            continue

        email_id = path.stem
        label = 'unknown'
        body = '\n'.join(lines)
        if 'spam' in body.lower():
            label = 'spam'
        elif 'ham' in body.lower():
            label = 'ham'

        path.write_text(f'<EMAILID>{email_id}</EMAILID>\n<TEXT>{body}</TEXT>\n<LABEL>{label}</LABEL>', encoding='utf-8')
