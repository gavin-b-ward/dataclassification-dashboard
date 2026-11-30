"""Persist explicit, independently authored window reviews beside observation labels."""
import csv
from datetime import datetime, timezone
from pathlib import Path

from review.storage import atomic_text, csv_text, locked
from review.window_manifest import IDENTITY_FIELDS, SCHEMA, TARGETS

FILENAME = 'window_reviews.csv'
COLUMNS = ('schema_version', *IDENTITY_FIELDS, 'review_status', 'label_source',
           'label', 'reason', 'reviewer_notes', 'reviewer', 'reviewed_at_utc')


def window_identity(window):
    return tuple(str(window[field]) for field in IDENTITY_FIELDS)


def load_reviews(root):
    path = Path(root) / 'data/review' / FILENAME
    if not path.exists():
        return {}
    with path.open(newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream, strict=True)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError('Invalid local window-review CSV header')
        reviews = {}
        for row in reader:
            if (None in row or None in row.values() or row['schema_version'] != SCHEMA
                    or row['review_status'] != 'reviewed' or row['label_source'] != 'human'
                    or row['label'] not in TARGETS or not row['reviewer'].strip()):
                raise ValueError('Invalid local window-review CSV row')
            independent = reviews.setdefault(window_identity(row), {})
            key = row['reviewer'].casefold()
            if key in independent:
                raise ValueError(f'Duplicate local review for {row["window_id"]} by {row["reviewer"]}')
            independent[key] = row
        return reviews


def save_review(root, window, label, *, reviewer, reason, notes, expected_timestamp):
    reviewer, reason, notes = reviewer.strip(), reason.strip(), notes.strip()
    if label not in TARGETS or not reviewer or not (reason or notes):
        raise ValueError('Choose a label and enter a reviewer name and a reason or notes.')
    identity = window_identity(window)
    row = dict(zip(IDENTITY_FIELDS, identity, strict=True), schema_version=SCHEMA,
               review_status='reviewed', label_source='human', label=label, reason=reason,
               reviewer_notes=notes, reviewer=reviewer, reviewed_at_utc=datetime.now(timezone.utc).isoformat())
    with locked(root) as directory:
        reviews = load_reviews(root)
        independent = reviews.setdefault(identity, {})
        existing_timestamp = independent.get(reviewer.casefold(), {}).get('reviewed_at_utc')
        if existing_timestamp != expected_timestamp:
            raise ValueError('This review changed in another session. Reopen the window before saving.')
        independent[reviewer.casefold()] = row
        atomic_text(directory / FILENAME, csv_text(
            (reviews[key][name] for key in sorted(reviews) for name in sorted(reviews[key])), COLUMNS))
    return row


def export_reviews(reviews, windows):
    identities = {window_identity(window) for window in windows}
    return csv_text((row for key in sorted(identities)
                     for _, row in sorted(reviews.get(key, {}).items())), COLUMNS)
