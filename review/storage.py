"""Atomic label upserts and reproducible feature/label joins for a local reviewer."""
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import io
import json
from pathlib import Path
import tempfile

LABEL_SCHEMA = 'research-usability-v1'
LABELS = ('usable', 'not-usable', 'needs-review')
ERROR_TYPES = ('Missing data', 'Flatline / zeros', 'Corruption / nonfinite samples',
               'Abrupt discontinuity', 'Interference', 'Weak / absent desired signal',
               'Nearly constant amplitude', 'Other')
LABEL_COLUMNS = ['observation_id', 'feature_version', 'feature_sha256', 'plot_version',
                 'label', 'error_types', 'notes', 'reviewer', 'reviewed_at', 'day_review_confirmed',
                 'label_schema', 'label_source']
META_COLUMNS = ['observation_id', 'station', 'station_pk', 'start', 'end', 'frequency',
                'instrument_type', 'feature_version', 'analysis_status', 'feature_sha256']


def feature_hash(record):
    return hashlib.sha256(json.dumps(record, sort_keys=True, allow_nan=False).encode()).hexdigest()


def csv_text(rows, columns):
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def atomic_text(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False, newline='') as stream:
        temp = Path(stream.name)
        try:
            stream.write(content)
            stream.flush()
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    temp.replace(path)


@contextmanager
def locked(root):
    directory = Path(root) / 'data/review'
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.labels.lock').open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        try:
            yield directory
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def load_labels(root):
    path = Path(root) / 'data/review/labels.csv'
    if not path.exists():
        return {}
    with path.open(newline='') as stream:
        return {int(row['observation_id']): row for row in csv.DictReader(stream)}


def upsert_label(root, record, label, *, reviewer='', error_types=(), notes='',
                 day_review_confirmed=False, plot_version='', label_source='human'):
    if label not in LABELS:
        raise ValueError('Unknown label')
    if record.get('status') not in ('ok', 'partial') or not record.get('features'):
        raise ValueError('Prepare readable features before labeling')
    if any(category not in ERROR_TYPES for category in error_types):
        raise ValueError('Unknown error category')
    if label == 'usable' and not day_review_confirmed:
        raise ValueError('Usable requires confirmation that overall research usability was assessed')
    identifier = int(record['observation']['id'])
    row = dict(observation_id=identifier, feature_version=record['analyzer_version'],
               feature_sha256=feature_hash(record), plot_version=plot_version,
               label=label, error_types=json.dumps(list(error_types)),
               notes=notes, reviewer=reviewer, reviewed_at=datetime.now(timezone.utc).isoformat(),
               day_review_confirmed=str(bool(day_review_confirmed)).lower(),
               label_schema=LABEL_SCHEMA, label_source=label_source)
    with locked(root) as directory:
        labels = load_labels(root)
        labels[identifier] = row
        atomic_text(directory / 'labels.csv', csv_text(
            [labels[key] for key in sorted(labels)], LABEL_COLUMNS))
    return row


def export_tables(root):
    """Join explicit usability labels; minor defects and partial reads are not automatic failures."""
    root = Path(root)
    with locked(root) as directory:
        labels = load_labels(root)
        records = {}
        # A new analyzer version must not silently reuse the old label binding.
        from scripts.sqa import VERSION
        for path in sorted((root / 'data/features' / VERSION).glob('*/observations/*.json')):
            record = json.loads(path.read_text())
            if record.get('analyzer_version') != VERSION or record.get('status') not in ('ok', 'partial'):
                continue
            records[int(record['observation']['id'])] = record
        feature_rows, training_rows = [], []
        feature_columns = sorted({f'feature__{key}' for record in records.values() for key in record['features']})
        for identifier, record in sorted(records.items()):
            metadata = record['observation']
            digest = feature_hash(record)
            row = {key: metadata.get(key, '') for key in META_COLUMNS if key in metadata}
            row.update(observation_id=identifier, feature_version=record['analyzer_version'],
                       analysis_status=record['status'], feature_sha256=digest)
            row.update({f'feature__{key}': value for key, value in record['features'].items()})
            feature_rows.append(row)
            label = labels.get(identifier)
            if (label and label['label'] in ('usable', 'not-usable')
                    and label.get('label_schema') == LABEL_SCHEMA
                    and (label['label'] != 'usable' or label.get('day_review_confirmed') == 'true')
                    and label['feature_sha256'] == digest
                    and label['feature_version'] == record['analyzer_version']):
                training_rows.append({**row, **{key: label.get(key, '') for key in
                                               ('label', 'error_types', 'notes', 'reviewer', 'reviewed_at',
                                                'label_schema', 'label_source')},
                                      'target_usable': int(label['label'] == 'usable')})
        columns = META_COLUMNS + feature_columns
        atomic_text(directory / 'features.csv', csv_text(feature_rows, columns))
        atomic_text(directory / 'training_dataset.csv', csv_text(training_rows, columns +
                    ['label', 'target_usable', 'error_types', 'notes', 'reviewer', 'reviewed_at',
                     'label_schema', 'label_source']))
    return len(feature_rows), len(training_rows)
