"""Apply explicitly reviewed usability decisions, preserving the original labels."""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

from review.storage import (LABEL_COLUMNS, LABEL_SCHEMA, LABELS, atomic_text, csv_text,
                            feature_hash, load_labels, locked)


def apply_review(root, decisions):
    """Not an automatic classifier: decisions must include evidence and prior-row hashes."""
    root = Path(root)
    with locked(root) as directory:
        labels = load_labels(root)
        if labels and all(row.get('label_schema') == LABEL_SCHEMA for row in labels.values()):
            return None  # Already migrated; never overwrite subsequent human edits.
        if set(labels) != {int(row['observation_id']) for row in decisions}:
            raise ValueError('Labels changed since review; refresh the audit before applying it')
        changes = []
        now = datetime.now(timezone.utc)
        stamp = now.strftime('%Y%m%dT%H%M%S%fZ')
        for decision in decisions:
            identifier = int(decision['observation_id'])
            before = labels[identifier]
            if feature_hash(before) != decision['expected_label_sha256']:
                raise ValueError(f'Label #{identifier} changed since review; refusing to overwrite it')
            label = decision['label']
            if label not in LABELS or not decision.get('reason'):
                raise ValueError('Every decision requires a valid usability label and a reason')
            prior_notes = before.get('notes', '').rstrip()
            note = '[Research usability review] ' + decision['reason']
            after = {**before, 'label': label, 'label_schema': LABEL_SCHEMA,
                     'label_source': decision['label_source'],
                     'notes': prior_notes + ('\n' if prior_notes else '') + note,
                     'error_types': json.dumps(decision.get('conditions', [])),
                     'day_review_confirmed': 'true' if label == 'usable' else 'false',
                     'reviewed_at': now.isoformat()}
            if decision['label_source'] == 'assistant-review':
                after['reviewer'] = 'assistant retrospective review'
            labels[identifier] = after
            changes.append({'observation_id': identifier, 'before': before, 'after': after,
                            'reason': decision['reason'], 'evidence': decision.get('evidence', {})})
        source = directory / 'labels.csv'
        backup = directory / f'labels-before-usability-{stamp}.csv'
        backup.write_bytes(source.read_bytes())
        report = {'label_schema': LABEL_SCHEMA, 'reviewed_at': now.isoformat(),
                  'backup': str(backup.relative_to(root)),
                  'scope': 'Overall signal usability from saved full-day plots, existing review notes and raw-derived features; not PI validation or receiver calibration.',
                  'counts': dict(Counter(row['label'] for row in labels.values())),
                  'changes': changes}
        report_path = directory / f'usability-review-{stamp}.json'
        atomic_text(report_path, json.dumps(report, indent=2, allow_nan=False)+'\n')
        atomic_text(source, csv_text([labels[key] for key in sorted(labels)], LABEL_COLUMNS))
    return report_path
