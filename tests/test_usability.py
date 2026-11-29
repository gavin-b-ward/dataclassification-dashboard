import csv
import json

import pytest

from review.storage import (LABEL_COLUMNS, LABEL_SCHEMA, atomic_text, csv_text,
                            feature_hash, load_labels)
from review.usability import apply_review


def old_labels(root):
    columns = [key for key in LABEL_COLUMNS if key not in ('label_schema', 'label_source')]
    row = {key: '' for key in columns}
    row.update(observation_id='42', label='issues', notes='Flat peak amplitude',
               error_types='["Other"]', reviewer='Original reviewer', reviewed_at='2026-11-28T10:00:00Z')
    path = root / 'data/review/labels.csv'
    atomic_text(path, csv_text([row], columns))
    decision = {'observation_id': 42, 'expected_label_sha256': feature_hash(load_labels(root)[42]),
                'label': 'needs-review', 'reason': 'A steady envelope alone does not prove unusability.',
                'conditions': ['Nearly constant amplitude'], 'label_source': 'assistant-review',
                'evidence': {'no_raw_flatline': True}}
    return path, decision


def test_review_backs_up_original_and_records_reason_without_forcing_binary_label(tmp_path):
    path, decision = old_labels(tmp_path)
    original = path.read_bytes()
    report_path = apply_review(tmp_path, [decision])
    report = json.loads(report_path.read_text())
    assert (tmp_path / report['backup']).read_bytes() == original
    assert report['changes'][0]['before']['label'] == 'issues'
    row = load_labels(tmp_path)[42]
    assert row['label'] == 'needs-review'
    assert row['label_schema'] == LABEL_SCHEMA
    assert 'Flat peak amplitude' in row['notes']
    assert decision['reason'] in row['notes']
    assert row['label_source'] == 'assistant-review'
    assert report['counts'] == {'needs-review': 1}
    with path.open() as stream:
        assert len(list(csv.DictReader(stream))) == 1


def test_review_refuses_to_overwrite_a_changed_label(tmp_path):
    path, decision = old_labels(tmp_path)
    row = load_labels(tmp_path)[42]
    row['notes'] = 'Human edited this after the audit started'
    atomic_text(path, csv_text([row], list(row)))
    before = path.read_bytes()
    with pytest.raises(ValueError, match='changed since review'):
        apply_review(tmp_path, [decision])
    assert path.read_bytes() == before
    assert not list(path.parent.glob('labels-before-usability-*'))


def test_review_is_idempotent_and_does_not_overwrite_subsequent_human_edits(tmp_path):
    path, decision = old_labels(tmp_path)
    apply_review(tmp_path, [decision])
    row = load_labels(tmp_path)[42]
    row['notes'] = 'A later human review'
    atomic_text(path, csv_text([row], list(row)))
    before = path.read_bytes()
    assert apply_review(tmp_path, [decision]) is None
    assert path.read_bytes() == before
