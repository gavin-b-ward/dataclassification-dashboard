"""Round trip the pinned PSWS fixture through both repositories when present."""
import csv
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from review.storage import export_tables, upsert_label
from review.window_manifest import load_run
from review.window_storage import export_reviews, load_reviews, save_review
from scripts.sqa import VERSION

ML_DEFAULT = Path(__file__).resolve().parents[2] / 'ml-rf-quality-model'
ARCHIVE_NAME = 'S000068_2026-10-01_2026-10-01_ed56d63d2ac8.zip'


def test_w7lux_185810_review_roundtrip(tmp_path):
    ml = Path(os.environ.get('PSWS_TEST_ML_REPO', ML_DEFAULT)).resolve()
    python = Path(os.environ.get('PSWS_TEST_ML_PYTHON', ml / '.venv/bin/python')).absolute()
    archive = Path(os.environ.get('PSWS_TEST_ARCHIVE', ml / 'data/raw' / ARCHIVE_NAME)).resolve()
    reference = Path(os.environ.get('PSWS_TEST_PROCESSED',
                                    ml / 'results/psws-ingestion/w7lux-185810-verified')).resolve()
    mapping = ml / 'configs/psws-w7lux-185810.json'
    for path, variable in [(python, 'PSWS_TEST_ML_PYTHON'), (archive, 'PSWS_TEST_ARCHIVE'),
                           (reference / 'windows.npz', 'PSWS_TEST_PROCESSED'), (mapping, 'PSWS_TEST_ML_REPO')]:
        if not path.is_file():
            if variable in os.environ:
                pytest.fail(f'{variable} fixture is missing: {path}')
            pytest.skip(f'Optional local PSWS fixture is missing: {path}')

    root = tmp_path / 'dashboard'
    record = {'analyzer_version': VERSION, 'status': 'ok', 'features': {'rms_native_p50': 0.5},
              'observation': {'id': 185810, 'station': 'W7LUX', 'station_pk': 68, 'frequency': '10 MHz',
                              'instrument_type': 'Grape 1 DRF', 'start': '2026-10-01 00:00:00',
                              'end': '2026-10-01 23:59:00'}}
    feature = root / f'data/features/{VERSION}/2026-10/observations/185810.json'
    feature.parent.mkdir(parents=True)
    feature.write_text(json.dumps(record))
    upsert_label(root, record, 'usable', reviewer='Observation fixture', day_review_confirmed=True)
    assert export_tables(root) == (1, 1)
    review_folder = root / 'data/review'
    observation_exports = {path: path.read_bytes() for path in review_folder.glob('*.csv')}
    assert len(observation_exports) == 3
    args = [str(python), '-m', 'rf_quality', 'psws-build', '--archive', str(archive),
            '--observation-map', str(mapping), '--dashboard', str(review_folder / 'training_dataset.csv')]

    def build(out, *extra):
        proc = subprocess.run([*args, '--out', str(out), *extra], cwd=ml, text=True,
                              capture_output=True, timeout=180)
        assert proc.returncode == 0, proc.stdout + proc.stderr

    baseline = tmp_path / 'baseline'
    build(baseline)
    run = load_run(baseline)
    windows = run.windows['185810']
    assert len(windows) == 1435 and len(run.gaps['185810']) == 4
    assert windows[0]['sample_index'] == 17_908_128_173
    assert all(row['label'] == -1 for row in windows)
    for row in windows:
        run.waveform(row)  # Verify every exact I/Q hash.
    for index, decision in enumerate(('usable', 'poor', 'uncertain', 'usable')):
        save_review(root, windows[index], decision, reviewer='Fixture Alice', reason='Integration test only',
                    notes='Synthetic decision on an existing waveform', expected_timestamp=None)
    save_review(root, windows[0], 'usable', reviewer='Fixture Bob', reason='Integration test only',
                notes='', expected_timestamp=None)
    save_review(root, windows[3], 'poor', reviewer='Fixture Bob', reason='Integration test only',
                notes='', expected_timestamp=None)
    exported = tmp_path / 'export.csv'
    exported.write_text(export_reviews(load_reviews(root), windows), encoding='utf-8')
    with exported.open(newline='') as stream:
        assert len(list(csv.DictReader(stream))) == 6

    reviewed = tmp_path / 'reviewed'
    build(reviewed, '--reviews', str(exported))
    qc = json.loads((reviewed / 'qc_report.json').read_text())
    assert qc['window_rejection_counts'] == {'missing_samples': 4}
    assert qc['observations'][0]['dashboard']['observation_label'] == 'usable'
    assert qc['observations'][0]['missing_sample_count'] == 1378
    assert qc['window_reviews'] == {
        'window_counts': {'reviewed': 2, 'unreviewed': 1431, 'uncertain': 1, 'conflicting': 1},
        'conflicting_window_ids': [windows[3]['window_id']],
    }
    assert (baseline / 'window_gaps.csv').read_bytes() == (reviewed / 'window_gaps.csv').read_bytes()
    assert all(path.read_bytes() == before for path, before in observation_exports.items())
    with (np.load(reference / 'windows.npz', allow_pickle=False) as existing,
          np.load(baseline / 'windows.npz', allow_pickle=False) as seed,
          np.load(reviewed / 'windows.npz', allow_pickle=False) as final):
        for field in ('signals', 'features', 'feature_names', 'station_ids', 'observation_ids',
                      'window_ids', 'timestamps'):
            np.testing.assert_array_equal(existing[field], seed[field])
            np.testing.assert_array_equal(final[field], seed[field])
        assert final['labels'].tolist() == [0, 1, -1, -1] + [-1] * 1431
