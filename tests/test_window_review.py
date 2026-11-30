import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pytest

from review.window_manifest import (
    ARTIFACTS,
    MANIFEST,
    SCHEMA,
    TARGETS,
    discover_runs,
    load_run,
)
from review.window_storage import export_reviews, load_reviews, save_review


@pytest.fixture
def bundle(tmp_path):
    directory = tmp_path / 'runs' / 'seed'
    directory.mkdir(parents=True)
    source = dict(observation_id='185810', station_id='S000068', station_name='W7LUX',
                  physical_site='W7LUX-DM45dc', channel='ch0', archive_sha256='a' * 64,
                  root='OBS2026-10-01T00-00', date_utc='2026-10-01', window_sample_count=64,
                  actual_sample_rate_hz=10., actual_frequency_mhz=10.,
                  recorded_sample_count=128, span_sample_count=192, missing_sample_count=64,
                  sample_gaps=[{'sample_count': 64}], start_offset_seconds=17.3,
                  candidate_windows=3, generated_windows=2, rejected_windows=1, unexamined_windows=0)
    signals = np.arange(256, dtype=np.float32).reshape(2, 2, 64)
    rows = []
    for iq, start in zip(signals, [17_908_128_173, 17_908_128_301], strict=True):
        rows.append({key: source[key] for key in ('observation_id', 'station_id', 'station_name',
                                                 'physical_site', 'channel', 'archive_sha256')} | {
            'window_id': f'psws:185810:ch0:64:{start}', 'sample_index': start, 'sample_count': 64,
            'subchannel': 0, 'sample_rate_hz': 10., 'timestamp_unix': start / 10,
            'iq_sha256': hashlib.sha256(iq.astype('<f4').tobytes()).hexdigest(),
            'review_status': 'unreviewed', 'reviews': [], 'label': -1,
        })
    np.savez(directory / 'windows.npz', signals=signals, window_ids=[row['window_id'] for row in rows],
             station_ids=['S000068'] * 2, observation_ids=['185810'] * 2,
             timestamps=[row['timestamp_unix'] for row in rows])
    (directory / 'windows.json').write_text(json.dumps(rows))
    (directory / 'qc_report.json').write_text(json.dumps({'status': 'ready_for_review', 'observations': [source]}))
    (directory / 'window_gaps.csv').write_text('observation_id,kind,sample_index\n185810,missing_samples,17908128237\n')
    (directory / MANIFEST).write_text(json.dumps({
        'schema_version': SCHEMA, 'label_targets': TARGETS, 'producer': 'rf-quality psws-build',
        'artifacts': {name: hashlib.sha256((directory / name).read_bytes()).hexdigest() for name in ARTIFACTS},
    }))
    return directory, rows, signals


def test_verified_waveform_and_stale_bundle_rejection(bundle):
    directory, rows, signals = bundle
    assert discover_runs(directory) == discover_runs(directory.parent) == [directory]
    run = load_run(directory)
    assert run.windows['185810'] == rows
    assert run.gaps['185810'][0]['kind'] == 'missing_samples'
    assert not run.signals.flags.writeable
    for row, iq in zip(rows, signals, strict=True):
        np.testing.assert_array_equal(run.waveform(row), iq)
        plot_data = run.detail(row, 32)
        np.testing.assert_array_equal(plot_data['real'], iq[0])
        np.testing.assert_array_equal(plot_data['imag'], iq[1])
    with pytest.raises(ValueError, match='I/Q checksum'):
        run.waveform(rows[0] | {'iq_sha256': '0' * 64})
    (directory / 'windows.npz').write_bytes(b'stale dataset')
    with pytest.raises(ValueError, match='artifact checksum mismatch for windows.npz'):
        load_run(directory)


def test_export_keeps_independent_reviews_and_excludes_unreviewed_and_stale(bundle, tmp_path):
    _, (first, second), _ = bundle
    assert list(csv.DictReader(io.StringIO(export_reviews({}, [first, second])))) == []
    for name, decision in [('Alice', 'usable'), ('Bob', 'poor')]:
        save_review(tmp_path, first, decision, reviewer=name, reason='Test-only', notes='line, one\nline two',
                    expected_timestamp=None)
    with pytest.raises(ValueError, match='changed in another session'):
        save_review(tmp_path, first, 'uncertain', reviewer='alice', reason='test', notes='', expected_timestamp=None)
    saved = next(iter(load_reviews(tmp_path).values()))['alice']
    save_review(tmp_path, first, 'uncertain', reviewer='Alice', reason='test', notes='',
                expected_timestamp=saved['reviewed_at_utc'])
    reviews = load_reviews(tmp_path)
    rows = list(csv.DictReader(io.StringIO(export_reviews(reviews, [first, second]))))
    assert [(row['reviewer'], row['label']) for row in rows] == [('Alice', 'uncertain'), ('Bob', 'poor')]
    assert all(row['window_id'] == first['window_id'] and row['iq_sha256'] == first['iq_sha256'] for row in rows)
    assert rows[1]['reviewer_notes'] == 'line, one\nline two'
    assert list(csv.DictReader(io.StringIO(export_reviews(reviews, [first | {'archive_sha256': '0' * 64}, second])))) == []
    assert not (tmp_path / 'data/review/labels.csv').exists()


def test_streamlit_window_review_navigation_and_save(bundle, tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    directory, rows, _ = bundle
    monkeypatch.setenv('PSWS_WINDOW_RUNS', str(directory))
    monkeypatch.setenv('PSWS_DATA_ROOT', str(tmp_path))
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'app.py')).run(timeout=30)
    app.sidebar.radio[0].set_value('I/Q windows').run(timeout=30)
    assert not app.exception and not app.error
    assert any(rows[0]['window_id'] in caption.value for caption in app.caption)
    assert len(app.get('plotly_chart')) == 1
    app.sidebar.text_input(key='window-reviewer').set_value('Alice').run(timeout=30)
    app.segmented_control[0].set_value('uncertain')
    app.text_area[0].set_value('Test-only uncertainty')
    next(button for button in app.button if button.label == 'Save and next').click().run(timeout=30)
    assert not app.exception and not app.error
    assert any(rows[1]['window_id'] in caption.value for caption in app.caption)
    review, = csv.DictReader(io.StringIO(export_reviews(load_reviews(tmp_path), rows)))
    assert (review['window_id'], review['label'], review['reviewer']) == (rows[0]['window_id'], 'uncertain', 'Alice')
    app.number_input[0].set_value(1).run(timeout=30)
    assert app.segmented_control[0].value == 'uncertain'
    next(button for button in app.button if button.label == 'Next unreviewed').click().run(timeout=30)
    assert app.number_input[0].value == 2
