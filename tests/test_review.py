import csv
import hashlib
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
import zipfile

import digital_rf
import numpy as np
import pytest

from review.artifacts import detail, is_prepared, overview, prepare
from review.catalog import discover
from review.storage import atomic_text, csv_text, export_tables, feature_hash, load_labels, upsert_label
from scripts.sqa import VERSION


def feature_record(identifier=42, status='ok'):
    return {'analyzer_version': VERSION, 'status': status,
            'observation': {'id': identifier, 'station': 'Test', 'station_pk': 7,
                            'start': '2026-10-01 00:00:00', 'end': '2026-10-02 00:00:00',
                            'frequency': '10 MHz', 'instrument_type': 'Grape 1 DRF'},
            'features': {'missing_fraction_worst': 0.0, 'rms_native_p50': .5}}


def store_record(root, record):
    path = root / f'data/features/{VERSION}/2026-10/observations/{record["observation"]["id"]}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record))


def table(root, name):
    with (root / 'data/review' / name).open(newline='') as stream:
        return list(csv.DictReader(stream))


def test_label_edits_upsert_and_export_one_row(tmp_path):
    record = feature_record()
    record['features']['missing_fraction_worst'] = .001
    store_record(tmp_path, record)
    upsert_label(tmp_path, record, 'not-usable', notes='A comma, and\na newline', error_types=['Missing data'])
    upsert_label(tmp_path, record, 'usable', day_review_confirmed=True, notes='Corrected', error_types=['Missing data'])
    assert len(load_labels(tmp_path)) == 1
    assert export_tables(tmp_path) == (1, 1)
    rows = table(tmp_path, 'training_dataset.csv')
    assert rows[0]['target_usable'] == '1'
    assert 'target_has_issues' not in rows[0]
    assert rows[0]['notes'] == 'Corrected'
    assert json.loads(rows[0]['error_types']) == ['Missing data']
    assert rows[0]['feature__rms_native_p50'] == '0.5'


def test_needs_review_replaces_previously_exported_training_row(tmp_path):
    record = feature_record()
    store_record(tmp_path, record)
    upsert_label(tmp_path, record, 'not-usable')
    assert export_tables(tmp_path) == (1, 1)
    assert table(tmp_path, 'training_dataset.csv')[0]['target_usable'] == '0'
    upsert_label(tmp_path, record, 'needs-review')
    assert export_tables(tmp_path) == (1, 0)
    assert table(tmp_path, 'training_dataset.csv') == []


def test_stale_feature_label_binding_is_not_exported(tmp_path):
    record = feature_record()
    upsert_label(tmp_path, record, 'not-usable')
    record['features']['rms_native_p50'] = 99
    store_record(tmp_path, record)
    assert export_tables(tmp_path) == (1, 0)


def test_usable_requires_review_but_can_have_partial_reads(tmp_path):
    with pytest.raises(ValueError, match='research usability'):
        upsert_label(tmp_path, feature_record(), 'usable')
    record = feature_record(status='partial')
    store_record(tmp_path, record)
    upsert_label(tmp_path, record, 'usable', day_review_confirmed=True, error_types=['Missing data'])
    assert export_tables(tmp_path) == (1, 1)
    assert table(tmp_path, 'training_dataset.csv')[0]['analysis_status'] == 'partial'


def test_old_label_schema_never_silently_enters_usability_training(tmp_path):
    record = feature_record()
    store_record(tmp_path, record)
    upsert_label(tmp_path, record, 'usable', day_review_confirmed=True)
    row = load_labels(tmp_path)[42]
    row['label_schema'] = ''
    atomic_text(tmp_path / 'data/review/labels.csv', csv_text([row], list(row)))
    assert export_tables(tmp_path) == (1, 0)


def make_download(root):
    """A real DRF archive with 20 seconds of a tone and a trailing daily gap."""
    filename = 'OBS2026-10-01T00-00'
    with tempfile.TemporaryDirectory() as directory:
        observation = Path(directory) / filename
        channel = observation / 'ch0'
        channel.mkdir(parents=True)
        fs, start = 100, 1790812800 * 100
        with digital_rf.DigitalRFWriter(str(channel), np.complex64, 3600, 1000,
                                       start, fs, 1, is_complex=True) as writer:
            t = np.arange(2000)/fs
            writer.rf_write(np.exp(2j*np.pi*3*t).astype(np.complex64).reshape(-1, 1))
        raw = root / 'data/raw/unreviewed/2026-10/S000007/part'
        raw.mkdir(parents=True)
        archive = raw / 'observations.zip'
        with zipfile.ZipFile(archive, 'w') as zipped:
            for path in observation.rglob('*'):
                if path.is_file():
                    zipped.write(path, path.relative_to(Path(directory)))
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        (raw / 'download.json').write_text(json.dumps({'catalog_observation_ids': [42, 43], 'sha256': digest}))
        row = {**feature_record()['observation'], 'rate': '100', 'filename': filename}
        legacy = {**row, 'id': 43, 'instrument_type': 'Grape 1 Legacy'}
        catalog = root / 'data/manifests/2026-10/catalog.json'
        catalog.parent.mkdir(parents=True)
        catalog.write_text(json.dumps([row, legacy]))
    return archive


def test_discovery_deduplicates_receipts_and_excludes_legacy(tmp_path):
    archive = make_download(tmp_path)
    extra = archive.parent.parent / 'overlapping'
    extra.mkdir()
    (extra / 'observations.zip').write_bytes(archive.read_bytes())
    (extra / 'download.json').write_text((archive.parent / 'download.json').read_text())
    observations = discover(tmp_path)
    assert [item.id for item in observations] == [42]


def test_prepare_and_zoom_use_real_raw_data_and_preserve_archive(tmp_path):
    archive = make_download(tmp_path)
    before = archive.read_bytes()
    observation = discover(tmp_path)[0]
    record, arrays, metadata = prepare(tmp_path, observation)
    assert record['status'] == 'ok'
    assert is_prepared(tmp_path, observation)
    assert arrays['c0_psd'].shape == (1024, 720)
    assert 0 < arrays['c0_coverage'][0] < 1
    assert arrays['c0_coverage'][1] == 0
    assert np.isnan(arrays['c0_psd'][:, 1]).all()
    assert len(arrays['c0_minute_peak_native']) == 1440
    assert arrays['c0_minute_peak_native'][0] == pytest.approx(1)
    assert arrays['c0_minute_peak_db'][0] == pytest.approx(0, abs=1e-5)
    assert arrays['c0_minute_valid_fraction'][0] == pytest.approx(1/3)
    assert np.isnan(arrays['c0_minute_peak_native'][1:]).all()
    zoom = detail(observation, 'ch0', 0, 0, 60)
    assert len(zoom['real']) == 6000
    assert np.isnan(zoom['real'][2000:]).all()
    assert abs(zoom['frequency'][np.nanargmax(np.nanmean(zoom['psd'][:, :5], axis=1))] - 3) < 1
    assert archive.read_bytes() == before
    # Repeated loads use disk artifacts; no second extraction or analysis.
    with patch('review.artifacts.dataset', side_effect=AssertionError('Should use cache')):
        second, _, _ = prepare(tmp_path, observation)
    assert feature_hash(second) == feature_hash(record)
    # A different raw-source binding must invalidate otherwise identical features.
    from review.artifacts import cache_paths
    from scripts.sqa import analyze_dataset
    _, _, feature_path = cache_paths(tmp_path, observation)
    record['source_sha256'] = 'outdated-source'
    feature_path.write_text(json.dumps(record))
    with patch('review.artifacts.analyze_dataset', wraps=analyze_dataset) as analyze:
        refreshed, _, _ = prepare(tmp_path, observation)
    assert analyze.call_count == 1
    assert refreshed['source_sha256'] == observation.archive_sha256


def test_concurrent_preparation_of_same_observation_runs_analysis_only_once(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from scripts.sqa import analyze_dataset
    make_download(tmp_path)
    observation = discover(tmp_path)[0]
    barrier = Barrier(2)

    def load():
        barrier.wait(timeout=5)
        return prepare(tmp_path, observation)

    with patch('review.artifacts.analyze_dataset', wraps=analyze_dataset) as analyze:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(load) for _ in range(2)]
            records = [future.result(timeout=30)[0] for future in futures]
    assert analyze.call_count == 1
    assert feature_hash(records[0]) == feature_hash(records[1])
    assert is_prepared(tmp_path, observation)
    assert not (tmp_path / 'data/review/labels.csv').exists()


def test_streamlit_classification_and_export(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    make_download(tmp_path)
    monkeypatch.setenv('PSWS_DATA_ROOT', str(tmp_path))
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'app.py')).run(timeout=30)
    assert not app.exception
    assert any('Research usability' in item.value for item in app.subheader)
    overview_spec = json.loads(app.get('plotly_chart')[0].proto.spec)
    assert overview_spec['layout']['title']['text'] == 'Peak Amplitude by Minute'
    assert overview_spec['layout']['paper_bgcolor'] == 'white'
    assert overview_spec['data'][0]['line']['color'] == 'blue'
    next(control for control in app.segmented_control if control.label == 'Peak amplitude units').set_value('Native').run(timeout=30)
    assert not app.exception
    overview_spec = json.loads(app.get('plotly_chart')[0].proto.spec)
    assert overview_spec['layout']['yaxis']['title']['text'] == 'Amplitude, native units'
    next(button for button in app.button if button.label == 'Load interval').click()
    app.run(timeout=30)
    assert not app.exception
    chart = json.loads(app.get('plotly_chart')[-1].proto.spec)
    assert any(trace.get('name') == 'Combined amplitude' for trace in chart['data'])
    assert not any(trace.get('name') == 'I / real' for trace in chart['data'])
    app.toggle[0].set_value(True).run(timeout=30)
    assert not app.exception
    chart = json.loads(app.get('plotly_chart')[-1].proto.spec)
    assert any(trace.get('name') == 'I / real' for trace in chart['data'])
    next(control for control in app.segmented_control if control.label == 'Research usability label').set_value('Not usable')
    next(button for button in app.button if button.label == 'Save and next').click()
    app.run(timeout=30)
    assert not app.exception
    assert load_labels(tmp_path)[42]['label'] == 'not-usable'
    assert len(table(tmp_path, 'training_dataset.csv')) == 1
    assert any('No observations in this queue' in item.value for item in app.info)
    # Revisit the same observation and change its label; training row disappears.
    next(box for box in app.selectbox if box.label == 'Show').set_value('All observations')
    app.run(timeout=30)
    next(control for control in app.segmented_control if control.label == 'Research usability label').set_value('Needs review')
    next(button for button in app.button if button.label == 'Save changes').click()
    app.run(timeout=30)
    assert not app.exception
    assert len(load_labels(tmp_path)) == 1
    assert table(tmp_path, 'training_dataset.csv') == []
