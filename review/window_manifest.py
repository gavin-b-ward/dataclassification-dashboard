"""Read the ML repository's published window-review bundle, using its exact I/Q."""
import csv
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from review.artifacts import detail_samples

SCHEMA = 'psws-window-review-v1'
MANIFEST = 'window_review_manifest.json'
ARTIFACTS = ('windows.json', 'windows.npz', 'qc_report.json', 'window_gaps.csv')
TARGETS = {'usable': 0, 'poor': 1, 'uncertain': -1}
IDENTITY_FIELDS = ('window_id', 'observation_id', 'station_id', 'iq_sha256',
                   'station_name', 'physical_site', 'channel', 'subchannel',
                   'sample_index', 'sample_count', 'archive_sha256')


def discover_runs(root):
    root = Path(root)
    if (root / MANIFEST).is_file():
        return [root]
    return sorted(path.parent for path in root.glob(f'*/{MANIFEST}'))


def fingerprint(directory):
    stats = [(directory / name).stat() for name in (MANIFEST, *ARTIFACTS)]
    return tuple((stat.st_ino, stat.st_size, stat.st_ctime_ns, stat.st_mtime_ns)
                 for stat in stats)


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


@dataclass(frozen=True)
class ReviewRun:
    token: str
    observations: dict
    windows: dict
    indices: dict
    signals: np.ndarray
    gaps: dict

    def waveform(self, row):
        iq = self.signals[self.indices[row['window_id']]]
        digest = hashlib.sha256(np.asarray(iq, dtype='<f4').tobytes()).hexdigest()
        _check(digest == row['iq_sha256'] and np.isfinite(iq).all(),
               f'I/Q checksum or finite-sample check failed for {row["window_id"]}')
        return iq

    def detail(self, row, nfft=256):
        i, q = self.waveform(row)
        # Assign the components directly so even signed zero samples are preserved.
        vector = np.empty(len(i), dtype=np.complex128)
        vector.real, vector.imag = i, q
        return detail_samples(vector, row['sample_rate_hz'], nfft)


def load_run(directory):
    manifest_bytes = (directory / MANIFEST).read_bytes()
    manifest = json.loads(manifest_bytes)
    _check(manifest['schema_version'] == SCHEMA and manifest['label_targets'] == TARGETS,
           'Unsupported window-review manifest or label semantics')
    for name in ARTIFACTS:
        _check(_sha256(directory / name) == manifest['artifacts'][name],
               f'Window-review artifact checksum mismatch for {name}')
    report = json.loads((directory / 'qc_report.json').read_text(encoding='utf-8'))
    _check(report['status'] in ('ready_for_review', 'reviewed'), 'The PSWS build did not succeed')
    observations = {row['observation_id']: row for row in report['observations']}
    rows = json.loads((directory / 'windows.json').read_text(encoding='utf-8'))
    with np.load(directory / 'windows.npz', allow_pickle=False) as dataset:
        signals = dataset['signals']
        _check(signals.dtype == np.float32 and signals.ndim == 3 and signals.shape[:2] == (len(rows), 2),
               'I/Q shape or dtype disagrees with the window manifest')
        for array, key in [('window_ids', 'window_id'), ('observation_ids', 'observation_id'),
                           ('station_ids', 'station_id'), ('timestamps', 'timestamp_unix')]:
            _check(np.array_equal(dataset[array], [row[key] for row in rows]),
                   f'{array} in the I/Q dataset disagrees with the manifest')
    signals.flags.writeable = False
    windows = {key: [] for key in observations}
    indices = {}
    for index, row in enumerate(rows):
        source = observations[row['observation_id']]
        key = row['window_id']
        _check(key not in indices and row['subchannel'] == 0
               and re.fullmatch(r'[0-9a-f]{64}', row['iq_sha256'])
               and row['sample_count'] == signals.shape[2] == source['window_sample_count']
               and row['sample_rate_hz'] == source['actual_sample_rate_hz']
               and all(row[field] == source[field] for field in (
                   'station_id', 'station_name', 'physical_site', 'channel', 'archive_sha256')),
               f'Invalid or duplicate window binding for {key}')
        indices[key] = index
        windows[row['observation_id']].append(row)
    windows = {key: sorted(values, key=lambda row: row['sample_index'])
               for key, values in windows.items() if values}
    gaps = {key: [] for key in windows}
    with (directory / 'window_gaps.csv').open(newline='', encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            if row['observation_id'] in gaps:
                gaps[row['observation_id']].append(row)
    return ReviewRun(hashlib.sha256(manifest_bytes).hexdigest(), observations, windows, indices, signals, gaps)
