"""Derive cached full-day review plots and features without modifying raw archives."""
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import tempfile

import digital_rf
import numpy as np
from scipy.signal import welch, spectrogram

from scripts.build_features import extract_observation
from scripts.sqa import VERSION, analyze_dataset, read_samples, write_json

PLOT_VERSION = 'review-plots-2'
MAX_DETAIL_SAMPLES = 200_000


def day_interval(observation):
    day = datetime.fromisoformat(observation.start[:10]).replace(tzinfo=timezone.utc)
    return day.timestamp(), (day + timedelta(days=1)).timestamp()


@contextmanager
def dataset(observation):
    with tempfile.TemporaryDirectory(prefix='psws-review-') as directory:
        yield extract_observation(observation.archive, observation.filename, Path(directory))


def overview(path, start_time, end_time, window_seconds=120, nfft=1024):
    """Fixed UTC bins. Gaps stay missing; disconnected samples never share an FFT."""
    reader = digital_rf.DigitalRFReader(str(path))
    arrays, channels = {}, []
    for channel in reader.get_channels():
        properties = reader.get_properties(channel)
        fs = float(properties['samples_per_second'])
        window_samples = round(window_seconds * fs)
        if window_samples > 2_000_000:
            raise ValueError('Sample rate is too high for this overview. Use a separately validated channelizer first.')
        lo, hi = round(start_time*fs), round(end_time*fs)
        blocks = [(int(a), int(a)+int(n)) for a, n in reader.get_continuous_blocks(lo, hi-1, channel).items()]
        count = int(np.ceil((hi-lo)/window_samples))
        for subchannel in range(int(properties['num_subchannels'])):
            index = len(channels)
            frequencies = np.fft.fftshift(np.fft.fftfreq(nfft, 1/fs))
            psd = np.full((nfft, count), np.nan)
            power, coverage = np.full(count, np.nan), np.zeros(count)
            minute_count = int(np.ceil((hi-lo)/fs/60))
            minute_peaks = np.full(minute_count, -np.inf)
            minute_valid_samples = np.zeros(minute_count, dtype=np.int64)
            errors = []
            for column, left in enumerate(range(lo, hi, window_samples)):
                right = min(left+window_samples, hi)
                power_sum = valid_count = read_count = spectral_count = 0
                spectrum_sum = np.zeros(nfft)
                for a, b in blocks:
                    a, b = max(a, left), min(b, right)
                    if a >= b:
                        continue
                    try:
                        x = read_samples(reader, a, b-a, channel, subchannel)
                    except (OSError, ValueError, RuntimeError) as exc:
                        errors.append({'start_sample': a, 'error': str(exc)})
                        continue
                    finite = np.isfinite(x)
                    # Exact minute bins, independent of the overview FFT bins.
                    minute_indices = ((a-lo+np.arange(len(x)))/fs/60).astype(np.int64)
                    magnitudes = np.abs(x[finite].astype(np.complex128))
                    np.maximum.at(minute_peaks, minute_indices[finite], magnitudes)
                    np.add.at(minute_valid_samples, minute_indices[finite], 1)
                    power_sum += float(np.sum(magnitudes**2))
                    valid_count += int(finite.sum())
                    read_count += len(x)
                    # Require full FFT length so all displayed spectra share resolution.
                    if len(x) >= nfft and finite.all():
                        _, p = welch(x, fs=fs, window='hann', nperseg=nfft,
                                     noverlap=nfft//2, detrend=False,
                                     return_onesided=False, scaling='density')
                        spectrum_sum += np.fft.fftshift(p) * len(x)
                        spectral_count += len(x)
                coverage[column] = read_count / (right-left)
                if valid_count:
                    power[column] = 10*np.log10(max(power_sum/valid_count, np.finfo(float).tiny))
                if spectral_count:
                    psd[:, column] = 10*np.log10(np.maximum(spectrum_sum/spectral_count, np.finfo(float).tiny))
            minute_peaks[minute_valid_samples == 0] = np.nan
            minute_db = np.full(minute_count, np.nan)
            positive = minute_peaks > 0
            minute_db[positive] = 20*np.log10(minute_peaks[positive])
            expected_per_minute = np.minimum(60*fs, hi-lo-np.arange(minute_count)*60*fs)
            prefix = f'c{index}_'
            arrays.update({prefix+'psd': psd, prefix+'power': power,
                           prefix+'coverage': coverage, prefix+'frequency': frequencies,
                           prefix+'hours': (np.arange(count)+.5)*window_seconds/3600,
                           prefix+'minute_hours': (np.arange(minute_count)+.5)/60,
                           prefix+'minute_peak_native': minute_peaks,
                           prefix+'minute_peak_db': minute_db,
                           prefix+'minute_valid_fraction': minute_valid_samples/expected_per_minute})
            channels.append({'channel': channel, 'subchannel': subchannel,
                             'sample_rate_hz': fs, 'errors': errors})
    return arrays, {'plot_version': PLOT_VERSION, 'window_seconds': window_seconds,
                    'nfft': nfft, 'channels': channels,
                    'minute_peak_definition': 'max(abs(I+jQ)) over finite samples in each UTC minute; dB = 20*log10(peak), uncalibrated'}


def cache_paths(root, observation):
    identity = hashlib.sha256(json.dumps({
        'id': observation.id, 'source': observation.archive_sha256,
        'start': observation.start, 'version': PLOT_VERSION,
    }, sort_keys=True).encode()).hexdigest()[:20]
    cache = Path(root) / 'data/review/cache' / PLOT_VERSION / f'{observation.id}-{identity}'
    feature = Path(root) / 'data/features' / VERSION / observation.month / 'observations' / f'{observation.id}.json'
    return cache.with_suffix('.npz'), cache.with_suffix('.json'), feature


def _cached_record(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _valid_features(record, observation):
    return bool(record and record.get('analyzer_version') == VERSION
                and record.get('status') in ('ok', 'partial')
                and record.get('observation') == observation.metadata()
                and record.get('source_sha256') == observation.archive_sha256)


def is_prepared(root, observation):
    """Cheap disk-cache readiness check; never load spectrum arrays or start work."""
    plots, metadata, features = cache_paths(root, observation)
    return (plots.is_file() and metadata.is_file()
            and _valid_features(_cached_record(features), observation))


def prepare(root, observation):
    # Separate sessions and the prefetch worker may select the same observation.
    # A sidecar lock survives atomic artifact replacements and prevents duplicate
    # extraction/analysis and conflicting JSON writes. No global loading lock.
    directory = Path(root) / 'data/review/cache/.locks'
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f'{observation.id}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            return _prepare(root, observation)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _prepare(root, observation):
    plots_path, metadata_path, feature_path = cache_paths(root, observation)
    record = _cached_record(feature_path)
    valid_features = _valid_features(record, observation)
    plots_ready = plots_path.exists() and metadata_path.exists()
    if not valid_features or not plots_ready:
        # Verify the receipt's checksum before interpreting any derived content.
        with observation.archive.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if digest != observation.archive_sha256:
            raise ValueError('Raw archive checksum mismatch; no labels were saved')
        start, end = day_interval(observation)
        with dataset(observation) as path:
            if not valid_features:
                record = analyze_dataset(path, start, end)
                record.update(observation=observation.metadata(), source_sha256=observation.archive_sha256,
                              source_archive=str(observation.archive.relative_to(root)))
                write_json(feature_path, record)
            if not plots_ready:
                arrays, metadata = overview(path, start, end)
                plots_path.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=plots_path.parent, suffix='.npz', delete=False) as stream:
                    temporary = Path(stream.name)
                    np.savez_compressed(stream, **arrays)
                temporary.replace(plots_path)
                write_json(metadata_path, metadata)
    with np.load(plots_path, allow_pickle=False) as loaded:
        arrays = {key: loaded[key] for key in loaded.files}
    return record, arrays, json.loads(metadata_path.read_text())


def detail(observation, channel, subchannel, minute, seconds, nfft=256):
    day_start, day_end = day_interval(observation)
    with dataset(observation) as path:
        reader = digital_rf.DigitalRFReader(str(path))
        fs = float(reader.get_properties(channel)['samples_per_second'])
        left = round((day_start + minute*60)*fs)
        right = min(round(day_end*fs), left+round(seconds*fs))
        count = right-left
        if count < 1 or count > MAX_DETAIL_SAMPLES:
            raise ValueError(f'Detail window must contain 1–{MAX_DETAIL_SAMPLES:,} samples; shorten its duration.')
        x = np.full(count, complex(np.nan, np.nan))
        errors = []
        for a, n in reader.get_continuous_blocks(left, right-1, channel).items():
            a, n = int(a), int(n)
            try:
                x[a-left:a-left+n] = read_samples(reader, a, n, channel, subchannel)
            except (OSError, RuntimeError, ValueError) as exc:
                errors.append(str(exc))
    return detail_samples(x, fs, nfft, errors)


def detail_samples(x, fs, nfft=256, errors=()):
    """Build the same detail plot from an already-selected complex waveform."""
    count = len(x)
    # Compute a regular spectrogram without filling gaps. Frames touching a gap
    # or nonfinite sample are explicitly blanked rather than shown as zero power.
    nperseg = min(nfft, count)
    f, t, p = spectrogram(np.where(np.isfinite(x), x, 0), fs=fs, window='hann',
                          nperseg=nperseg, noverlap=3*nperseg//4,
                          detrend=False, return_onesided=False, scaling='density')
    hop = nperseg - 3*nperseg//4
    for column in range(p.shape[1]):
        if not np.isfinite(x[column*hop:column*hop+nperseg]).all():
            p[:, column] = np.nan
    return {'seconds': np.arange(count)/fs, 'real': x.real, 'imag': x.imag,
            'frequency': np.fft.fftshift(f), 'times': t,
            'psd': 10*np.log10(np.maximum(np.fft.fftshift(p, axes=0), np.finfo(float).tiny)),
            'sample_rate_hz': fs, 'errors': errors}
