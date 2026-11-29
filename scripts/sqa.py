#!/usr/bin/env python3
"""Versioned, raw Digital RF signal-quality features (not a trained quality score)."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path

import digital_rf
import numpy as np
from scipy.signal import welch

VERSION = 'sqa-0.1'


def db(value):
    return float(10 * np.log10(max(float(value), np.finfo(float).tiny)))


def summarize(windows):
    """Sample-weighted means plus tails/extremes: a daily mean hides short faults."""
    output = {}
    keys = sorted({k for w in windows for k, v in w.items()
                   if k != 'samples' and isinstance(v, (float, int))})
    for key in keys:
        pairs = [(float(w[key]), w['samples']) for w in windows
                 if w.get(key) is not None and np.isfinite(w[key])]
        if not pairs:
            continue
        values, weights = np.array(pairs).T
        for label, value in [('mean', np.average(values, weights=weights)),
                             ('min', values.min()), ('max', values.max()),
                             ('p05', np.percentile(values, 5)),
                             ('p50', np.percentile(values, 50)),
                             ('p95', np.percentile(values, 95))]:
            output[f'{key}_{label}'] = float(value)
    return output


def window_features(samples, fs, nfft=1024, threshold_db=10):
    x = np.asarray(samples, dtype=np.complex128 if np.iscomplexobj(samples) else np.float64)
    finite = np.isfinite(x)
    good = x[finite]
    result = {'samples': len(x), 'nonfinite_fraction': float(1 - finite.mean())}
    if not len(good):
        return result
    amplitude = np.abs(good)
    power = amplitude ** 2
    mean_power = float(power.mean())
    result.update(rms_native=float(np.sqrt(mean_power)), power_db_native=db(mean_power),
                  peak_amplitude_native=float(amplitude.max()),
                  zero_fraction=float(np.mean(good == 0)),
                  crest_factor_db=db(power.max() / mean_power) if mean_power else None,
                  mean_component_power_fraction=float(abs(good.mean())**2 / mean_power) if mean_power else None,
                  amplitude_kurtosis=float(np.mean((amplitude - amplitude.mean())**4) /
                                           np.var(amplitude)**2) if np.var(amplitude) else None)
    # Do not delete NaNs and join disconnected samples for the FFT.
    if len(x) < 16 or not finite.all() or mean_power == 0:
        return result
    result['repeat_pair_fraction'] = float(np.mean(x[1:] == x[:-1]))
    result['max_step_over_rms'] = float(np.max(np.abs(np.diff(x))) / np.sqrt(mean_power))
    nperseg = min(nfft, len(x))
    frequencies, psd = welch(x, fs=fs, window='hann', nperseg=nperseg,
                            noverlap=nperseg // 2, detrend=False,
                            return_onesided=not np.iscomplexobj(x), scaling='density')
    order = np.argsort(frequencies)
    frequencies, psd = frequencies[order], np.maximum(psd[order], 0)
    total = float(psd.sum())
    if total <= 0:
        return result
    noise = max(float(np.median(psd)), np.finfo(float).tiny)
    probabilities = psd / total
    positive = probabilities > 0
    contrast = db(psd.max() / noise)
    occupied = psd > noise * 10**(threshold_db / 10)
    # Count contiguous above-threshold spectral regions, not physical emitters.
    regions = int(np.count_nonzero(occupied & ~np.r_[False, occupied[:-1]]))
    cumulative = np.cumsum(probabilities)
    low, high = np.searchsorted(cumulative, [.005, .995])
    high = min(int(high), len(frequencies) - 1)
    result.update(
        noise_psd_db_native_per_hz=db(noise),
        spectral_contrast_db=contrast,
        spectral_entropy=float(-np.sum(probabilities[positive] * np.log(probabilities[positive])) /
                               np.log(len(psd))),
        spectral_flatness=float(np.exp(np.mean(np.log(np.maximum(psd, np.finfo(float).tiny)))) /
                                np.mean(psd)),
        spectral_region_count=regions,
        above_noise_bin_fraction=float(occupied.mean()),
        signal_detected_proxy=int(contrast >= threshold_db),
        peak_baseband_hz=float(frequencies[np.argmax(psd)]),
        received_bandwidth_99_hz=float(frequencies[high] - frequencies[low]),
        fft_bin_width_hz=float(fs / nperseg),
    )
    return result


def longest_true(mask, previous_run=0):
    """Length of longest run, and trailing run; handles window boundaries."""
    mask = np.asarray(mask, dtype=bool)
    false = np.flatnonzero(~mask)
    if not len(false):
        length = previous_run + len(mask)
        return length, length
    longest = max(previous_run + int(false[0]),
                  int(np.max(np.diff(np.r_[-1, false, len(mask)]) - 1)))
    return longest, len(mask) - int(false[-1]) - 1


def read_samples(reader, start, count, channel, subchannel=0):
    """Read one subchannel, including singleton tails affected by DRF's squeeze bug."""
    if count != 1:
        return np.asarray(reader.read_vector(start, count, channel, sub_channel=subchannel)).reshape(-1)
    pieces = reader.read(start, start, channel, sub_channel=subchannel)
    if len(pieces) != 1 or start not in pieces:
        raise OSError('Missing singleton sample')
    x = np.asarray(pieces[start]).reshape(-1)
    if x.dtype.fields:
        x = x['r'].astype(float) + 1j*x['i'].astype(float)
    return x


def analyze_dataset(path, expected_start=None, expected_end=None, window_seconds=120,
                    nfft=1024, threshold_db=10, max_window_samples=262144):
    if window_seconds <= 0 or nfft < 16 or max_window_samples < 16:
        raise ValueError('Positive window duration and FFT/sample caps >=16 required')
    if (expected_start is None) != (expected_end is None):
        raise ValueError('Expected start and end must be provided together')
    reader = digital_rf.DigitalRFReader(str(path))
    channels = reader.get_channels()
    if not channels:
        raise ValueError('No DRF channels found')
    results, all_windows = [], []
    for channel in channels:
        properties = reader.get_properties(channel)
        fs = float(properties['samples_per_second'])
        first, last = reader.get_bounds(channel)
        if first is None or last is None:
            raise ValueError(f'No samples in {channel}')
        lo = int(round(expected_start * fs)) if expected_start is not None else int(first)
        hi = int(round(expected_end * fs)) if expected_end is not None else int(last) + 1
        if hi <= lo:
            raise ValueError('Expected interval must have positive duration')
        blocks = reader.get_continuous_blocks(lo, hi - 1, channel)
        spans = [(max(lo, int(start)), min(hi, int(start) + int(count)))
                 for start, count in blocks.items()]
        spans = [(a, b) for a, b in spans if b > a]
        present = sum(b - a for a, b in spans)
        cursor, gaps = lo, []
        for a, b in spans:
            if a > cursor:
                gaps.append(a - cursor)
            cursor = max(cursor, b)
        if cursor < hi:
            gaps.append(hi - cursor)
        step = max(16, min(max_window_samples, round(window_seconds * fs)))
        for subchannel in range(int(properties['num_subchannels'])):
            windows, read_errors = [], []
            read_count = signal_samples = spectral_samples = finite_samples = 0
            longest_zero = trailing_zero = longest_repeat = trailing_repeat = 0
            last_value = None
            for a, b in spans:
                # A missing-data gap breaks flatline runs and sample comparisons.
                last_value, trailing_zero, trailing_repeat = None, 0, 0
                for start in range(a, b, step):
                    count = min(step, b - start)
                    try:
                        x = read_samples(reader, start, count, channel, subchannel)
                    except (OSError, ValueError, RuntimeError) as exc:
                        read_errors.append({'start_sample': start, 'samples': count, 'error': str(exc)})
                        last_value, trailing_zero, trailing_repeat = None, 0, 0
                        continue
                    x = np.asarray(x).reshape(-1)
                    features = window_features(x, fs, nfft, threshold_db)
                    features['window_start_sample'] = int(start)
                    windows.append(features)
                    read_count += len(x)
                    finite_samples += int(np.isfinite(x).sum())
                    if 'signal_detected_proxy' in features:
                        spectral_samples += len(x)
                        signal_samples += len(x) * features['signal_detected_proxy']
                    maximum, trailing_zero = longest_true(np.isfinite(x) & (x == 0), trailing_zero)
                    longest_zero = max(longest_zero, maximum)
                    if len(x):
                        repeated = np.r_[last_value is not None and x[0] == last_value,
                                         np.isfinite(x[1:]) & (x[1:] == x[:-1])]
                        maximum, trailing_repeat = longest_true(repeated, trailing_repeat)
                        longest_repeat = max(longest_repeat, maximum)
                        last_value = x[-1]
            # Window start indices are provenance, never training features.
            summary = summarize([{k: v for k, v in w.items() if k != 'window_start_sample'} for w in windows])
            row = dict(channel=channel, subchannel=subchannel, sample_rate_hz=fs,
                       expected_samples=hi-lo, present_samples=present, read_samples=read_count,
                       missing_fraction=1-present/(hi-lo),
                       coverage_basis='expected_interval' if expected_start is not None else 'observed_bounds',
                       gap_count=len(gaps), longest_gap_seconds=max(gaps, default=0)/fs,
                       unreadable_samples=present-read_count,
                       nonfinite_sample_fraction=1-finite_samples/read_count if read_count else None,
                       longest_zero_run_seconds=longest_zero/fs,
                       longest_repeated_run_seconds=(longest_repeat+1)/fs if longest_repeat else 0,
                       signal_presence_fraction_valid=signal_samples/spectral_samples if spectral_samples else None,
                       spectral_evaluated_fraction= spectral_samples/(hi-lo),
                       window_count=len(windows), effective_window_seconds=step/fs,
                       clipping_fraction=None, harmonics_ratio=None,
                       read_errors=read_errors, features=summary)
            results.append(row)
            all_windows.extend([{k: v for k, v in w.items() if k != 'window_start_sample'} for w in windows])
    aggregate = summarize(all_windows)
    for name in ['missing_fraction', 'longest_gap_seconds', 'unreadable_samples',
                 'nonfinite_sample_fraction', 'longest_zero_run_seconds', 'longest_repeated_run_seconds']:
        valid = [r[name] for r in results if r[name] is not None]
        aggregate[name + '_worst'] = max(valid) if valid else None
    valid_presence = [r['signal_presence_fraction_valid'] for r in results
                      if r['signal_presence_fraction_valid'] is not None]
    aggregate['signal_presence_fraction_valid_min_channel'] = min(valid_presence) if valid_presence else None
    return {'analyzer_version': VERSION,
            'status': 'partial' if any(r['read_errors'] for r in results) else 'ok',
            'parameters': {'window_seconds': window_seconds, 'nfft': nfft,
                           'detection_threshold_db': threshold_db, 'max_window_samples': max_window_samples,
                           'detrend': False, 'window': 'hann', 'welch_overlap': .5},
            'features': aggregate, 'channels': results, 'quality_score': None,
            'limitations': ['Signal detection and spectral-region counts are uncalibrated proxies, not emitter counts or SNR.',
                           'Amplitude/PSD are in native sample units, not dBm or dBFS.',
                           'Clipping and harmonics are unavailable without calibration/band coverage.',
                           'Scientific variation, fading and weak signals are not automatically bad data.']}


def write_json(path, result):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path, help='Directory containing DRF channel directories')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--start', help='Expected UTC interval start, ISO 8601')
    parser.add_argument('--end', help='Expected UTC interval end (exclusive), ISO 8601')
    parser.add_argument('--window-seconds', type=float, default=120)
    args = parser.parse_args()
    def timestamp(value):
        if value is None:
            return None
        dt = datetime.fromisoformat(value.replace('Z', '+00:00'))
        if dt.tzinfo is None:
            raise ValueError('Expected dates must include a timezone')
        return dt.timestamp()
    result = analyze_dataset(args.dataset, timestamp(args.start), timestamp(args.end),
                             window_seconds=args.window_seconds)
    write_json(args.output, result)
    print(f'Wrote {args.output}: {result["status"]}, {len(result["features"])} observation features')


if __name__ == '__main__':
    main()
