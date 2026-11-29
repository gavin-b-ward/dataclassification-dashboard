#!/usr/bin/env python3
"""Independently compare dashboard peaks with raw HDF5 samples (no DigitalRFReader)."""
import argparse
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import sys
import zipfile

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from review.artifacts import cache_paths
from review.catalog import discover

ROOT = Path(__file__).resolve().parents[1]


def validate(observation):
    plots, _, _ = cache_paths(ROOT, observation)
    with np.load(plots) as cached:
        dashboard = cached['c0_minute_peak_native'].copy()
    # This validation intentionally supports one sample stream at integer fs.
    # It is a diagnostic for the selected Grape observations, not a new reader.
    with zipfile.ZipFile(observation.archive) as archive:
        prefix = observation.filename + '/ch0/'
        properties = h5py.File(io.BytesIO(archive.read(prefix+'drf_properties.h5')), 'r')
        with properties:
            fs = float(properties.attrs['sample_rate_numerator'] / properties.attrs['sample_rate_denominator'])
            if not fs.is_integer():
                raise ValueError('Validation expects an integer sample rate')
        day = datetime.fromisoformat(observation.start[:10]).replace(tzinfo=timezone.utc)
        start = round(day.timestamp()*fs)
        raw = np.full(round(86400*fs), complex(np.nan, np.nan))
        files = 0
        for name in archive.namelist():
            if not name.startswith(prefix) or '/rf@' not in name or not name.endswith('.h5'):
                continue
            with h5py.File(io.BytesIO(archive.read(name)), 'r') as handle:
                data = handle['rf_data'][:]
                index = handle['rf_data_index'][:]
                if data.ndim == 2:
                    data = data[:, 0]
                if data.dtype.fields:
                    data = data['r'].astype(float) + 1j*data['i'].astype(float)
                else:
                    data = data.astype(np.complex128)
                for i, (sample, offset) in enumerate(index):
                    offset = int(offset)
                    stop = int(index[i+1, 1]) if i+1 < len(index) else len(data)
                    left, right = int(sample)-start, int(sample)-start+stop-offset
                    a, b = max(0, left), min(len(raw), right)
                    if a < b:
                        raw[a:b] = data[offset+a-left:offset+b-left]
            files += 1
    amplitudes = np.abs(raw)
    grouped = amplitudes.reshape(1440, round(60*fs))
    finite = np.isfinite(grouped)
    independent = np.max(np.where(finite, grouped, -np.inf), axis=1)
    independent[~finite.any(axis=1)] = np.nan
    np.testing.assert_allclose(independent, dashboard, rtol=1e-12, atol=1e-15, equal_nan=True)
    # Compare the reference plotter's approximately 102-second overlapping
    # windows with our exact UTC minutes, without reproducing its zero padding.
    legacy_windows = np.array([np.nanmax(amplitudes[j*round(60*fs):j*round(60*fs)+1024])
                               for j in range(1440)])
    legacy_x = (-np.abs(legacy_windows)-.001879)/464
    legacy_calibrated = 10*np.log10(legacy_x**2*1000/50)
    values = 20*np.log10(independent[independent > 0])
    valid = raw[np.isfinite(raw)]
    mean_power = float(np.mean(np.abs(valid)**2))
    return {'observation_id': observation.id, 'station': observation.station,
            'date': observation.start[:10], 'frequency': observation.frequency,
            'hdf5_files_read': files, 'raw_comparison': 'PASS',
            'maximum_absolute_peak_difference': float(np.nanmax(abs(independent-dashboard))),
            'native_peak_db_min_median_max': np.percentile(values, [0, 50, 100]).tolist(),
            'native_peak_db_p05_p95': np.percentile(values, [5, 95]).tolist(),
            'legacy_window_calibrated_dbm_min_median_max_unverified_calibration':
                np.percentile(legacy_calibrated[np.isfinite(legacy_calibrated)], [0, 50, 100]).tolist(),
            'raw_envelope_cv': float(np.std(np.abs(valid))/np.mean(np.abs(valid))),
            'raw_complex_mean_power_fraction': float(abs(valid.mean())**2/mean_power),
            'calibration_warning': 'Reference constants are reproduced only for comparison; not verified as valid calibration for these receivers.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ids', type=int, nargs='+')
    args = parser.parse_args()
    selected = {item.id: item for item in discover(ROOT)}
    results = [validate(selected[identifier]) for identifier in args.ids]
    target = ROOT / 'data/review/peak-validation.json'
    target.write_text(json.dumps(results, indent=2, allow_nan=False)+'\n')
    print(json.dumps(results, indent=2))
