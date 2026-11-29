from pathlib import Path
import sys
import tempfile
import unittest

import digital_rf
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from sqa import analyze_dataset, longest_true, window_features


class SignalFeatures(unittest.TestCase):
    def test_tone_noise_and_multiple_spectral_regions(self):
        rng = np.random.default_rng(7)
        fs = 10
        t = np.arange(8192) / fs
        noise = .1 * (rng.normal(size=len(t)) + 1j * rng.normal(size=len(t)))
        quiet = window_features(noise, fs)
        single = window_features(np.exp(2j*np.pi*t) + noise, fs)
        double = window_features(np.exp(2j*np.pi*t) + np.exp(-2j*np.pi*t) + noise, fs)
        self.assertGreater(single['spectral_contrast_db'], quiet['spectral_contrast_db'] + 20)
        self.assertLess(single['spectral_entropy'], quiet['spectral_entropy'])
        self.assertAlmostEqual(single['peak_baseband_hz'], 1, delta=fs/1024)
        self.assertEqual(single['spectral_region_count'], 1)
        self.assertEqual(double['spectral_region_count'], 2)

    def test_dc_carrier_is_not_detrended_away(self):
        result = window_features(np.ones(2048, dtype=complex), 10)
        self.assertEqual(result['peak_baseband_hz'], 0)
        self.assertEqual(result['signal_detected_proxy'], 1)

    def test_nonfinite_values_do_not_get_spliced_into_fft(self):
        x = np.ones(100, dtype=complex)
        x[10] = complex(float('nan'))
        result = window_features(x, 10)
        self.assertAlmostEqual(result['nonfinite_fraction'], .01)
        self.assertNotIn('spectral_contrast_db', result)

    def test_zero_is_not_reported_as_a_detected_tone(self):
        result = window_features(np.zeros(2048), 10)
        self.assertEqual(result['zero_fraction'], 1)
        self.assertNotIn('spectral_contrast_db', result)

    def test_run_tracking_across_windows(self):
        best, trailing = longest_true([False, True, True])
        self.assertEqual((best, trailing), (2, 2))
        self.assertEqual(longest_true([True, True, False], trailing), (4, 0))


class DRFIntegration(unittest.TestCase):
    def make_dataset(self, root, fs=10):
        channel = root / 'ch0'
        channel.mkdir()
        start = 1700000000 * fs
        with digital_rf.DigitalRFWriter(str(channel), np.complex64, 3600, 1000,
                                       start, fs, 1, is_complex=True, is_continuous=False) as writer:
            writer.rf_write(np.ones((10*fs, 1), dtype=np.complex64))
            writer.rf_write(np.ones((10*fs, 1), dtype=np.complex64), next_sample=15*fs)
        return start

    def test_real_drf_reader_reports_internal_and_boundary_gaps(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            start = self.make_dataset(root)
            result = analyze_dataset(root, start/10 - 5, start/10 + 30, window_seconds=2)
        channel = result['channels'][0]
        self.assertAlmostEqual(channel['missing_fraction'], 15/35)
        self.assertEqual(channel['gap_count'], 3)
        self.assertEqual(channel['longest_gap_seconds'], 5)
        self.assertEqual(channel['read_samples'], 200)
        self.assertEqual(result['status'], 'ok')
        self.assertIsNone(result['quality_score'])

    def test_single_sample_tail_is_read_without_reader_squeeze_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            start = self.make_dataset(root)
            result = analyze_dataset(root, start/10, start/10 + 25, window_seconds=9.9)
        self.assertEqual(result['channels'][0]['read_samples'], 200)
        self.assertEqual(result['status'], 'ok')

    def test_sample_rate_is_not_hardcoded_to_grape(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            start = self.make_dataset(root, fs=1000)
            result = analyze_dataset(root, start/1000, start/1000 + 25, window_seconds=2)
        channel = result['channels'][0]
        self.assertEqual(channel['sample_rate_hz'], 1000)
        self.assertAlmostEqual(channel['missing_fraction'], .2)
        self.assertEqual(channel['read_samples'], 20000)


if __name__ == '__main__':
    unittest.main()
