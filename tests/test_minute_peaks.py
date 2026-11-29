import digital_rf
import numpy as np
import pytest

from review.artifacts import overview
from review.plots import peak_amplitude_figure


def test_real_drf_minute_peaks_respect_boundaries_gaps_nonfinite_and_zero(tmp_path):
    channel = tmp_path / 'ch0'
    channel.mkdir()
    fs, start = 10, 1790812800 * 10
    samples = np.ones((1200, 1), dtype=np.complex64)
    samples[599] = 3+4j  # Last sample in minute 0: magnitude 5.
    samples[600] = 6+8j  # First sample in minute 1: magnitude 10.
    samples[10] = complex(np.nan, 0)
    samples[610] = complex(np.inf, 0)
    with digital_rf.DigitalRFWriter(str(channel), np.complex64, 3600, 1000,
                                   start, fs, 1, is_complex=True, is_continuous=False) as writer:
        writer.rf_write(samples)
        # Minute 2 is missing; minute 3 has valid zero samples.
        writer.rf_write(np.zeros((600, 1), dtype=np.complex64), next_sample=1800)
    arrays, metadata = overview(tmp_path, start/fs, start/fs+240)
    np.testing.assert_allclose(arrays['c0_minute_peak_native'], [5, 10, np.nan, 0], equal_nan=True)
    np.testing.assert_allclose(arrays['c0_minute_peak_db'][:2], [20*np.log10(5), 20])
    assert np.isnan(arrays['c0_minute_peak_db'][2:]).all()
    np.testing.assert_allclose(arrays['c0_minute_valid_fraction'], [599/600, 599/600, 0, 1])
    np.testing.assert_allclose(arrays['c0_minute_hours'], np.array([.5, 1.5, 2.5, 3.5])/60)
    assert not metadata['channels'][0]['errors']
    for units in ['dB', 'Native']:
        figure = peak_amplitude_figure(arrays, 0, units=units)
        trace = figure.data[0]
        assert trace.name == 'Minute peak amplitude'
        assert trace.connectgaps is False
        assert trace.customdata[2] == 0
        assert figure.layout.title.text == 'Peak Amplitude by Minute'
        assert figure.layout.paper_bgcolor == 'white'
        assert trace.line.color == 'blue'
        assert figure.layout.xaxis.ticktext[0] == '00'
        assert figure.layout.xaxis.ticktext[-1] == '24'
        assert figure.layout.yaxis.griddash == 'dot'
        if units == 'dB':
            assert tuple(figure.layout.yaxis.range) == (-95, 0)
            auto = peak_amplitude_figure(arrays, 0, autoscale=True)
            assert auto.layout.yaxis.autorange is True
            assert auto.layout.yaxis.range is None
        else:
            assert figure.layout.yaxis.range is None
