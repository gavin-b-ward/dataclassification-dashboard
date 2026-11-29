import numpy as np

from review.plots import detail_figure


def detail_data():
    return {'seconds': np.arange(4), 'real': np.array([3., 0., -3., np.nan]),
            'imag': np.array([4., 5., -4., np.nan]),
            'times': np.array([1.]), 'frequency': np.array([0., 1.]),
            'psd': np.array([[-60.], [-80.]])}


def test_combined_amplitude_does_not_drop_when_one_component_crosses_zero():
    figure = detail_figure(detail_data(), -100, -20)
    trace = next(trace for trace in figure.data if trace.name == 'Combined amplitude')
    np.testing.assert_allclose(trace.y[:3], [5., 5., 5.])
    assert np.isnan(trace.y[3])
    assert trace.connectgaps is False
    assert not any(trace.name == 'I / real' for trace in figure.data)


def test_optional_iq_keeps_combined_amplitude_visible():
    figure = detail_figure(detail_data(), -100, -20, show_iq=True)
    assert [trace.name for trace in figure.data[1:]] == ['Combined amplitude', 'I / real', 'Q / imaginary']
    assert figure.layout.legend.orientation == 'h'
    assert figure.layout.xaxis3.title.text == 'Seconds from selected start'
