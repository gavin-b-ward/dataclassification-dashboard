"""Detail plots kept separate from Streamlit state and raw-data analysis."""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def overview_figure(arrays, index, lower, upper):
    prefix = f'c{index}_'
    figure = make_subplots(rows=3, cols=1, shared_xaxes=True,
                           row_heights=[.65, .22, .13], vertical_spacing=.06,
                           subplot_titles=('Full-day spectrogram', 'Mean power', 'Readable sample coverage'))
    figure.add_trace(go.Heatmap(x=arrays[prefix+'hours'], y=arrays[prefix+'frequency'],
                               z=arrays[prefix+'psd'], zmin=lower, zmax=upper,
                               colorscale='Viridis', colorbar=dict(title='PSD<br>native²/Hz, dB', len=.58, y=.74),
                               hovertemplate='UTC hour %{x:.3f}<br>%{y:.3f} Hz<br>%{z:.1f} dB<extra></extra>',
                               connectgaps=False), row=1, col=1)
    figure.add_trace(go.Scatter(x=arrays[prefix+'hours'], y=arrays[prefix+'power'],
                               name='Mean power', mode='lines', connectgaps=False), row=2, col=1)
    figure.add_trace(go.Scatter(x=arrays[prefix+'hours'], y=arrays[prefix+'coverage']*100,
                               name='Coverage', mode='lines', connectgaps=False), row=3, col=1)
    figure.update_yaxes(title_text='Baseband Hz', row=1, col=1)
    figure.update_yaxes(title_text='Native², dB', row=2, col=1)
    figure.update_yaxes(title_text='%', range=[-5, 105], row=3, col=1)
    figure.update_xaxes(range=[0, 24], tick0=0, dtick=2, title_text='UTC hour', row=3, col=1)
    figure.update_layout(height=720, showlegend=False, margin=dict(l=30, r=20, t=40, b=30))
    return figure


def peak_amplitude_figure(arrays, index, units='dB', autoscale=False):
    """Standalone PSWS-style view; no calibration is inferred from styling."""
    prefix = f'c{index}_'
    peak_key = 'minute_peak_db' if units == 'dB' else 'minute_peak_native'
    figure = go.Figure(go.Scatter(
        x=arrays[prefix+'minute_hours'], y=arrays[prefix+peak_key],
        name='Minute peak amplitude', mode='lines', connectgaps=False,
        line=dict(color='blue', width=1.5),
        customdata=arrays[prefix+'minute_valid_fraction']*100,
        hovertemplate='UTC hour %{x:.3f}<br>Peak %{y:.6g}'
                      '<br>Finite-sample coverage %{customdata:.1f}%<extra></extra>'))
    figure.update_layout(
        template='plotly_white', height=340, showlegend=False,
        title=dict(text='Peak Amplitude by Minute', x=.5, xanchor='center'),
        paper_bgcolor='white', plot_bgcolor='white',
        font=dict(color='black', family='Arial', size=16),
        margin=dict(l=90, r=25, t=55, b=65))
    figure.update_xaxes(
        title_text='Hours, UTC', range=[0, 24], tickmode='array',
        tickvals=list(range(0, 25, 2)), ticktext=[f'{hour:02d}' for hour in range(0, 25, 2)],
        showline=True, mirror=True, linecolor='black', linewidth=1,
        showgrid=True, gridcolor='#999999', griddash='dot', zeroline=False)
    figure.update_yaxes(
        title_text='Amplitude, dB (uncalibrated)' if units == 'dB' else 'Amplitude, native units',
        showline=True, mirror=True, linecolor='black', linewidth=1,
        showgrid=True, gridcolor='#999999', griddash='dot', zeroline=False)
    if units == 'dB' and not autoscale:
        figure.update_yaxes(range=[-95, 0], tick0=0, dtick=20)
    else:
        figure.update_yaxes(autorange=True)
    return figure


def detail_figure(data, lower, upper, show_iq=False):
    titles = ['Higher-resolution spectrogram', 'Combined amplitude |I + jQ|']
    if show_iq:
        titles.append('Individual I/Q components')
    rows = len(titles)
    figure = make_subplots(rows=rows, cols=1, shared_xaxes=True,
                           vertical_spacing=.12, subplot_titles=titles)
    figure.add_trace(go.Heatmap(x=data['times'], y=data['frequency'], z=data['psd'],
                               zmin=lower, zmax=upper, colorscale='Viridis',
                               colorbar=dict(title='PSD, dB', len=.35, y=.83),
                               connectgaps=False), row=1, col=1)
    amplitude = np.hypot(data['real'], data['imag'])
    figure.add_trace(go.Scattergl(x=data['seconds'], y=amplitude,
                                 name='Combined amplitude', mode='lines', connectgaps=False,
                                 hovertemplate='%{x:.2f} s<br>Amplitude %{y:.6g}<extra></extra>'),
                     row=2, col=1)
    figure.update_yaxes(title_text='Baseband Hz', row=1, col=1)
    figure.update_yaxes(title_text='Amplitude, native units', rangemode='tozero', row=2, col=1)
    if show_iq:
        for key, name in [('real', 'I / real'), ('imag', 'Q / imaginary')]:
            figure.add_trace(go.Scattergl(x=data['seconds'], y=data[key], name=name,
                                         mode='lines', connectgaps=False), row=3, col=1)
        figure.update_yaxes(title_text='Native units', row=3, col=1)
    figure.update_xaxes(title_text='Seconds from selected start', row=rows, col=1)
    figure.update_layout(height=800 if show_iq else 580,
                         legend=dict(orientation='h', yanchor='top', y=-.15, x=0),
                         margin=dict(l=30, r=20, t=40, b=90))
    return figure
