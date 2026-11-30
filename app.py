"""Run with: uv run streamlit run app.py"""
import csv
import json
import os
from pathlib import Path

import streamlit as st

from review.artifacts import PLOT_VERSION, detail, prepare
from review.catalog import discover
from review.plots import detail_figure, overview_figure, peak_amplitude_figure
from review.prefetch import MAX_AHEAD, Prefetcher
from review.storage import ERROR_TYPES, LABEL_SCHEMA, export_tables, feature_hash, load_labels, upsert_label
from review.window_ui import run_window_review
from scripts.sqa import VERSION

ROOT = Path(os.environ.get('PSWS_DATA_ROOT', Path(__file__).resolve().parent)).resolve()
st.set_page_config(page_title='PSWS · Observation review', page_icon='📡', layout='wide')


@st.cache_data(ttl=60, show_spinner=False)
def load_catalog(root):
    return discover(Path(root))


@st.cache_data(max_entries=4, show_spinner=False)
def load_artifacts(root, observation, plot_version):
    """Include the plot version in Streamlit's in-memory cache identity."""
    return prepare(Path(root), observation)


@st.cache_data(max_entries=4, show_spinner=False)
def load_detail(observation, channel, subchannel, minute, seconds, nfft):
    return detail(observation, channel, subchannel, minute, seconds, nfft)


@st.cache_resource(scope='session', max_entries=1, show_spinner=False,
                   on_release=lambda manager: manager.close())
def get_prefetcher(root, plot_version, feature_version):
    """One bounded worker per session, replaced when artifact versions change."""
    return Prefetcher(root)


@st.fragment(run_every='2s')
def preload_status(manager, upcoming, enabled):
    """Refresh lightweight readiness only, without rerendering plots or forms."""
    if not enabled:
        st.caption('Background preloading is off. Any active preparation will finish safely.')
        return
    if not upcoming:
        st.caption('End of queue — no further observations to preload.')
        return
    rows = manager.status(upcoming)
    ready = sum(row['state'] == 'ready' for row in rows)
    details = ' · '.join(f"#{row['id']} {row['state']}" for row in rows)
    st.caption(f'Background preload: {ready}/{len(rows)} next observations ready · {details}')
    for row in rows:
        if row['state'] == 'failed':
            st.caption(f"Observation #{row['id']} could not be preloaded: {row['error']}. "
                       'It will be retried when opened; no quality label was assigned.')


def run():
    if st.sidebar.radio('Review mode', ['Observations', 'I/Q windows']) == 'I/Q windows':
        run_window_review(ROOT)
        return
    st.title('Observation review')
    st.caption('One station-day at a time · features come from raw Digital RF samples · raw archives stay unchanged')
    observations = load_catalog(str(ROOT))
    labels = load_labels(ROOT)
    with st.sidebar:
        st.header('Review queue')
        if st.button('Refresh downloaded observations'):
            load_catalog.clear()
            st.rerun()
        months = sorted({item.month for item in observations})
        chosen_months = st.multiselect('Months', months, default=months)
        stations = sorted({item.station for item in observations if item.month in chosen_months})
        chosen_stations = st.multiselect('Stations (empty means all)', stations)
        mode = st.selectbox('Show', ['Unreviewed', 'All observations', 'Usable', 'Not usable', 'Needs review'])
        reviewer = st.text_input('Reviewer', key='reviewer', placeholder='Your name or initials')
        st.divider()
        lower, upper = st.slider('PSD color scale (native²/Hz, dB)', -180, 100, (-100, -20), step=5)
        st.caption('The same scale is used across observations. These units are not calibrated dBm.')
        peak_units = st.segmented_control('Peak amplitude units', ['dB', 'Native'], default='dB',
                                          key='peak-amplitude-units', selection_mode='single') or 'dB'
        peak_autoscale = st.checkbox('Auto-scale peak amplitude', value=False, key='peak-amplitude-autoscale')
        st.divider()
        preload_count = st.slider('Preload next observations', min_value=0, max_value=MAX_AHEAD,
                                  value=3, key='preload-count',
                                  help='Prepare full-day plots and features in the background. '
                                       'One worker; 0 disables queued work. Detail zooms still load on demand.')
    candidates = [item for item in observations if item.month in chosen_months
                  and (not chosen_stations or item.station in chosen_stations)]
    reviewed = sum(item.id in labels for item in candidates)
    a, b, c = st.columns(3)
    a.metric('Downloaded DRF observations', len(candidates))
    b.metric('Reviewed', reviewed)
    c.metric('Remaining', len(candidates)-reviewed)
    st.progress(reviewed/len(candidates) if candidates else 0)
    if mode == 'Unreviewed':
        queue = [item for item in candidates if item.id not in labels]
    elif mode == 'All observations':
        queue = candidates
    else:
        wanted = {'Usable': 'usable', 'Not usable': 'not-usable', 'Needs review': 'needs-review'}[mode]
        queue = [item for item in candidates if labels.get(item.id, {}).get('label') == wanted]
    if message := st.session_state.pop('notice', None):
        st.success(message)

    with st.sidebar:
        st.subheader('CSV exports')
        if st.button('Rebuild CSV exports'):
            count, training = export_tables(ROOT)
            st.success(f'{count} feature rows · {training} training rows')
        for filename, title in [('labels.csv', 'Download labels'), ('features.csv', 'Download features'),
                                ('training_dataset.csv', 'Download training dataset')]:
            path = ROOT / 'data/review' / filename
            if path.exists():
                st.download_button(title, path.read_bytes(), file_name=filename, mime='text/csv')
        st.caption('Training target: 1 = usable for research, 0 = not usable. Needs-review labels, '
                   'legacy label schemas and stale feature bindings are excluded. '
                   'Label source is included so assistant-reviewed examples can be checked separately.')
        training_path = ROOT / 'data/review/training_dataset.csv'
        if training_path.exists():
            with training_path.open(newline='') as stream:
                targets = {row.get('target_usable') for row in csv.DictReader(stream)}
            if targets and len(targets) == 1:
                st.warning('The training CSV currently has only one class. Add confirmed examples of '
                           'both Usable and Not usable before training a two-class model.')
    manager = get_prefetcher(str(ROOT), PLOT_VERSION, VERSION)
    if not queue:
        manager.request([])
        st.info('No observations in this queue. Choose “All observations” to revisit labels, or refresh after downloading more data.')
        return
    identifiers = [item.id for item in queue]
    current_id = st.session_state.get('current_id')
    if current_id not in identifiers:
        current_id = identifiers[0]
        st.session_state.current_id = current_id
    index = identifiers.index(current_id)
    nav_left, nav_middle, nav_right = st.columns([1, 5, 1])
    if nav_left.button('← Previous', disabled=index == 0):
        st.session_state.current_id = identifiers[index-1]
        st.rerun()
    with nav_middle:
        selected = st.selectbox('Observation', identifiers, index=index,
                                format_func=lambda identifier: next(
                                    f'{item.start[:10]} · {item.station} · #{item.id}'
                                    for item in queue if item.id == identifier), key=f'jump-{current_id}')
        if selected != current_id:
            st.session_state.current_id = selected
            st.rerun()
    if nav_right.button('Next →', disabled=index == len(queue)-1):
        st.session_state.current_id = identifiers[index+1]
        st.rerun()
    observation = queue[index]
    upcoming = queue[index+1:index+1+preload_count]
    # Drop obsolete queued work (including the newly selected observation).
    # Foreground loading never waits behind unrelated queued observations.
    manager.request(upcoming, schedule=False)
    st.subheader(f'{observation.station} · {observation.start[:10]} UTC')
    st.caption(f'Observation #{observation.id} · {observation.frequency} · {observation.instrument_type} · {index+1} of {len(queue)} in this queue')
    try:
        with st.spinner('Preparing raw-data features and full-day plots. First review may take a moment…'):
            record, arrays, metadata = load_artifacts(str(ROOT), observation, PLOT_VERSION)
    except Exception as exc:
        st.error(f'Cannot prepare this observation: {exc}')
        st.info('This is a processing failure, not a human quality label. Use Next to continue.')
        manager.request(upcoming)
        preload_status(manager, upcoming, bool(preload_count))
        return
    manager.request(upcoming)
    preload_status(manager, upcoming, bool(preload_count))
    if record['status'] != 'ok' or any(channel['errors'] for channel in metadata['channels']):
        st.warning('Some samples could not be read. Assess whether the available signal is still usable '
                   'for the intended research; processing defects are not automatic failures.')
    st.caption('Overview: 120-second bins, 1024-sample Hann FFTs. Blank spectral areas can mean gaps, invalid samples, or too little data for an FFT. Use the coverage timeline and detail view to distinguish them.')
    for channel_index, channel in enumerate(metadata['channels']):
        st.markdown(f'**{channel["channel"]} / subchannel {channel["subchannel"]} · {channel["sample_rate_hz"]:g} samples/s**')
        st.plotly_chart(peak_amplitude_figure(arrays, channel_index, units=peak_units, autoscale=peak_autoscale),
                        width='stretch', theme=None, key=f'peak-{observation.id}-{channel_index}',
                        alt='Peak I/Q magnitude for each UTC minute across the full day')
        if peak_units == 'dB' and not peak_autoscale:
            st.caption('Reference-style vertical scale: −95 to 0 uncalibrated dB. '
                       'Enable Auto-scale peak amplitude in the sidebar to inspect values outside this range.')
        st.plotly_chart(overview_figure(arrays, channel_index, lower, upper), width='stretch',
                        key=f'overview-{observation.id}-{channel_index}',
                        alt='Full-day spectrum, mean power and sample coverage')
    st.caption('Peak amplitude by minute: maximum √(I² + Q²) in each 60-second UTC bin; '
               'dB = 20 log₁₀(peak native amplitude), not dBm. This includes signal, noise and interference. '
               'Missing minutes remain blank; partial minutes use available finite samples only '
               '(coverage is shown on hover). Zero-amplitude minutes have no finite dB value—switch to Native to see them.')
    with st.expander('Inspect a time interval: higher-resolution spectrum and waveform'):
        # Forms avoid expensive raw reads while the user adjusts the controls.
        with st.form(f'detail-controls-{observation.id}'):
            channel_index = st.selectbox('Channel', range(len(metadata['channels'])),
                                         format_func=lambda i: f'{metadata["channels"][i]["channel"]} / {metadata["channels"][i]["subchannel"]}')
            minute = st.number_input('Start minute after 00:00 UTC', min_value=0, max_value=1439, value=0)
            seconds = st.selectbox('Duration (seconds)', [30, 60, 120, 300], index=1)
            nfft = st.selectbox('FFT samples (frequency/time resolution trade-off)', [64, 128, 256, 512, 1024], index=2)
            show_detail = st.form_submit_button('Load interval')
        if show_detail:
            st.session_state[f'detail-{observation.id}'] = (channel_index, minute, seconds, nfft)
        if settings := st.session_state.get(f'detail-{observation.id}'):
            channel_index, minute, seconds, nfft = settings
            channel = metadata['channels'][channel_index]
            try:
                with st.spinner('Reading raw samples for selected interval…'):
                    data = load_detail(observation, channel['channel'], channel['subchannel'], minute, seconds, nfft)
                st.caption(f'UTC start {minute//60:02d}:{minute%60:02d}:00 · {seconds} seconds requested · gaps remain blank')
                show_iq = st.toggle('Show individual I/Q components', key=f'show-iq-{observation.id}')
                st.plotly_chart(detail_figure(data, lower, upper, show_iq=show_iq), width='stretch',
                                alt='Selected-interval spectrum and combined I/Q amplitude, with gaps left blank')
                st.caption('Combined amplitude = √(I² + Q²). It shows the recorded signal-plus-noise magnitude, '
                           'not just the desired carrier. Gaps remain blank; a dip in I or Q alone is not a signal dropout.')
                if data['errors']:
                    st.warning('Unreadable data in this interval: ' + '; '.join(data['errors']))
            except Exception as exc:
                st.error(f'Cannot load interval: {exc}')
    with st.expander('Computed features and processing diagnostics'):
        st.json({'version': record['analyzer_version'], 'status': record['status'],
                 'features': record['features'], 'channels': record['channels']})
    st.divider()
    st.subheader('Research usability')
    st.info('Usable means the desired signal is measurable well enough for your intended research—not a perfect recording. '
            'Small gaps, some noise, a steady amplitude envelope, and real propagation changes are not automatic failures. '
            'Choose Not usable only when the problems prevent the intended analysis; otherwise use Needs review.')
    saved = labels.get(observation.id, {})
    if saved.get('label_source') == 'assistant-review':
        st.caption('This saved decision is a retrospective assistant assessment. Its source is recorded in the CSV; '
                   'verify it with a domain reviewer before using it as evaluation ground truth.')
    if saved and (saved['feature_sha256'] != feature_hash(record) or saved['feature_version'] != VERSION
                  or saved.get('label_schema') != LABEL_SCHEMA):
        st.warning('Features have changed since the previous review. Save a new review to make this observation eligible for training again.')
    display_labels = ['Usable', 'Not usable', 'Needs review']
    label_values = ['usable', 'not-usable', 'needs-review']
    selected_index = label_values.index(saved['label']) if saved.get('label') in label_values else None
    with st.form(f'classify-{observation.id}-{record["analyzer_version"]}-{LABEL_SCHEMA}'):
        choice = st.segmented_control('Research usability label', display_labels,
                                      default=display_labels[selected_index] if selected_index is not None else None)
        categories = st.multiselect('Observed conditions (optional; not automatic failures)', ERROR_TYPES,
                                    default=json.loads(saved.get('error_types', '[]')))
        notes = st.text_area('Notes', value=saved.get('notes', ''))
        confirmed = st.checkbox('I assessed overall research usability across this observation and its channels.',
                                value=saved.get('day_review_confirmed') == 'true')
        left, right = st.columns(2)
        save_next = left.form_submit_button('Save and next', type='primary')
        save_only = right.form_submit_button('Save changes')
    if save_next or save_only:
        if choice is None:
            st.error('Choose a classification before saving.')
            return
        try:
            upsert_label(ROOT, record, label_values[display_labels.index(choice)], reviewer=reviewer,
                         error_types=categories, notes=notes, day_review_confirmed=confirmed,
                         plot_version=PLOT_VERSION)
        except (ValueError, OSError) as exc:
            st.error(str(exc))
            return
        try:
            _, training_rows = export_tables(ROOT)
            notice = f'Saved observation #{observation.id}. Training CSV now has {training_rows} labeled rows.'
        except Exception as exc:
            st.error(f'Label was saved, but CSV export failed: {exc}. Use Rebuild CSV exports to retry.')
            return
        st.session_state.notice = notice
        if save_next and len(queue) > 1:
            st.session_state.current_id = identifiers[(index+1) % len(queue)]
        st.rerun()


if __name__ == '__main__':
    run()
