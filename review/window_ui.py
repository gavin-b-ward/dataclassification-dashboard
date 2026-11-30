"""Streamlit review queue for already-audited model windows."""
import csv
import os
from datetime import datetime, timezone
from itertools import chain
from pathlib import Path

import streamlit as st

from review.artifacts import PLOT_VERSION
from review.plots import detail_figure
from review.storage import ERROR_TYPES
from review.window_manifest import TARGETS, discover_runs, fingerprint, load_run
from review.window_storage import (
    FILENAME,
    export_reviews,
    load_reviews,
    save_review,
    window_identity,
)


@st.cache_resource(max_entries=2, show_spinner=False)
def _load_run(directory, files):
    run = load_run(directory)
    if fingerprint(directory) != files:
        raise ValueError('The review bundle changed while it was loading. Reload the run.')
    return run


@st.cache_data(max_entries=12, show_spinner=False)
def _load_plot_data(token, window_id, nfft, plot_version, _run, _row):
    return _run.detail(_row, nfft)


def _acquisition_qc(source, gaps):
    with st.expander('Acquisition QC and missing data'):
        st.write(
            f'{source["recorded_sample_count"]:,} recorded of {source["span_sample_count"]:,} '
            f'samples in the recorded span. {source["missing_sample_count"]:,} missing samples '
            f'in {len(source["sample_gaps"]):,} gaps. First sample starts '
            f'{source["start_offset_seconds"]:g} s after the nominal observation start.'
        )
        st.write(
            f'{source["candidate_windows"]:,} complete candidate windows · '
            f'{source["generated_windows"]:,} model-ready · {source["rejected_windows"]:,} rejected · '
            f'{source["unexamined_windows"]:,} unexamined'
        )
        if source['sample_gaps']:
            st.dataframe(source['sample_gaps'], hide_index=True)
        if gaps:
            st.markdown('**Rejected candidate windows**')
            st.dataframe(gaps, hide_index=True)
        st.caption(f'Archive SHA-256 {source["archive_sha256"]} · archive root {source["root"]}')


def _window_number(queue, mine, key):
    position = st.session_state.pop(f'{key}-pending', st.session_state.get(key) or 1)
    position = min(max(position, 1), len(queue))
    if st.session_state.get(key) != position:
        st.session_state[key] = position
    previous, jump, following, unreviewed = st.columns([1, 2, 1, 2])
    position = jump.number_input('Window number', min_value=1, max_value=len(queue),
                                 value=None, key=key) or position
    next_unreviewed = next((i for i in chain(range(position + 1, len(queue) + 1), range(1, position))
                            if queue[i - 1]['window_id'] not in mine), None)

    def move(target):
        st.session_state[key] = target

    previous.button('← Previous', disabled=position == 1, on_click=move, args=(position - 1,))
    following.button('Next →', disabled=position == len(queue), on_click=move, args=(position + 1,))
    unreviewed.button('Next unreviewed', disabled=next_unreviewed is None,
                      on_click=move, args=(next_unreviewed,))
    return position


def _review_form(root, run, window, reviewer, independent, saved, *, next_position, navigation):
    context = (run.token, window['window_id'], reviewer.strip().casefold())
    state_key = 'window-review-edit'
    edit = st.session_state.get(state_key)
    if not edit or edit['context'] != context:
        edit = {'context': context, 'saved': saved, 'revision': 0}
        st.session_state[state_key] = edit
    if edit['saved'] != saved:
        st.warning('This review changed in another session.')
        if st.button('Reload saved review'):
            edit = {'context': context, 'saved': saved, 'revision': edit['revision'] + 1}
            st.session_state[state_key] = edit
        else:
            return
    if independent or window['reviews']:
        with st.expander('Recorded reviewer decisions'):
            st.dataframe([
                {key: row[key] for key in ('reviewer', 'reviewed_at_utc', 'label', 'reason', 'reviewer_notes')}
                for row in independent.values()
            ] + [
                {'reviewer': row['reviewer'], 'reviewed_at_utc': row['reviewed_at_utc'],
                 'label': row['decision'], 'reason': row['reason'], 'reviewer_notes': row['reviewer_notes'],
                 'imported_from': row['input_file']}
                for row in window['reviews']
            ], hide_index=True)
    st.caption('Usable means the desired signal is measurable for the intended analysis. '
               'Choose Poor when a defect prevents that analysis, or Uncertain when the evidence is inconclusive.')
    label = saved.get('label', '')
    reasons = [*ERROR_TYPES, 'Measurable desired signal', 'Inconclusive evidence']
    if saved.get('reason') and saved['reason'] not in reasons:
        reasons.append(saved['reason'])
    with st.form(f'window-classify-{context}-{edit["revision"]}-{saved.get("reviewed_at_utc")}'):
        choice = st.segmented_control('Window label', list(TARGETS), format_func=str.capitalize,
                                      default=label or None)
        previous_reason = saved.get('reason')
        reason = st.selectbox('Reason', reasons, index=reasons.index(previous_reason)
                              if previous_reason in reasons else None)
        notes = st.text_area('Notes', value=saved.get('reviewer_notes', ''))
        left, right = st.columns(2)
        save_next = left.form_submit_button('Save and next', type='primary')
        save_only = right.form_submit_button('Save review')
    if save_next or save_only:
        try:
            save_review(root, window, choice, reviewer=reviewer, reason=reason or '', notes=notes,
                        expected_timestamp=edit['saved'].get('reviewed_at_utc'))
        except (ValueError, OSError, csv.Error) as exc:
            st.error(str(exc))
            return
        st.session_state.pop(state_key, None)
        st.session_state['window-review-notice'] = f'Saved {choice} for {window["window_id"]}.'
        if save_next:
            st.session_state[f'{navigation}-pending'] = next_position
        st.rerun()


def run_window_review(root):
    st.title('I/Q window review')
    run_root = Path(os.environ.get('PSWS_WINDOW_RUNS', root / 'data/window-runs')).expanduser().resolve()
    runs = discover_runs(run_root)
    if not runs:
        st.info(f'No audited window-review runs found in {run_root}. Set PSWS_WINDOW_RUNS to a '
                'successful psws-build output directory or its parent.')
        return
    with st.sidebar:
        directory = st.selectbox('Audited run', runs, format_func=lambda path: path.name)
        reviewer = st.text_input('Reviewer', key='window-reviewer', placeholder='Your name or initials')
        lower, upper = st.slider('PSD color scale (native²/Hz, dB)', -180, 100, (-100, -20), step=5)
    try:
        with st.spinner('Verifying the audited window bundle…'):
            run = _load_run(directory, fingerprint(directory))
        reviews = load_reviews(root)
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
        st.error(f'Cannot load the review run: {exc}')
        return
    all_windows = [row for windows in run.windows.values() for row in windows]
    with st.sidebar:
        st.download_button('Export reviewed windows in this run', export_reviews(reviews, all_windows),
                           file_name=FILENAME, mime='text/csv', on_click='ignore')
        st.caption('Exports explicit dashboard decisions for the matching windows in this run.')
    observation_id = st.selectbox('Observation', list(run.windows), format_func=lambda key: (
        f'{run.observations[key]["date_utc"]} · {run.observations[key]["station_name"]} · #{key}'
    ))
    source = run.observations[observation_id]
    windows = run.windows[observation_id]
    local = {row['window_id']: reviews.get(window_identity(row), {}) for row in windows}
    reviewer_key = reviewer.strip().casefold()
    mine = {key: decisions[reviewer_key] for key, decisions in local.items() if reviewer_key in decisions}
    reviewed = sum(bool(local[row['window_id']] or row['reviews']) for row in windows)
    st.caption(f'{source["station_id"]} · {source["physical_site"]} · {source["channel"]} / subchannel 0 '
               f'· {source["actual_frequency_mhz"]:g} MHz · {reviewed:,}/{len(windows):,} windows reviewed')
    if notice := st.session_state.pop('window-review-notice', None):
        st.success(notice)
    identities = {window_identity(window) for window in windows}
    stale = sum(1 for key, rows in reviews.items() if key not in identities
                for row in rows.values() if row['observation_id'] == observation_id)
    if stale:
        st.warning(f'{stale} saved reviews for this observation do not match windows in the selected run.')
    _acquisition_qc(source, run.gaps[observation_id])
    view = st.selectbox('Windows to show', ['All windows', 'Unreviewed by me', 'Reviewed by me'])
    queue = windows if view == 'All windows' else [
        row for row in windows if (row['window_id'] in mine) == (view == 'Reviewed by me')
    ]
    if not queue:
        st.info('No windows in this view.')
        return
    navigation = f'window-number-{run.token}-{observation_id}-{view}-{reviewer_key}'
    position = _window_number(queue, mine, navigation)
    window = queue[position - 1]
    when = datetime.fromtimestamp(window['timestamp_unix'], timezone.utc).isoformat()
    st.subheader(f'{when} · {position:,} of {len(queue):,}')
    st.caption(f'{window["window_id"]} · sample {window["sample_index"]:,} · {window["sample_count"]:,} '
               f'finite I/Q samples at {window["sample_rate_hz"]:g} samples/s · 0 missing in this window')
    with st.expander('Waveform identity'):
        st.code(window['iq_sha256'], language=None)
    if (window['review_status'] == 'conflicting'
            or len({review['label'] for review in local[window['window_id']].values()}) > 1):
        st.warning('This window has conflicting reviewer decisions.')
    nfft = st.selectbox('FFT samples', [32, 64, 128, 256, 512, 1024], index=3)
    show_iq = st.toggle('Show individual I/Q components')
    try:
        data = _load_plot_data(run.token, window['window_id'], nfft, PLOT_VERSION, run, window)
    except (ValueError, KeyError) as exc:
        st.error(str(exc))
        return
    st.plotly_chart(detail_figure(data, lower, upper, show_iq=show_iq), width='stretch',
                    alt='Spectrogram and waveform of the exact audited I/Q samples')
    _review_form(root, run, window, reviewer, local[window['window_id']], mine.get(window['window_id'], {}),
                 next_position=position if view == 'Unreviewed by me' else position + 1,
                 navigation=navigation)
